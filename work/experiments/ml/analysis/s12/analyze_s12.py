"""S12 compact-archive validation-only reproducible scientific analysis.

Run from repository root:
python work/experiments/ml/analysis/s12/analyze_s12.py \
 --input-root Results/hpc_imports/ml/gattaca2/S12 \
 --output-root Results/ml_analysis/S12/derived

Reads only local compact artifacts, never loads checkpoints and never evaluates test.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics as stats
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

RUN_IDS = [f'S12-{ex}-R{seed:03d}' for ex in ('E01', 'E02') for seed in range(1,4)]
LABELS = (
    ['source.separation_as', 'source.log_flux_total', 'source.contrast',
     'optics.plate_scale_as_per_pix']
    + [f'optics.primary.zernike_coeffs_nm[{i}]' for i in range(8)]
    + [f'optics.secondary.zernike_coeffs_nm[{i}]' for i in range(8)]
)
BINS = ('0-100', '100-250', '250-500', '500-1000', '1000-2000', '2000-5000')
EXPECTED_HASH = 'dcaa17af91535f81a9be92477b2a275f932a90c5f02f5744e2db633757bd9c8c'
EXPECTED_SOURCE_REVISIONS = {
    'f781cb6233fcd043dac06f01e7d091722e91bb15',
    '85d279e896cb35308514165e556101df7e737a4b',
}

def sha256(path: Path):
    hasher = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            hasher.update(block)
    return hasher.hexdigest()


def check_manifest(root):
    file = root.parent / 'export_manifest.json'
    if not file.exists():
        raise ValueError('Missing export_manifest.json beside S12 (required for hash audit).')
    m = json.loads(file.read_text())
    assert m['study'] == 'S12' and m['run_count'] == 6
    assert len(m['files']) == 35
    actual = []
    for entry in m['files']:
        p = root.parent / entry['path']
        assert p.is_file(), f'Missing exported file: {p}'
        assert p.stat().st_size == entry['bytes'], f'Size changed: {p}'
        assert sha256(p) == entry['sha256'], f'Hash mismatch: {p}'
        actual.append(entry['path'])
    assert len(actual) == len(set(actual)) == 35
    return m


def write_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, '') for column in columns})


def mean_sd(vals):
    vals = [float(x) for x in vals]
    return (float(stats.mean(vals)), float(stats.stdev(vals)) if len(vals)>1 else float('nan'))


def obs_geometry(y, pred):
    residual = pred-y
    d0 = np.linalg.norm(y, axis=1)
    d1 = np.linalg.norm(residual, axis=1)
    rho = np.divide(d1, d0, out=np.full_like(d1, np.nan), where=d0>1e-12)
    return residual, d0, d1, rho


def parse_telemetry(path):
    if not path.is_file():
        return [], []
    segs, epochs = [], []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get('record_type') == 'segment':
            segs.append(rec)
        if rec.get('record_type') == 'epoch':
            epochs.append(rec)
    return segs, epochs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input-root', type=Path, default=Path('Results/hpc_imports/ml/gattaca2/S12'))
    ap.add_argument('--output-root', type=Path, default=Path('Results/ml_analysis/S12/derived'))
    args = ap.parse_args()
    root = args.input_root.resolve(); out = args.output_root.resolve()
    assert root.is_dir(), f'Missing import root: {root}'
    out.mkdir(parents=True, exist_ok=True)
    (out/'tables').mkdir(exist_ok=True); (out/'figures').mkdir(exist_ok=True)
    manifest = check_manifest(root)
    runs, params, bins, mirrors, timing, hist_tables = [], [], [], [], [], {}
    run_data = {}; run_m = {}; reference = None; sep_scale = None

    for rid in RUN_IDS:
        exp = rid.rsplit('-R',1)[0]
        path = root / exp / rid
        core = ['run_manifest.json','run_config_resolved.json','history.csv','metrics.json','evaluation_predictions.npz']
        assert all((path/name).is_file() for name in core), f'Incomplete run: {rid}'
        ma = json.loads((path/'run_manifest.json').read_text())
        cfg = json.loads((path/'run_config_resolved.json').read_text())
        metric = json.loads((path/'metrics.json').read_text())
        run_m[rid] = ma
        with (path/'history.csv').open() as f:
            history = list(csv.DictReader(f))
        assert len(history) == ma['early_stopping']['epochs_completed']
        assert int(history[-1]['epoch']) + 1 == len(history)
        assert ma['early_stopping']['early_stopped'] or ma['early_stopping']['reached_max_epochs']
        assert metric['early_stopping'] == ma['early_stopping']
        assert not ma['test_evaluated'] and cfg['evaluate_test'] is False
        assert ma['git']['source_commit'] in EXPECTED_SOURCE_REVISIONS
        assert ma['runtime']['noise_implementation'] == 'numpy'
        assert ma['runtime']['dataloader']['effective_validation_noise_implementation'] == 'reference'
        assert ma['noise']['photon_noise'] and not ma['noise']['read_noise'] and not ma['noise']['dark_current']
        assert ma['pair_consistency']['noise_consistency_weight'] == (0.05 if exp=='S12-E02' else 0.0)
        assert ma['model']['parameter_count'] == 3055060
        assert cfg['seed'] == [11,23,47][int(rid[-3:])-1]

        with np.load(path/'evaluation_predictions.npz',allow_pickle=False) as npz:
            a={k:npz[k].copy() for k in npz.files}
        y=np.asarray(a['y_true_z'],dtype='float64'); pred=np.asarray(a['y_pred_z'],dtype='float64')
        assert y.shape==(1024,20) and pred.shape==y.shape
        id_fields=('pair_record_id','y_true_z','eval_slice','pair_family','dataset_family','distance_bin_label','fisher_distance_l2')
        if reference is None:
            reference={key:a[key].copy() for key in id_fields}
        else:
            for key in id_fields:
                assert np.array_equal(reference[key],a[key]), f'{rid}: unmatched {key}'
        residual,d0,d1,rho=obs_geometry(y,pred)
        rmse=float(np.sqrt(np.mean(residual**2)))
        v=metric['validation']
        assert abs(rmse-v['fisher_overall_rmse'])<1e-4, f'{rid}: metric mismatch'
        assert abs(float(np.mean(rho<1))-v['capture']['fraction_rho_lt_1'])<1e-8
        for col,label in enumerate(LABELS):
            r=float(np.sqrt(np.mean(residual[:,col]**2)))
            assert abs(r-v['fisher_per_parameter_rmse'][label])<1e-4, f'{rid}: coordinate order changed at {label}'
        s=float(v['physical_per_parameter_rmse']['source.separation_as'] /
                v['fisher_per_parameter_rmse']['source.separation_as'])
        if sep_scale is None:
            sep_scale=s
        assert abs(s-sep_scale)<1e-12
        test = float(np.sqrt(np.mean((residual[:,0]*sep_scale*1000)**2)))
        assert abs(test-v['physical_per_parameter_rmse']['source.separation_as']*1000)<1e-8
        baseline_rmse=float(np.sqrt(np.mean(y**2)))
        skill=1.0-rmse**2/baseline_rmse**2
        seloss=v['selection_loss']['science_loss']; assert abs(seloss-ma['best_validation_loss'])<1e-5
        assert abs(rmse**2-seloss)<0.5 # approximate floating point from float32 source arrays
        by=ma['pair_eval_manifest']
        assert by['pair_count']==1024 and set(by['eval_slice_counts'])=={'heldout_science_seen_nuisance'}
        assert set(np.unique(a['pair_family']))=={'same_nuisance_different_science'}
        assert set(np.unique(a['dataset_family']))=={'joint_full_v4'}
        assert set(np.unique(a['eval_slice']))=={'heldout_science_seen_nuisance'}
        if rid != RUN_IDS[0]:
            b0=run_m[RUN_IDS[0]]
            assert by['content_identity']==b0['pair_eval_manifest']['content_identity']
            assert ma['noisy_validation_recipe']['content_sha256']==b0['noisy_validation_recipe']['content_sha256']
            assert ma['split_registry']['content_sha256']==b0['split_registry']['content_sha256']
            assert ma['prepared_dataset']['prepared_dataset_hash']==b0['prepared_dataset']['prepared_dataset_hash']
        segs,tepoch=parse_telemetry(path/'runtime_telemetry.jsonl')
        if rid=='S12-E01-R001':
            assert len(segs)==len(tepoch)==0
        else:
            assert tepoch and segs
            assert len(set(e['epoch'] for e in tepoch))==len(tepoch)
        wait_fractions=[e['train_dataloader_wait_seconds']/e['train_seconds'] for e in tepoch if e.get('train_seconds',0)>0 and e.get('train_dataloader_wait_seconds') is not None]
        hist_sec=[float(r['epoch_seconds']) for r in history]
        tel_sec=[float(e['epoch_seconds']) for e in tepoch]
        optical_share=float(np.sum(residual[:,4:]**2)/np.sum(residual**2))
        minus_sq=float(np.sum(((residual[:,4:12]-residual[:,12:])/np.sqrt(2))**2))
        opt_sq=float(np.sum(residual[:,4:]**2))
        runrow=dict(run_id=rid,experiment=exp,seed=cfg['seed'],epochs_completed=len(history),
                    stop_reason='max_epochs' if ma['early_stopping']['reached_max_epochs'] else 'early_stopping',
                    best_epoch_one_based=ma['best_epoch']+1,best_validation_loss=ma['best_validation_loss'],
                    final_bad_epochs=ma['early_stopping']['final_bad_epoch_count'],
                    fisher_rmse=rmse,baseline_fisher_rmse=baseline_rmse,mse_skill=skill,
                    separation_rmse_mas=test,separation_bias_mas=float(np.mean(residual[:,0])*sep_scale*1000),
                    separation_mae_mas=float(np.mean(np.abs(residual[:,0]))*sep_scale*1000),
                    separation_mse_skill=float(1-np.mean(residual[:,0]**2)/np.mean(y[:,0]**2)),
                    median_rho=float(np.median(rho)),fraction_pair_improved=float(np.mean(rho<1)),
                    optical_sq_error_fraction=optical_share,mirror_minus_sq_fraction_of_optical=minus_sq/opt_sq,
                    last10_history_epoch_s_median=float(stats.median(hist_sec[-10:])),
                    history_total_hours=float(sum(hist_sec)/3600),telemetry_epochs=len(tepoch),telemetry_segments=len(segs),
                    telemetry_median_epoch_s=float(stats.median(tel_sec)) if tel_sec else None,
                    telemetry_median_loader_wait_fraction=float(stats.median(wait_fractions)) if wait_fractions else None,
                    telemetry_peak_gpu_reserved_mib=max((e.get('gpu_peak_reserved_mib') or 0 for e in tepoch),default=0) if tepoch else None,
                    source_commit=ma['git']['source_commit'],test_evaluated=False,
                    sample_count=len(y))
        runs.append(runrow)
        run_data[rid]={'y':y,'pred':pred,'err':residual,'d0':d0,'d1':d1,'rho':rho,'a':a}
        hist_tables[rid]=np.array([[float(h['epoch'])+1,float(h['validation_loss']),float(h['train_loss'])] for h in history])

        for col,label in enumerate(LABELS):
            residual_col=residual[:,col]
            params.append(dict(run_id=rid,experiment=exp,seed=cfg['seed'],coordinate=col,label=label,
                               fisher_rmse=float(np.sqrt(np.mean(residual_col**2))),
                               physical_rmse=float(v['physical_per_parameter_rmse'][label]),
                               fisher_mse_skill=float(1-np.mean(residual_col**2)/np.mean(y[:,col]**2)),
                               fisher_bias=float(np.mean(residual_col)),
                               physical_units='arcsec' if label.endswith('_as') or label.endswith('_as_per_pix') else ('nm' if 'zernike' in label else ('log flux' if 'log_flux' in label else 'contrast'))))
        for b in BINS:
            mask=a['distance_bin_label']==b
            if not np.any(mask):
                bins.append(dict(run_id=rid,experiment=exp,seed=cfg['seed'],bin=b,n=0))
                continue
            errb=residual[mask];yb=y[mask];b0=d0[mask];b1=d1[mask];br=rho[mask]
            bins.append(dict(run_id=rid,experiment=exp,seed=cfg['seed'],bin=b,n=int(mask.sum()),
                             fisher_rmse=float(np.sqrt(np.mean(errb**2))),
                             baseline_fisher_rmse=float(np.sqrt(np.mean(yb**2))),
                             mse_skill=float(1-np.mean(errb**2)/np.mean(yb**2)),
                             median_rho=float(np.median(br)),fraction_pair_improved=float(np.mean(br<1)),
                             separation_rmse_mas=float(np.sqrt(np.mean((errb[:,0]*sep_scale*1000)**2))),
                             d0_mean=float(np.mean(b0)),d1_mean=float(np.mean(b1))))
        for i in range(8):
            u=residual[:,4+i];v2=residual[:,12+i]
            mirrors.append(dict(run_id=rid,experiment=exp,seed=cfg['seed'],zernike_noll=i+4,
                                index=i,mirror_residual_correlation=float(np.corrcoef(u,v2)[0,1]),
                                mirror_true_correlation=float(np.corrcoef(y[:,4+i],y[:,12+i])[0,1])))
        for seg in segs:
            tid=seg.get('segment_id'); es=[e for e in tepoch if e.get('segment_id')==tid]
            if not es: continue
            timing.append(dict(run_id=rid,experiment=exp,seed=cfg['seed'],segment_id=tid,
                               job_id=seg.get('slurm_job_id'),gpu_allocation=seg.get('gpu_allocation_type'),
                               gpu_capacity_mib=seg.get('gpu_capacity_mib'),epochs=len(es),
                               median_epoch_s=float(stats.median(e['epoch_seconds'] for e in es)),
                               median_wait_fraction=float(stats.median(e['train_dataloader_wait_seconds']/e['train_seconds'] for e in es if e.get('train_seconds',0)>0)),
                               peak_gpu_reserved_mib=max([e.get('gpu_peak_reserved_mib') or 0 for e in es])))

    cols_run=list(runs[0]);write_csv(out/'tables'/'runs.csv',runs,cols_run)
    write_csv(out/'tables'/'parameters.csv',params,list(params[0]))
    write_csv(out/'tables'/'distance_bins.csv',bins,list(bins[0]))
    write_csv(out/'tables'/'mirror_residual_correlations.csv',mirrors,list(mirrors[0]))
    if timing:write_csv(out/'tables'/'runtime_segments.csv',timing,list(timing[0]))

    exp_rows=[]
    aggregate_keys=('fisher_rmse','mse_skill','separation_rmse_mas','separation_mae_mas','separation_mse_skill','median_rho',
                    'fraction_pair_improved','optical_sq_error_fraction','mirror_minus_sq_fraction_of_optical')
    for exp in ('S12-E01','S12-E02'):
        matching=[row for row in runs if row['experiment']==exp]
        row=dict(experiment=exp,seed_count=len(matching))
        for metric_name in aggregate_keys:
            row[metric_name+'_mean'],row[metric_name+'_sd']=mean_sd([r[metric_name] for r in matching])
        exp_rows.append(row)
    write_csv(out/'tables'/'experiment_summary.csv',exp_rows,list(exp_rows[0]))
    pair_rows=[]
    for i in range(1,4):
        a=next(r for r in runs if r['run_id']==f'S12-E01-R{i:03d}')
        b=next(r for r in runs if r['run_id']==f'S12-E02-R{i:03d}')
        d0=run_data[a['run_id']];d1=run_data[b['run_id']]
        row=dict(seed=a['seed'],E01_run=a['run_id'],E02_run=b['run_id'],
                 fisher_rmse_E01=a['fisher_rmse'],fisher_rmse_E02=b['fisher_rmse'],
                 fisher_rmse_delta_E02_minus_E01=b['fisher_rmse']-a['fisher_rmse'],
                 separation_rmse_mas_E01=a['separation_rmse_mas'],
                 separation_rmse_mas_E02=b['separation_rmse_mas'],
                 separation_rmse_mas_delta_E02_minus_E01=b['separation_rmse_mas']-a['separation_rmse_mas'],
                 fraction_pairs_E02_lower_vector_error=float(np.mean(d1['d1']<d0['d1'])),
                 fraction_pairs_E02_lower_separation_abs_error=float(np.mean(np.abs(d1['err'][:,0])<np.abs(d0['err'][:,0]))))
        pair_rows.append(row)
    write_csv(out/'tables'/'matched_seed_deltas.csv',pair_rows,list(pair_rows[0]))
    compare_parameter=[]
    for i,label in enumerate(LABELS):
        a=[p for p in params if p['label']==label and p['experiment']=='S12-E01']
        b=[p for p in params if p['label']==label and p['experiment']=='S12-E02']
        diff=[b[k]['fisher_rmse']-a[k]['fisher_rmse'] for k in range(3)]
        compare_parameter.append(dict(coordinate=i,label=label,
            E01_fisher_rmse_mean=stats.mean(p['fisher_rmse'] for p in a),
            E02_fisher_rmse_mean=stats.mean(p['fisher_rmse'] for p in b),
            matched_seed_delta_mean=stats.mean(diff),
            delta_positive_seeds=sum(z>0 for z in diff),
            E01_physical_rmse_mean=stats.mean(p['physical_rmse'] for p in a),
            E02_physical_rmse_mean=stats.mean(p['physical_rmse'] for p in b)))
    write_csv(out/'tables'/'parameter_comparison.csv',compare_parameter,list(compare_parameter[0]))
    bin_compare=[]
    for bn in BINS:
        x=[b for b in bins if b['bin']==bn and b['experiment']=='S12-E01' and b['n']>0]
        z=[b for b in bins if b['bin']==bn and b['experiment']=='S12-E02' and b['n']>0]
        if not x:continue
        bin_compare.append(dict(bin=bn,n_per_seed=x[0]['n'],
            E01_fisher_rmse_mean=stats.mean(b['fisher_rmse'] for b in x),
            E02_fisher_rmse_mean=stats.mean(b['fisher_rmse'] for b in z),
            E01_mse_skill_mean=stats.mean(b['mse_skill'] for b in x),
            E02_mse_skill_mean=stats.mean(b['mse_skill'] for b in z),
            E01_fraction_pair_improved_mean=stats.mean(b['fraction_pair_improved'] for b in x),
            E02_fraction_pair_improved_mean=stats.mean(b['fraction_pair_improved'] for b in z),
            E01_median_rho_mean=stats.mean(b['median_rho'] for b in x),
            E02_median_rho_mean=stats.mean(b['median_rho'] for b in z)))
    write_csv(out/'tables'/'distance_bin_comparison.csv',bin_compare,list(bin_compare[0]))
    corcomp=[]
    for i in range(8):
        x=[m for m in mirrors if m['index']==i]
        corcomp.append(dict(noll=i+4,
            E01_residual_corr_mean=stats.mean(r['mirror_residual_correlation'] for r in x if r['experiment']=='S12-E01'),
            E02_residual_corr_mean=stats.mean(r['mirror_residual_correlation'] for r in x if r['experiment']=='S12-E02'),
            E01_true_corr_mean=stats.mean(r['mirror_true_correlation'] for r in x if r['experiment']=='S12-E01'),
            E02_true_corr_mean=stats.mean(r['mirror_true_correlation'] for r in x if r['experiment']=='S12-E02')))
    write_csv(out/'tables'/'mirror_correlation_comparison.csv',corcomp,list(corcomp[0]))

    # Figure 1: validation convergence, six runs, best checkpoint indicated
    fig,ax=plt.subplots(figsize=(9,5.0))
    for i,rid in enumerate(RUN_IDS):
        h=hist_tables[rid]
        (ln,)=ax.plot(h[:,0], np.sqrt(h[:,1]), label=rid.replace('S12-',''), linewidth=1.5)
        best_idx=run_m[rid]['best_epoch']
        ax.plot(best_idx+1, math.sqrt(run_m[rid]['best_validation_loss']), marker='o', markersize=5,
                color=ln.get_color())
    ax.set(xlabel='Completed epoch',ylabel='Square root of validation selection loss (Fisher z units)',
           title='S12 convergence — best checkpoint and full history')
    ax.legend(ncol=2,fontsize=8);ax.grid(alpha=.25);fig.tight_layout()
    fig.savefig(out/'figures'/'s12_validation_convergence.png',dpi=180);plt.close(fig)

    # Figure 2: Global RMSE paired seeds
    for measure,ylabel,fn in [('fisher_rmse','Global Fisher-space RMSE (z units)','s12_global_rmse_by_seed.png'),
                              ('separation_rmse_mas','Separation RMSE (mas)','s12_separation_rmse_by_seed.png')]:
        fig,ax=plt.subplots(figsize=(7,4.3))
        for row in pair_rows:
            a=next(r for r in runs if r['seed']==row['seed'] and r['experiment']=='S12-E01')
            b=next(r for r in runs if r['seed']==row['seed'] and r['experiment']=='S12-E02')
            ax.plot([0,1],[a[measure],b[measure]], marker='o',linewidth=1.8,label=f"seed {a['seed']}")
        ax.set_xticks([0,1],['E01: photon noise','E02: + consistency'])
        ax.set(ylabel=ylabel,title='S12 matched-seed validation comparison')
        ax.legend();ax.grid(alpha=.25);fig.tight_layout()
        fig.savefig(out/'figures'/fn,dpi=180);plt.close(fig)

    # Figure 3: optical coefficient physical RMSE, M1/M2 per experiment
    fig,ax=plt.subplots(figsize=(8,4.6))
    for exp in ['S12-E01','S12-E02']:
        for prefix,nam in [('optics.primary','M1'),('optics.secondary','M2')]:
            ys=[]
            for j in range(8):
                label=f'{prefix}.zernike_coeffs_nm[{j}]'
                ys.append(stats.mean(p['physical_rmse'] for p in params if p['experiment']==exp and p['label']==label))
            ax.plot(range(4,12),ys,marker='o',label=f'{exp[-3:]} {nam}')
    ax.set(xlabel='Zernike Noll index',ylabel='Mean residual RMSE (nm)',title='Optical residuals: physical coefficient units')
    ax.legend(ncol=2);ax.grid(alpha=.25);fig.tight_layout()
    fig.savefig(out/'figures'/'s12_optical_zernike_rmse.png',dpi=180);plt.close(fig)

    # Figure 4: M1/M2 residual correlation by paired coefficient
    fig,ax=plt.subplots(figsize=(8,4.2))
    ax.plot([r['noll'] for r in corcomp],[r['E01_residual_corr_mean'] for r in corcomp],marker='o',label='E01')
    ax.plot([r['noll'] for r in corcomp],[r['E02_residual_corr_mean'] for r in corcomp],marker='s',label='E02')
    ax.set(xlabel='Matched Noll Zernike index',ylabel='Correlation of Fisher-scaled M1 and M2 residuals',
           title='Mirror-assignment residual anticorrelation',ylim=(-1.05,0.05))
    ax.axhline(0,linestyle='--',linewidth=1);ax.legend();ax.grid(alpha=.25);fig.tight_layout()
    fig.savefig(out/'figures'/'s12_mirror_residual_correlations.png',dpi=180);plt.close(fig)

    # Figure 5: Fisher-distance bins (unweighted arithmetic mean over seeds)
    fig,ax=plt.subplots(figsize=(8,4.3))
    indices=np.arange(len(bin_compare));width=.37
    ax.bar(indices-width/2,[b['E01_fisher_rmse_mean'] for b in bin_compare],width,label='E01')
    ax.bar(indices+width/2,[b['E02_fisher_rmse_mean'] for b in bin_compare],width,label='E02')
    ax.set_xticks(indices,[f"{b['bin']}\nn={b['n_per_seed']}" for b in bin_compare])
    ax.set(xlabel='Initial correction Fisher-distance bin',ylabel='Fisher RMSE (z units)',
           title='S12 performance by initial correction distance')
    ax.legend();ax.grid(axis='y',alpha=.25);fig.tight_layout()
    fig.savefig(out/'figures'/'s12_distance_bin_rmse.png',dpi=180);plt.close(fig)

    # Figure 6: runtime telemetry, keep segment boundaries explicit
    fig,ax=plt.subplots(figsize=(9,4.6))
    for rid in RUN_IDS:
        if rid == 'S12-E01-R001':continue
        # time aligns on completed epoch only, even after resumed segments
        p=root/rid.rsplit('-R',1)[0]/rid/'runtime_telemetry.jsonl'
        seg,e=parse_telemetry(p)
        ax.plot([z['epoch']+1 for z in e], [z['epoch_seconds'] for z in e],
                linewidth=1.0,label=rid.replace('S12-',''),alpha=.8)
    ax.set(xlabel='Completed epoch',ylabel='Telemetry epoch duration (s)',title='S12 epoch runtime including contention spikes')
    ax.set_yscale('log');ax.grid(alpha=.25);ax.legend(ncol=2,fontsize=8);fig.tight_layout()
    fig.savefig(out/'figures'/'s12_epoch_runtime.png',dpi=180);plt.close(fig)

    summary={
        'schema':'s12_closeout_derived/1','study_id':'S12','audit':{'hashes_verified':35,'complete_runs':6,
        'matched_pair_identity':True,'identical_truth':True,'identical_validation_noise_recipe':True,
        'test_evaluated':False,'source_revisions':sorted({r['source_commit'] for r in runs}),
        'missing_runtime_telemetry_for':['S12-E01-R001'], 'validation_pairs_per_run':1024,
        'evaluation_slice':'heldout_science_seen_nuisance',
        'pair_family':'same_nuisance_different_science',
        'dataset_family':'joint_full_v4',
        'not_tested':'heldout-nuisance, independent new photon noise realizations, downstream ADORA convergence'},
        'experiment_summary':exp_rows, 'matched_seed_deltas':pair_rows,
        'distance_bins':bin_compare,'mirror_correlations':corcomp,
        'separation_arcsec_per_z':sep_scale,
        'provenance':{'export_expected_zip_sha256':EXPECTED_HASH,'export_manifest':manifest},
    }
    (out/'analysis_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('S12 validated 6/6 complete runs and 35 archived files, identical 1024-pair frozen validation.')
    for r in exp_rows:
        print(r['experiment'], 'RMSE',round(r['fisher_rmse_mean'],3),
              'separation (mas)',round(r['separation_rmse_mas_mean'],4),
              'skill',round(r['mse_skill_mean'],5))
    print('Wrote',out)

if __name__=='__main__':
    main()

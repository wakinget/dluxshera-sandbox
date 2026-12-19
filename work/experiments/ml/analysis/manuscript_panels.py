"""Panels based on saved classifier outputs and the S12 scientific follow-up."""
import json
from pathlib import Path

from astropy.io import fits
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np
import pandas as pd


NOLLS = range(4, 12)
NOTEBOOK = "SHERA_pair_grid_two_parameter_detection_with_handcrafted (1).ipynb"


def conditional_scores(path):
    matrix = pd.read_csv(path, index_col=0)
    if not matrix.index.is_unique or not matrix.columns.is_unique:
        raise ValueError("Fisher labels must uniquely identify packed coordinates")
    values = []
    for n in NOLLS:
        labels = [f"M1 Z{n}", f"M2 Z{n}"]
        pair = matrix.loc[labels, labels].to_numpy()
        values.append(pair[0,1]/np.sqrt(pair[0,0]*pair[1,1]))
    return np.asarray(values)


def diagnostic_figures(kind, root, source, panels):
    if kind == "classification":
        path = Path(__file__).with_name("classification_table7.csv")
        scores = pd.read_csv(path)
        fig, (ax,) = panels(["Nominal pair grid · held-out amplitude levels"], [1])
        for i,(key,label,marker) in enumerate([("exact","Exact pair","o"),("recall","Label recall","s")]):
            ax.errorbar(np.arange(len(scores))+(i-.5)*.12, scores[key],yerr=scores[key+"_sd"],
                        marker=marker,ls="none",capsize=3,label=label)
        ax.set_xticks(range(len(scores)),scores.model)
        ax.set(ylim=(0,1),ylabel="Fraction recovered")
        ax.legend(frameon=False,loc="lower left",ncol=2)
        return fig,[path]
    path = Path(__file__).with_name("classification_table9.csv")
    modes = pd.read_csv(path).set_index("noll").loc[list(NOLLS)]
    fisher = root/"ml_eigenmodes/ml_dataset_v3_flight_simple_50ms_psf160/sweep_fixed_nuisance/fim_matrix.csv"
    mirrors = source/"optical_basis_followup/mirrors.csv"
    fig, axes = panels(["A   Conditional Fisher","B   Mirror attribution","C   Regression residuals"],[1,1,1])
    axes[0].plot(NOLLS,conditional_scores(fisher),"o-")
    np.testing.assert_allclose(conditional_scores(fisher),modes.rho,atol=.00051)
    for key,label,marker in [("plain","Plain CNN","o"),("contrastive","Contrastive","s")]:
        axes[1].plot(NOLLS,modes[key],marker=marker,label=label)
    rows = pd.read_csv(mirrors).query("model == 'Joint states' and metric == 'physical_nm'")
    wide = rows.pivot(index="noll",columns="seed",values="corr")
    if list(wide.index) != list(NOLLS) or list(wide.columns) != [11,23,47] or wide.isna().any().any():
        raise ValueError("S07-E02 requires all eight mirror residual correlations at all three seeds")
    axes[2].plot(NOLLS,wide.mean(axis=1),"^-")
    axes[1].legend(fontsize=7,frameon=False)
    for ax,label in zip(axes,["Fisher column correlation","Correct / (correct + swapped)","M1/M2 Pearson r"]):
        ax.set(xticks=list(NOLLS), xlabel="Noll index",ylabel=label)
    axes[1].set_ylim(0,1)
    axes[2].set_ylim(-1,1)
    return fig,[path,fisher,mirrors]


def dataset(root):
    directory = root/"ML Training Datasets/shera_training_dataset_nominal_pairs_20260508"
    plan = directory/"pair_plan.csv"
    df = pd.read_csv(plan)
    nominal = df.query("delta_i == 0 and delta_j == 0").iloc[0]
    matched = df[df.pair_label_i.eq("optics.primary.zernike_coeffs_nm[1]") &
                 df.pair_label_j.eq("optics.secondary.zernike_coeffs_nm[1]")]
    state = matched.query("grid_i_sigma == 1000 and grid_j_sigma == -500").iloc[0]
    paths = [directory/r.fits_path for r in [nominal,state]]
    a,b = [fits.getdata(p).astype("float32") for p in paths]
    delta = b-a
    delta /= max(np.linalg.norm(delta),1e-12)
    fig,grid = plt.subplots(2,3,figsize=(7,4.7),layout="constrained")
    axes = grid[0]
    for ax,img,title in zip(axes,[a,b,delta],["A   Reference","B   M1 and M2, Noll 5","C   Classifier input"]):
        if ax == axes[-1]:
            lim = abs(delta).max()
            handle = ax.imshow(img,cmap="RdBu_r",vmin=-lim,vmax=lim)
        else:
            handle = ax.imshow(img,cmap="magma",norm=PowerNorm(.3,vmin=0,vmax=max(a.max(),b.max())))
        ticks = [-.05,0,.05] if ax==axes[-1] else [0,1000,4000]
        fig.colorbar(handle,ax=ax,location="bottom",ticks=ticks,shrink=.9,label="Unit-norm difference" if ax==axes[-1] else "Counts")
        ax.set_title(title,fontsize=9)
        ax.set_axis_off()
    prepared = directory.parent/"preprocessed"
    run = prepared/"studies/S01/S01-E00/S01-E00-R001"
    pairs = run/"generated_validation_pairs/pairs.jsonl"
    config = run/"run_config_resolved.json"
    with pairs.open() as stream:
        pair = json.loads(next(stream))
    if pair["target_convention"] != "B_minus_A":
        raise ValueError("Expected ordered B minus A target")
    run_manifest = run/"run_manifest.json"
    expected_hash = json.loads(run_manifest.read_text())["prepared_dataset"]["prepared_dataset_hash"]
    if expected_hash != pair["prepared_dataset_hash"]:
        raise ValueError("Pair and run use different prepared datasets")
    scale = json.loads(config.read_text())["image_scaling_resolved"]["scale"]
    catalog = prepared/"PREP-V3-nuisance-v1"
    manifest = catalog/"array_shards_manifest.json"
    shards = json.loads(manifest.read_text())["shards"]
    index_file = catalog/"index.jsonl"
    wanted = {pair["sample_a_index"],pair["sample_b_index"]}
    records = {}
    with index_file.open() as stream:
        for index,line in enumerate(stream):
            if index in wanted:
                records[index] = json.loads(line)
            if records.keys() == wanted:
                break
    for ax,side in zip(grid[1],["a","b"]):
        index = pair[f"sample_{side}_index"]
        shard, = [entry for entry in shards if entry["start_index"] <= index < entry["stop_index"]]
        record = records[index]
        if (record["sample_id"] != pair[f"sample_{side}_id"] or record["shard_path"] != shard["path"]
                or record["shard_offset"] != index-shard["start_index"]):
            raise ValueError("Pair endpoint and prepared index disagree")
        path = catalog/shard["path"]
        img = np.load(path,mmap_mode="r")[index-shard["start_index"]]/scale
        handle = ax.imshow(img,cmap="magma",norm=PowerNorm(.3,vmin=0,vmax=1))
        fig.colorbar(handle,ax=ax,location="bottom",ticks=[0,.1,1],label="Counts / training scale")
        ax.set_title(f"State {side.upper()}  ·  {index}",fontsize=9)
        ax.set_axis_off()
        paths.append(path)
    target = np.array(pair["target_delta_theta"])
    delta_theta = np.subtract(records[pair["sample_b_index"]]["physical_delta"],
                              records[pair["sample_a_index"]]["physical_delta"])
    np.testing.assert_allclose(target,delta_theta,rtol=1e-6)
    if set(np.flatnonzero(target)) != {6,18}:
        raise ValueError("Archived illustrative pair changed")
    grid[1,2].set_axis_off()
    grid[1,2].text(.05,.55,f"Ordered correction  B − A\n\nM1 Z6    {target[6]:+.2f} nm\nM2 Z10  {target[18]:+.2f} nm",
                   transform=grid[1,2].transAxes,va="center")
    return fig,[plan,*paths,pairs,manifest,config,run_manifest,index_file]

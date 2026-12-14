"""Render manuscript figures from local, saved validation summaries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dluxshera.ml._vendor.plotneuralnet import layers_path
from dluxshera.ml.models import build_pairwise_correction_model
from dluxshera.ml.visualization import render_pairwise_correction_architecture_set

SEEDS = [11, 23, 47]
BLUE, ORANGE = "#246783", "#a85520"
ROOT = Path(layers_path()).resolve().parents[5]
DEFAULT = ROOT / "Results/ml_analysis"
PREFIX = "ml_regression_"


def paired(ax, frame, metric, labels):
    for seed, marker, style in zip(SEEDS, "os^", ["-", "--", ":"]):
        ax.plot([0, 1], frame.loc[seed, labels], marker=marker, ls=style,
                color=BLUE, markersize=4, label=f"Seed {seed}")
    ax.set_xticks([0, 1], labels)
    ax.set_xlim(-.18, 1.18)
    ax.set_ylabel(metric)


def panels(titles, widths):
    fig, axes = plt.subplots(1, len(titles), figsize=(7, 2.55),
                             width_ratios=widths, layout="constrained")
    for ax, title in zip(axes, titles):
        ax.set_title(title, loc="left", weight="bold", fontsize=9)
        ax.grid(axis="y", color=".88", linewidth=.5)
        ax.set_axisbelow(True)
    return fig, axes


def learning(runs):
    fig, axes = panels(["A   Structured grid", "B   Joint states", "C   Training-state diversity"], [1, 1, 1.55])
    selected = []
    for ax, study, expected in zip(axes, ["S06", "S07"], [[49.50, 48.09], [139.60, 127.72]]):
        ids = [study + "-E01", study + "-E02"]
        rows = runs[runs.experiment_id.isin(ids)]
        assert rows.validation_manifest_sha256.nunique() == 1
        selected.extend(rows.run_id)
        values = rows.pivot(index="seed", columns="experiment_id", values="best_fisher_rmse")[ids]
        assert list(values.index) == SEEDS
        np.testing.assert_allclose(values.mean(), expected, atol=.005)
        values.columns = ["Compact", "Expanded"]
        paired(ax, values, "Fisher-scaled RMSE" if ax == axes[0] else "", values.columns)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="outside lower center", ncol=3)
    ids = ["S07-E03", "S07-E04", "S07-E05", "S07-E06", "S07-E02"]
    rows = runs[runs.seed.eq(11)].set_index("experiment_id").loc[ids]
    selected.extend(rows.run_id)
    assert rows.validation_manifest_sha256.nunique() == rows.pairs_per_epoch.nunique() == 1
    np.testing.assert_allclose(rows.best_fisher_rmse, [172.65,167.97,165.34,136.58,129.75], atol=.006)
    ax = axes[2]
    ax.plot(range(5), rows.best_fisher_rmse, "o-", color=ORANGE)
    for i, row in enumerate(rows.itertuples()):
        ax.annotate(str(int(row.epochs_completed)), (i,row.best_fisher_rmse),
                    xytext=(7 if i == 3 else 0,7), textcoords="offset points", ha="center")
    ax.margins(x=.1,y=.22)
    ax.set_xticks(range(5), ["4,096","8,192","16,384","32,768","65,536"], rotation=30)
    ax.set_xlabel("Eligible science states")
    return fig, selected


def weak(data):
    names = ["Structured grid", "Joint states", "Radial mixture", "Ordinary"]
    fig, axes = panels(["A   Marginalized Schur · weakest 8", "B   Fixed registration · weakest 6"], [1,1.45])
    selected = []
    for ax, basis, count, models in zip(axes, ["Schur","Fixed"], [8,6], [names[:1],names[1:]]):
        for i, model in enumerate(models):
            rows = data.query("model == @model and reference == @basis and weak_dimension == @count")
            assert sorted(rows.seed) == SEEDS
            selected.extend(rows.run_id)
            residual, target = rows[["residual_share","target_share"]].mean()*100
            if model == "Ordinary":
                np.testing.assert_allclose([residual,target], [98.3,27.0], atol=.05)
            for x,y,color,hatch in [(i-.18,target,ORANGE,"//"),(i+.18,residual,BLUE,None)]:
                ax.bar(x,y,.32,color=color,hatch=hatch,edgecolor="white")
                ax.text(x,y+1 if hatch is None else y-7,f"{y:.1f}",ha="center",fontsize=8, color="black" if hatch is None else "white", bbox=None if hatch is None else dict(facecolor=color,edgecolor="none",pad=1))
        ax.axhline(count*5,color=".3",ls="--",lw=.8)
        ax.set_xticks(range(len(models)), models)
        ax.set_ylim(0,110)
    axes[0].set_ylabel("Squared energy in weak modes (%)")
    fig.legend([axes[0].patches[0],axes[0].patches[1],axes[0].lines[0]],
               ["Target correction","Residual","Isotropic reference"],loc="outside lower center",ncol=3,frameon=False)
    return fig, selected


def trade(data):
    fig, axes = panels(["A   Separation","B   Global state","C   Fisher mode groups"],[1,1,1.6])
    labels = ["Ordinary","Weighted"]
    for i,(field,expected) in enumerate(zip(["sep_mas","global_rmse","strong_rmse","middle_rmse","weak_rmse"],
            [[3.81,2],[122.72,163.19],[17.64,6.58],[20.25,8.62],[222.14,297.71]])):
        values = data.pivot(index="seed",columns="model",values=field)[["Ordinary","Strong weighted"]]
        assert list(values.index) == SEEDS
        values.columns = labels
        means = values.mean()
        np.testing.assert_allclose(means,expected,atol=.006)
        if i < 2:
            paired(axes[i],values,["RMSE (mas)","Fisher-scaled RMSE"][i],labels)
        else:
            for j,(color,marker) in enumerate([(BLUE,"o"),(ORANGE,"s")]):
                axes[2].scatter(i-2+(j-.5)*.18,means.iloc[j],color=color,marker=marker,label=labels[j] if i==2 else None)
    axes[2].set_xticks(range(3),["Strong","Middle","Weak"])
    axes[2].set_yscale("log")
    axes[2].set_ylabel("Fisher-scaled RMSE")
    axes[2].legend(frameon=False,loc="upper left")
    return fig, list(data.run_id)


def generate(source, out):
    if source.resolve() == out.resolve() or source.resolve() in out.resolve().parents:
        raise ValueError("Choose an output directory outside the synthesis archive")
    os.environ["SOURCE_DATE_EPOCH"] = "946684800"
    plt.rcParams.update({"font.size":8,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    figures, previews, arch, scripts = [out/p for p in ["figures","previews","source/architecture","source/results"]]
    for folder in [figures,previews,arch,scripts]:
        folder.mkdir(parents=True,exist_ok=True)
    manifest = {}
    inventory = source/"run_inventory.csv"
    runs = pd.read_csv(inventory)
    runs = runs[runs.snapshot.eq("selected") & runs.validation_artifact.eq("validation") & runs.test_evaluated.eq(False)]
    def record(name, function, paths, ids):
        rows = runs[runs.run_id.isin(ids)]
        manifest[name+".pdf"] = dict(generator=function, inputs={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            runs=rows[["run_id","seed","validation_population","validation_manifest_sha256"]].to_dict("records"))
    row = runs.set_index("run_id").loc["S07-E02-R001"]
    cfg = ROOT/row.config_source
    model = build_pairwise_correction_model(20,json.loads(cfg.read_text())["model"])
    result = render_pairwise_correction_architecture_set(model,output_dir=arch,cleanup_aux=True)
    assert result.overview.metadata["trainable_parameter_count"] == 3055060
    shutil.copytree(layers_path(), arch/"layers", dirs_exist_ok=True)
    for filename in ["LICENSE", "NOTICE.md"]:
        shutil.copy2(Path(layers_path()).parent/filename, arch/filename)
    (arch/"model_config.json").write_text(json.dumps(json.loads(cfg.read_text())["model"],indent=2))
    for view in [result.overview,result.encoder]:
        view.tex_path.write_text(view.tex_path.read_text().replace(layers_path()+"/", "layers/"))
        shutil.copy2(view.pdf_path, figures/view.pdf_path.name)
        record(view.pdf_path.stem,"render_pairwise_correction_architecture_set",[cfg,view.metadata_path],[row.name])
    follow = source/"optical_basis_followup"
    for suffix, function, path in [("learning_scaling",learning,inventory),
            ("weak_subspaces",weak,follow/"mode_projection_results.csv"),("science_tradeoff",trade,follow/"science_tradeoff.csv")]:
        fig, ids = function(runs if path == inventory else pd.read_csv(path))
        assert set(ids) <= set(runs.run_id)
        name = PREFIX+suffix
        fig.savefig(figures/(name+".pdf"))
        plt.close(fig)
        record(name,function.__name__,[path,inventory],ids)
    mirrors = follow/"mirrors.csv"
    schur = source/"schur_cross_sensitivity.csv"
    data = pd.read_csv(mirrors)
    fig, axes = panels(["A   Mirror assignment","B   Local optical sensitivity"],[1,1])
    selected = []
    for model, marker, color in zip(["Structured grid","Joint states","Radial mixture"],"os^",[BLUE,ORANGE,".35"]):
        rows = data.query("model == @model and metric == 'physical_nm'")
        values = rows.pivot(index="noll",columns="seed",values="corr")[SEEDS].mean(axis=1)
        axes[0].plot(values.index,values,marker=marker,color=color,ms=4,label=model)
        selected.extend(rows.run_id)
    sensitivity = pd.read_csv(schur)
    axes[1].bar(sensitivity.zernike,sensitivity.normalized_schur_cross_sensitivity,color=BLUE)
    axes[1].set_ylabel("Normalized Schur cross-sensitivity")
    axes[0].set_ylabel("M1/M2 residual correlation")
    for ax in axes:
        ax.set_xticks(range(4,12))
        ax.set_xlabel("Matched Noll index")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",frameon=False,ncol=3)
    name = PREFIX+"mirror_diagnostics"
    fig.savefig(figures/(name+".pdf"))
    plt.close(fig)
    record(name,"generate",[mirrors,schur],selected)
    sheet,axes = plt.subplots(3,2,figsize=(12,8),layout="constrained")
    for filename,ax in zip(manifest,axes.flat):
        png = previews/(Path(filename).stem+".png")
        subprocess.run(["gs","-q","-dSAFER","-dBATCH","-dNOPAUSE","-sDEVICE=png16m","-r300","-dTextAlphaBits=4","-dGraphicsAlphaBits=4",
                        "-sOutputFile="+str(png),str(figures/filename)],check=True)
        ax.imshow(plt.imread(png))
        ax.axis("off")
    sheet.savefig(out/"contact_sheet.pdf")
    sheet.savefig(out/"contact_sheet.png",dpi=135)
    plt.close(sheet)
    notes = {
        "pairwise_correction_model_overview": "Shared encoder, ordered comparator and Fisher-scaled science output.",
        "shared_cnn_encoder_detail": "Channel-height-width tensor shapes inspected on the expanded model. Box sizes compressed.",
        PREFIX+"learning_scaling": "Best validation Fisher-scaled RMSE. S06-E01/E02 and S07-E01/E02 compact/expanded. S07-E03/E04/E05/E06 and E02 at seed 11 for diversity. S01-E01 initial compact; S01-E03 fixed 0.001 optimizer; S05-E01 compact, E02 difference, E03 smaller, E04 expanded. Earlier screens are historical context.",
        PREFIX+"weak_subspaces": "Seed mean percentage of summed squared scaled energy; Schur weakest eight for grid, fixed-registration weakest six otherwise. Grid uses a local companion.",
        PREFIX+"science_tradeoff": "Separation RMSE (mas), global and grouped scaled RMSE. Arithmetic means across seeds, checkpoint selection is objective dependent. Ranks 1–6/7–14/15–20.",
        PREFIX+"mirror_diagnostics": "Mean within-seed Pearson correlation of physical nm residuals; separate local normalized Schur cross-sensitivity, both dimensionless.",
    }
    for filename, entry in manifest.items():
        entry["interpretation"] = notes[Path(filename).stem]
    (out/"figure_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    analysis = ROOT/"work/experiments/ml/analysis"
    shutil.copy2(analysis/"manuscript_figure_plan.md", out/"manuscript_figure_plan.md")
    shutil.copy2(analysis/"paper_figures_readme.md", out/"README.md")
    if Path(__file__).resolve() != (scripts/"paper_figures.py").resolve():
        shutil.copy2(__file__,scripts/"paper_figures.py")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=DEFAULT/"paper_synthesis")
    parser.add_argument("--output",type=Path,default=DEFAULT/"paper_figures")
    args = parser.parse_args()
    generate(args.source,args.output)

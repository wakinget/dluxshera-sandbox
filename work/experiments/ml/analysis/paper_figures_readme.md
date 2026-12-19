# SHERA manuscript figures

From the repository root, run the complete build with the project ML environment.

```sh
.venv/bin/python work/experiments/ml/analysis/paper_figures.py
.venv/bin/python work/experiments/ml/analysis/paper_figures.py --family identifiability --output /tmp/shera-review
.venv/bin/python work/experiments/ml/analysis/paper_figures.py --family architecture --tex-only
```

Use `--results-root` for an alternative Results tree, `--source` to override its ml_analysis/paper_synthesis directory, and `--output` for the destination. Family names and defaults are listed by `--help`. Install the project ML dependencies plus pandas, Astropy and Matplotlib. PDF architecture compilation requires pdflatex; preview rasterization uses Ghostscript. Source-only architecture mode writes TikZ and JSON plus vendored layers under source/architecture.

The default output is Results/ml_analysis/paper_figures. The full build writes eleven PDFs, 300 dpi PNG previews, a contact sheet and figure_manifest.json containing input hashes and revision. Individual builds write a family-specific manifest. Place figures according to manuscript_figure_plan.md. Rebuild the full suite after changing a family to synchronize the contact sheet and complete manifest. The executable implementation lives in the repository; source/results holds review copies.

Keep the Results layout for the ML Code Bundle 20260825, ML Training Datasets (including the S01 local smoke run and prepared nuisance shards), ml_eigenmodes, hpc_imports/ml and ml_analysis. The S12 scientific follow-up and closeout tables must both exist. Missing inputs raise errors identifying the path. The small tracked classification CSVs are transcriptions of the December manuscript tables. See the plan for the source checksum and evaluation contract.

Plots use Helvetica, Arial or DejaVu Sans in that order, embedded TrueType fonts for Matplotlib PDFs, and full-width placement. Seed lines connect matched training seeds. Shape and position distinguish series. Optical images use power-law intensity display and a symmetric linear difference scale. Architecture diagrams use the existing PlotNeuralNet palette. Seed spread denotes dispersion of trained models; repeated ordered records do not supply independent uncertainty estimates.

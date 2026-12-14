# SHERA regression figures

Copy the six PDFs in `figures/` to the manuscript graphics directory. See `manuscript_figure_plan.md` for placements and captions, and `contact_sheet.pdf` for editorial review.

From the repository root with the project ML environment active, run

```sh
python work/experiments/ml/analysis/paper_figures.py --source Results/ml_analysis/paper_synthesis --output Results/ml_analysis/paper_figures
```

The build uses PyTorch, pandas, NumPy, Matplotlib, the vendored PlotNeuralNet layers, pdflatex and Ghostscript (gs on PATH). The selected joint-state resolved model configuration is read from the local run inventory. Input hashes, run IDs and validation identities are in the manifest. Architecture sources include the vendored layers for standalone recompilation. Each PNG is rasterized from the final PDF at 300 dpi.

The plots summarize saved per-run validation measurements. Connecting lines pair training seeds across prescriptions. No uncertainty intervals are estimated from ordered records. The first three diversity points have 199 completed epochs and the last two have 600. Mode-group means calculated directly from science_tradeoff.csv are 17.64 to 6.58, 20.25 to 8.62 and 222.14 to 297.71. Small differences from the narrative summary reflect the reported input values; the source of the discrepancy is unresolved.

All six figures were reviewed as rasterized pages at full-width placement. Revisions separated encoder boxes from their labels, moved the seed legend below the learning panels, and moved target-energy labels inside bars to clear the isotropic reference. Some matched-seed markers coincide at the weighted-loss endpoints. The mirror comparison uses two panels; empirical PCs and the weighted-loss projection remain available in the archived diagnostics. Full-width placement is recommended for all six figures.

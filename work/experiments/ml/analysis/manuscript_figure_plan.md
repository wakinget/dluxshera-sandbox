# SHERA manuscript figure plan

Use full text width (approximately 7 inches). The inventory gives the proposed manuscript order. The regression captions and LaTeX examples below it describe retained material.

## December manuscript sequence and inventory

All files live under
`Results/ml_analysis/paper_figures/figures`. The generator is `paper_figures.py`;
the image and classifier-result panels use `manuscript_panels.py`.

| Order / section | PDF stem | Decision and source |
|---|---|---|
| 1 · Data construction | ml_dataset | New. Nominal May pair-grid FITS and pair plan, PREP-V3 nuisance shards and S01-E00-R001 saved ordered record. |
| 2 · Classification methods | classifier_overview | New. PairGridCNN in the handcrafted comparison notebook and DifferenceAttentionContrastiveCNN in the clean contrastive notebook, August 25 ML Code Bundle. |
| 3 · Regression methods | pairwise_correction_model_overview | Retain expanded S07-E02-R001 resolved config. |
| S1 · Architecture details | shared_cnn_encoder_detail | Retain encoder detail in supplement. |
| 4 · Attribution results | ml_classification | New. December manuscript Table 7, nominal grid only. Replaces redundant overall score plots. |
| 5 · Optical identifiability | ml_identifiability | New. Nominal conditional Fisher CSV, Table 9 and S07-E02 physical residuals from mirrors.csv. |
| 6 · Unresolved error | ml_regression_weak_subspaces | Revised. Mode projections plus S12 closeout runs.csv. Different validation populations. |
| 7 · Science loss | ml_regression_science_tradeoff | Revised S10 loss labels. Use science_tradeoff.csv. Keep S11 distance analysis separate. |
| 8 · Photon noise | ml_regression_photon_noise | Revised seed-level display of frozen_metrics.csv. Replaces separate global and separation plots. |
| S2 · Capacity and coverage | ml_regression_learning_scaling | Retain as supplementary context from run_inventory.csv. |
| S3 · Mirror diagnostics | ml_regression_mirror_diagnostics | Supplement only. Schur companion and earlier campaigns overlap the main conditional-Fisher comparison. |

## Methods · pairwise regression

**pairwise_correction_model_overview.pdf** belongs after the definition of the scaled pair target. It answers how two images produce one correction and complements the network prescription table.

*Caption.* A single encoder maps both component images into a common 256-dimensional representation. The regression head receives both embeddings and their ordered difference and predicts the 20-dimensional Fisher-scaled correction. Multiplication by the diagonal scale matrix converts this estimate to physical coordinates.

**shared_cnn_encoder_detail.pdf** belongs beside the architecture hyperparameters in supplementary Methods. It answers how spatial information becomes a fixed-width embedding. The model table can retain training details.

*Caption.* Shared convolutional encoder for the expanded regression model. Labels above the feature maps give channels, height and width. Each convolution is followed by batch normalization and ReLU. Adaptive average pooling and a two-layer projection yield one embedding per image. Box dimensions use a compressed scale.

## Results · learning continuous state corrections

**ml_regression_learning_scaling.pdf** belongs after the matched architecture comparisons. It answers whether increased capacity helps on both frozen benchmarks and whether joint-state coverage affects validation error. It can replace the compact-versus-expanded summary rows if exact means are retained in the text.

```latex
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{figures/ml_regression_learning_scaling.pdf}
  \caption{Best validation Fisher-scaled RMSE for matched compact and expanded CNNs on the structured grid (A) and joint states (B). Lines connect runs with the same seed within each benchmark. Mean RMSE falls by 2.9\% and 8.5\%, respectively. For the expanded CNN at seed 11 (C), the four smaller training populations are nested prefixes of the full population. Ordered pairs per epoch are fixed. Labels give completed epochs. Early stopping at 199 epochs for the smallest three populations couples state coverage to optimization duration.}
  \label{fig:ml-regression-learning-scaling}
\end{figure*}
```

## Results · optical degeneracy

**ml_regression_weak_subspaces.pdf** belongs after the definition of projected squared energy. It answers whether errors are preferentially assigned to weak directions, and complements the rank-sensitivity table.

*Caption.* Fractions of squared Fisher-scaled target and residual energy projected into the weakest modes, averaged across three training seeds on each saved synthetic validation population. The structured grid uses eight modes of a local nuisance-marginalized Schur companion. Historical renderer identity is uncertain. The full-dimensional evaluations use six modes of the fixed-registration basis. Dashed lines give the isotropic fractions for the indicated ranks. On the ordinary-loss joint-state benchmark the weak six capture 98.3% of residual energy and 27.0% of injected energy. These fractions depend on rank and energy weighting.

**ml_regression_mirror_diagnostics.pdf** belongs in the supplement beside the physical-unit aberration table. It answers which matched mirror coefficients exchange residuals. Keeping this separate leaves room to label the different reference matrices and energy denominators in the main figure.

```latex
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{figures/ml_regression_mirror_diagnostics.pdf}
  \caption{Matched M1 and M2 coefficients by Noll index. Panel A shows the mean of three seed-specific Pearson correlations between physical-coordinate validation residuals. Panel B shows normalized cross-sensitivity in the local Schur companion. The strong residual anticorrelations at indices 5, 6, 9 and 10 are consistent with ambiguous mirror assignment. Index 11 illustrates the limits of a matched-coefficient explanation.}
  \label{fig:ml-regression-mirror-diagnostics}
\end{figure*}
```

## Results · science recovery versus global accuracy

**ml_regression_science_tradeoff.pdf** belongs after the strong-mode weighting equation. It answers whether improving separation requires improving the entire vector. It complements the conditional bootstrap table, which retains reversal-grouped uncertainty.

*Caption.* S10-E01 ordinary loss and S10-E02 strong-mode weighting (strength 0.5) evaluated on the same synthetic validation pairs. Lines connect seeds 11 (circles), 23 (squares) and 47 (triangles). Mean separation RMSE decreases from 3.81 to 2.00 mas while mean global Fisher-scaled RMSE rises from 122.72 to 163.19. Panel C shows arithmetic means of seed-specific mode-group RMSEs on a log scale. Strong, middle and weak groups comprise descending Fisher ranks 1–6, 7–14 and 15–20. The comparison includes each objective's checkpoint selection.

## Registration and correction-distance generalization

Retain the distance-bin table or summarize the 4.04 to 3.64 mas change in text. The two smallest bins contain only 4 and 16 ordered records including reversals. The frozen sample includes 856 joint and 168 radial records. A connected distance curve would draw attention to the least supported intervals. These data concern single-step synthetic validation recovery.

**Dataset caption.** Upper row shows the V3 nominal pair-grid reference and a joint M1/M2 Noll 5 perturbation (+37.66 and −35.10 nm), followed by the signed difference divided by its pixel L2 norm. Intensities share a power-law display stretch; the classifier receives the linear difference. Lower row shows the ordered inputs for a V3 nuisance-grid regression example from the tiny S01 bring-up slice. Each image is divided by the same training scale (7667.584 counts). The printed entries are the two nonzero physical components of target B minus A. This grid example illustrates the target convention. Later V4 joint-state experiments sample continuous parameter combinations. The older single-axis V2 dataset is outside this comparison.

**Classifier caption.** A unit-norm 160 × 160 difference image enters four convolution–batch-normalization–ReLU stages. Labels give channels, square map width, kernel size and stride. A uses global average pooling. B retains a 20 × 20 map and uses learned spatial softmax weights (1 × 1 convolutions, 128 → 64 → 1) to sum features. A unit-length projection feeds the classifier and the dashed training-only contrastive objective. Both heads rank 20 independent logits and return two labels. The separate auxiliary-amplitude experiment is omitted.

**Classification caption.** Exact recovery requires both selected labels to match. Recall gives half credit for one match. Markers show nominal test means and bars show the reported standard deviation across three training seeds, with 6,840 held-out-level examples per seed. Levels 2 and 8 are held out on either axis, with zero-axis rows excluded.

**Identifiability caption.** A shows the normalized off-diagonal of the fixed-registration physical Fisher block for matched M1/M2 coefficients (Noll 4–11). B shows the fraction of correct mirror choices among correct and swapped assignments, for images containing exactly one member of that mirror pair; predictions assigning both or neither are excluded. Curves compare plain and contrastive CNNs averaged over three nominal-grid seeds. C shows mean within-seed Pearson correlation between matched physical residuals (nm) on S07-E02 joint-state validation. Modes 5, 6, 9 and 10 have near-parallel local sensitivities and strongly anticorrelated errors. Mode 11 illustrates why local column similarity alone cannot predict global inverse errors.

**Weak-subspace caption amendment.** Append to the A/B caption above: C shows three individual seeds per prescription (circle 11, square 23, triangle 47). For each pair let u and v be the eight M1 and M2 residuals in training-scaled coordinates. Sum the squared components of (u − v)/√2 over all pairs and divide by the summed squared norms of u and v. The complementary sum coordinate uses a plus sign. Mean fractions are 89.10% on the S10 ordinary-loss cohort (gray), and 91.66% and 91.83% for S12 E01 and E02 on frozen noisy pairs (blue). The populations and checkpoint selection differ across studies. A/B use full-vector energy and Fisher projectors. C uses optical-only energy and an equal-weight mirror projector.

**Photon-noise caption.** Single-step global Fisher-scaled RMSE (A) and physical binary-separation RMSE (B) for 1,024 frozen validation pairs at seen registration states, with photon noise on image B. Lines pair seed 11 (circle), 23 (square) and 47 (triangle) across augmentation alone and augmentation with independent-realization consistency (weight 0.05). Separation RMSE improves at seed 23 and increases at seeds 11 and 47. The 84.2% E01 improvement over zero correction uses global MSE. These data characterize one frozen evaluation recipe.

Report classification attribution before interpreting regression errors. At the transition, distinguish the conditional fixed-registration Fisher block from the registration-profiled Schur companion. Follow the weak-direction result with S10's separation/global tradeoff, then S12's limited noise contract. Keep amplitude dependence, complete attribution matrices, epoch histories, runtime and distance-bin plots supplementary. Treat S12 and S10 as separate observations. Keep the detailed seed and mode analyses in their study reports.

**Classifier provenance.** The two small tracked CSVs transcribe rounded nominal values from Tables 7 and 9 of the December manuscript PDF ending in `-2.pdf` (SHA256 `500e4045267cdff263d571a9523421a0ded0594c8f1f2b534c0443ab8307fd86`). Individual latest-campaign prediction exports, seed IDs and run configs were not located. The August notebooks use a stratified random split and some retain zero-axis rows. Their “CNN image model” row (0.510 exact) follows an attention-model assignment. Their focused exact-pair table requires both mirror labels in truth. Neither supplies the December held-out-level mirror metric. Confirm the transcriptions against the later prediction export before submission.

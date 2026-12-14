# SHERA manuscript figure plan

Use full text width (approximately 7 inches) throughout. Existing architecture and Results filenames can be replaced directly in the Overleaf figures directory. Equation and table references below use their scientific content because the local checkout does not supply the manuscript labels.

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

*Caption.* Ordinary and strong-mode-weighted training evaluated on the same synthetic validation pairs. Lines connect seeds 11 (circles), 23 (squares) and 47 (triangles). Mean separation RMSE decreases from 3.81 to 2.00 mas while mean global Fisher-scaled RMSE rises from 122.72 to 163.19. Panel C shows arithmetic means of seed-specific mode-group RMSEs on a log scale. Strong, middle and weak groups comprise descending Fisher ranks 1–6, 7–14 and 15–20. The comparison includes each objective's checkpoint selection.

## Registration and correction-distance generalization

Retain the distance-bin table or summarize the 4.04 to 3.64 mas change in text. The two smallest bins contain only 4 and 16 ordered records including reversals. The frozen sample includes 856 joint and 168 radial records. A connected distance curve would draw attention to the least supported intervals. These data concern single-step synthetic validation recovery.

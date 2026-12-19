# LaDe calibration point for S2 (SIM_SPEC section 4)

Sample: the S2 instances (4..7 tasks, 2..4 known areas, seed 0, as in s2_instances.csv); training days 05-01..07-31 (92 days) for every area.  Normalised series X_a / mu_a pooled over areas and days.

| Quantity | Value |
|---|---:|
| Instances | 150 |
| Area series pooled (mu_a > 0) | 426 |
| Pooled coefficient of variation of X_a / mu_a | 4.8211 |
| Spread c = CV * sqrt(3/2) (model CV = c sqrt(2/3)) | **5.905** |
| Pairwise correlation pairs (within instance, non-constant series) | 437 |
| Constant series (excluded from correlations) | 0 |
| Mean pairwise Pearson correlation of X_a | 0.0289 |
| Correlation rho = sqrt(mean correlation) (model correlation is rho^2) | **0.170** |

Fee F = 8 and quantile q = 0.5 are the LaDe point of the grid (SIM_SPEC section 4).

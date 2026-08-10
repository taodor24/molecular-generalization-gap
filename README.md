# Chemical Distance and Generalization in Molecular Property Prediction

![ROC-AUC vs max Tanimoto similarity to training set, by split type and dataset](figures/performance_vs_similarity.png)

*HistGBM ROC-AUC per max-Tanimoto similarity bin (cluster-bootstrap 95% CI). Marker size proportional to bin n.*

## Problem

Molecular property prediction benchmarks routinely use random train/test splits. Random splits place structurally similar molecules on both sides of the split, so a model can score well by interpolating within known chemical space rather than extrapolating to new scaffolds. This experiment quantifies how large that effect is on BBBP and BACE, and tests whether model error tracks continuously with the chemical distance between a test molecule and the training set. This reproduces a known effect from the applicability-domain literature — Sheridan and colleagues showed that max-similarity-to-training-set is a reliable predictor of prediction reliability — the contribution here is quantifying it as a continuous curve on two standard MoleculeNet benchmarks with explicit uncertainty.

## Approach

- **Featurization**: Morgan fingerprints (radius 2, 2048 bits) plus 6 physicochemical descriptors (MW, LogP, TPSA, HBD, HBA, RotBonds).
- **Splits**: Random 80/20 and Bemis-Murcko scaffold 80/20, each run over 5 seeds. Scaffold split implemented from scratch: group molecules by scaffold, sort groups by size descending, shuffle equal-size groups by seed, greedily fill train.
- **Models**: Logistic regression on fingerprints; HistGradientBoosting on fingerprints + descriptors. Fixed hyperparameters, no tuning on test data.
- **Evaluation**: ROC-AUC, PR-AUC, Brier score with bootstrap 95% CIs (1000 resamples). Results aggregated over 5 seeds. Similarity-binned CIs use a cluster bootstrap over unique molecules to account for dependence from pooling 5 seeds.
- **Core analysis**: For each test molecule, compute max Tanimoto similarity to any training molecule (BulkTanimotoSimilarity on bit fingerprints). Bin test predictions by this similarity and report ROC-AUC per bin. Bins with fewer than 30 pooled molecules are merged with the adjacent bin.

## Dataset

| Dataset | Source | Retained | Dropped (parse) | Dropped (dedup) |
|---------|--------|----------|-----------------|-----------------|
| BBBP    | DeepChem S3 | 1975 | 11 | 64 |
| BACE    | DeepChem S3 | 1513 | 0  | 0  |

BBBP: blood-brain-barrier permeability (binary). BACE: BACE-1 inhibition (binary).

## Results

All CIs are bootstrap 95%, averaged over 5 seeds.

| Dataset | Split    | Model | ROC-AUC              | PR-AUC | Brier |
|---------|----------|-------|----------------------|--------|-------|
| BBBP    | Random   | LR    | 0.918 [0.882, 0.949] | 0.966  | 0.089 |
| BBBP    | Random   | HGB   | 0.930 [0.897, 0.958] | 0.971  | 0.080 |
| BBBP    | Scaffold | LR    | 0.876 [0.833, 0.914] | 0.950  | 0.113 |
| BBBP    | Scaffold | HGB   | 0.902 [0.865, 0.934] | 0.962  | 0.103 |
| BACE    | Random   | LR    | 0.899 [0.863, 0.931] | 0.855  | 0.130 |
| BACE    | Random   | HGB   | 0.899 [0.863, 0.932] | 0.853  | 0.132 |
| BACE    | Scaffold | LR    | 0.868 [0.822, 0.910] | 0.820  | 0.140 |
| BACE    | Scaffold | HGB   | 0.860 [0.817, 0.901] | 0.781  | 0.153 |

PR-AUC baseline (positive rate in test set): BBBP random 0.754, BBBP scaffold 0.759, BACE random 0.436, BACE scaffold 0.379.

The random-vs-scaffold ROC-AUC gap (HGB) is estimated by a two-independent-sample bootstrap on pooled test predictions (1000 iterations, each resampling random and scaffold pools independently): BBBP mean +0.029 [+0.006, +0.049]; BACE mean +0.038 [+0.013, +0.062]. Both 95% CIs exclude zero. Per-seed deltas: BBBP mean 0.028, range [0.011, 0.058]; BACE mean 0.039, range [0.024, 0.069]. See `results/split_gap.csv`. The two test sets partially share molecule members across split types, so the independence assumption in this bootstrap is approximate.

### Similarity-binned performance (HistGBM, pooled over 5 seeds)

Bin edges: 0.0 / 0.3 / 0.4 / 0.5 / 0.6 / 1.0. Bins with fewer than 30 pooled molecules are merged.
For BACE random split, bins [0.0–0.6) contained only 72 molecules and were merged into one.
For BACE scaffold split, bins [0.0–0.4) contained 51 molecules (merged from two initial bins).

![Similarity distribution](figures/similarity_distribution.png)

*Bin sizes and positive rates (n / pos_rate, pooled across 5 seeds):*
*BBBP random: [0.0,0.3] 200/0.70, [0.3,0.4] 252/0.87, [0.4,0.5] 301/0.87, [0.5,0.6] 316/0.76, [0.6,1.0] 906/0.69.*
*BBBP scaffold: [0.0,0.3] 394/0.72, [0.3,0.4] 451/0.83, [0.4,0.5] 380/0.80, [0.5,0.6] 280/0.81, [0.6,1.0] 470/0.66.*
*BACE random: [0.0,0.6] 72/0.33, [0.6,1.0] 1443/0.44.*
*BACE scaffold: [0.0,0.4] 51/0.24, [0.4,0.5] 61/0.49, [0.5,0.6] 146/0.37, [0.6,1.0] 1257/0.38.*

## Key finding

Scaffold splits produce test sets with systematically lower max-Tanimoto similarity to the training set. Once test molecules are stratified by similarity, random and scaffold splits show comparable ROC-AUC within the same bin — for BBBP, the two curves nearly coincide across all bins. The bootstrapped difference in pooled ROC-AUC (random minus scaffold) excludes zero for both datasets: +0.029 [+0.006, +0.049] for BBBP HGB and +0.038 [+0.013, +0.062] for BACE HGB. The monotonic-degradation claim holds in aggregate but not uniformly. The BBBP [0.30, 0.40] bin underperforms the [0.00, 0.30] bin (random: 0.70 vs 0.84, scaffold: 0.76 vs 0.81). With only 32 negatives out of 252 molecules (random) and 78 of 451 (scaffold), the AUC estimates are unstable (random 95% CI: [0.56, 0.83]); the anomaly is unexplained.

On BACE scaffold, logistic regression outperforms HistGradientBoosting across all 5 seeds (seed-level mean difference +0.008 ROC-AUC, range [+0.001, +0.019]), the reverse of random split where both models tie at 0.899. The marginal CIs overlap and a direct bootstrap on this difference was not computed, but the direction is consistent across all seeds. This pattern — higher-capacity model losing under distribution shift while tying under random split — is consistent with overfitting to the random-split training distribution.

## Limitations

- **BBBP label noise**: BBBP has well-documented label quality issues; some fraction of the measured variance in per-seed results reflects noisy labels rather than generalization signal.
- **Dataset size**: Both datasets contain fewer than 2000 molecules. Similarity bins in low-similarity regions are thin, particularly for BACE, making bin-level estimates unreliable.
- **Scaffold split as a proxy**: Bemis-Murcko scaffold split is a coarser approximation of prospective generalization than time-based or cluster-based splits. It does not capture all forms of distribution shift relevant to drug discovery.
- **Scaffold seed variance**: The scaffold split shuffles only equal-size scaffold groups; most scaffolds are singletons, so 5 seeds produce nearly identical test sets. Mean pairwise Jaccard of test-set membership across seeds: BBBP scaffold 0.331, BACE scaffold 0.465, vs BBBP random 0.113, BACE random 0.111. The scaffold seed spread substantially underestimates the variance of the true scaffold-split estimand.
- **Single fingerprint family**: All similarity computations use Morgan fingerprints. A different fingerprint (e.g., MACCS keys, pharmacophoric) would produce a different similarity distribution and potentially different binning results.
- **No external validation**: All results are internal to the provided datasets. Conclusions about prospective generalization cannot be drawn without an external held-out set from a different assay or time period.

## Reproducibility

Python 3.14.0, dependencies pinned in `requirements.txt`.

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run.py
```

Data is downloaded automatically to `data/raw/` on first run; subsequent runs use the cache. Runtime is approximately 3–5 minutes on a laptop CPU. All outputs are written to `results/` and `figures/`.

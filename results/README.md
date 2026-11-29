# Results

Run records downloaded from the Kaggle notebooks in [`notebooks/kaggle/`](../notebooks/kaggle/), and the tables built from them. Validation means the same 214 windows for every model; test means the held-out Kaggle set, which reports only the benchmark score. Each Kaggle run's full log is `notebooks/kaggle/<stage>/run_log.txt`.

## Files

| Path | Contents |
|:--|:--|
| `resgru/`, `fmgwaclu/`, `convlstm/`, `patchafno/` | round one, seed 42: `summary.json` (best epoch, scores, timing) and `train_log.csv` (one row per epoch) |
| `final/` | final round: ResGRU-UNet seed 1337, seed ensembles and calibration |
| `seeds_resgru/`, `seeds_afnov4/` | seeds 1 to 3 of each finalist (original runs, before the leak audit) |
| `leakcheck/` | the leak audit: STL on training and validation hours separately, every model rescored with the corrected input |
| `clean_resgru/`, `clean_afnov4/` | leak-free retraining of the two finalists, seeds 42, 1337, 1, 2, 3 |
| `clean_round/` | leak-free re-analysis: five-seed analysis, regression metrics, maps, hybrid, ridge, and `not_retrained_check.json` |
| `analysis/analysis.json` | five-seed statistics, block bootstrap, breakdowns by lead hour, month and concentration (original runs) |
| `ablations_a/`, `ablations_b/` | the four single-change variants (H1 to H4) |
| `regression/regression_metrics.json` | MAE, RMSE, R² and benchmark score for every model on validation |
| `baselines/baselines.json` | persistence and seasonal naive on validation |
| `ridge/ridge.json` | ridge regression: penalty search, weights, validation metrics |
| `hybrid/hybrid.json` | the gradient-boosted correction: out-of-fold scores per month, the rule and its verdict |
| `maps/maps.json`, `maps/maps.npz` | per-cell error maps (five-seed means), as 140 x 124 arrays |
| `stats_check/stats_check.json` | the normalization statistics every run loaded equal a recomputation from training hours only (largest difference 6.6e-6) |
| `model_verify_leakfree/verify.json` | the published Kaggle model (version 3) reproduces the submitted leak-free forecasts exactly |
| `test_scores.csv` | every test score of the study, with the submission description |
| `earlier_iterations.csv` | test score at each development iteration |

`maps.npz` holds per-cell averages over the validation windows, including the mean PM2.5 per cell. It is a summary, not the competition data.

**Leak audit.** Two inputs read validation hours in the original runs: the static STL residual spread and the training episode masks, both from a robust STL of each whole month. The finalists were retrained with STL on training hours only, and the tables below give their leak-free numbers. Without retraining, the corrected input moved every model's validation score by 0.0003 to 0.0010 and changed no ranking; retrained, the finalists scored slightly higher than before. FMG-WACLU, patch AFNO, ConvLSTM and the ablations keep their original runs; their validation scores may be optimistic by up to 0.0007. The test set is unaffected.

## Round one

Seed 42, same pipeline, no ensemble or calibration. ResGRU-UNet and AFNO V4: leak-free runs.

| Network | Parameters | Validation | Test | Against AFNO V4 |
|:--|--:|--:|--:|:--|
| ResGRU-UNet | 7.12M | 0.9178 | 0.8806 | better |
| AFNO V4 | 6.98M | 0.9113 | 0.8759 | reference |
| FMG-WACLU | 3.45M | 0.9099 | 0.8710 | tie |
| patch AFNO | 5.71M | 0.9031 | 0.8530 | worse |
| ConvLSTM | 19.0M | 0.8945 | 0.8452 | worse |

A network is better than AFNO V4 only if it leads by more than 0.003 on validation and also scores higher on test; a smaller validation gap is a tie. The rule was fixed before training.

## Two and five seeds

Leak-free runs. With two seeds, the ensembles lead 0.9186 against 0.9134 on validation without calibration (0.9207 against 0.9146 with calibration, in sample), and 0.8902 against 0.8832 on test with calibration.

| | AFNO V4 | ResGRU-UNet | Gap |
|:--|--:|--:|--:|
| Single seeds, validation, mean | 0.91198 | 0.91699 | +0.00501 |
| standard deviation | 0.00062 | 0.00094 | |
| Five-seed mean, validation | 0.91492 | 0.91996 | +0.00504 |
| + calibration (one month out) | 0.91513 | 0.92144 | +0.00631 |
| Single seeds, test, mean | 0.87608 | 0.88024 | +0.00416 |
| standard deviation | 0.00059 | 0.00062 | |
| Five-seed mean, test | 0.8800 | 0.8840 | +0.0040 |
| + calibration, test | 0.8852 | 0.8915 | +0.0063 |

The 95% block-bootstrap interval of the five-seed validation gap is [+0.00430, +0.00580] (blocks of 13 consecutive windows within each month, 2,000 resamples). Every ResGRU-UNet seed beats every AFNO V4 seed on validation and on both parts of the test set (25 of 25 pairs).

## Regression metrics on validation

MAE and RMSE in µg/m³, over all 5.9 x 10⁷ values. AFNO V4 and ResGRU-UNet: leak-free runs. Skill is the RMSE reduction against persistence. Test labels are hidden, so these metrics exist on validation only.

| Model | MAE | RMSE | R² | Skill | Score |
|:--|--:|--:|--:|--:|--:|
| Persistence | 10.44 | 26.46 | 0.767 | 0.0% | 0.8515 |
| Seasonal naive (24 h) | 11.53 | 26.80 | 0.761 | -1.3% | 0.7907 |
| Ridge regression | 8.51 | 21.48 | 0.847 | 18.8% | 0.8637 |
| patch AFNO, seed 42 | 6.85 | 19.02 | 0.880 | 28.1% | 0.9031 |
| ConvLSTM, seed 42 | 7.05 | 18.93 | 0.881 | 28.5% | 0.8945 |
| FMG-WACLU, seed 42 | 7.14 | 19.32 | 0.876 | 27.0% | 0.9099 |
| AFNO V4, seed 42 | 7.32 | 20.37 | 0.862 | 23.0% | 0.9113 |
| ResGRU-UNet, seed 42 | 6.65 | 18.84 | 0.882 | 28.8% | 0.9178 |
| AFNO V4, five-seed mean | 7.05 | 19.61 | 0.872 | 25.9% | 0.9149 |
| + calibration | 7.81 | 21.02 | 0.853 | 20.6% | 0.9151 |
| ResGRU-UNet, five-seed mean | 6.34 | 18.20 | 0.890 | 31.2% | 0.9200 |
| + calibration | 7.14 | 19.86 | 0.869 | 24.9% | 0.9214 |
| + LightGBM correction (hybrid, out of fold) | 6.39 | 17.83 | 0.894 | 32.6% | 0.9060 |

Calibration raises the benchmark score but worsens MAE, RMSE and R². On the test set, ridge regression scores 0.7951 and persistence 0.7910.

## Hybrid

A LightGBM model predicts the error of the uncalibrated ResGRU-UNet five-seed ensemble in log(1 + y). The rule, fixed before the run: fit on the validation windows of three months, predict the fourth, and call the hybrid better only if its pooled score is higher and it wins in at least three of four months.

| Held-out month | Ensemble | Hybrid | Change |
|:--|--:|--:|--:|
| April | 0.9160 | 0.9000 | -0.0160 |
| July | 0.9099 | 0.8950 | -0.0150 |
| October | 0.9279 | 0.9214 | -0.0065 |
| December | 0.9259 | 0.9073 | -0.0185 |
| Pooled | 0.9200 | 0.9060 | -0.0140 |

Verdict: no gain. RMSE and R² improve slightly, but episode SMAPE rises from 0.233 to 0.303. Under the rule the hybrid was not eligible for a test submission. After the verdict it was fitted on all four months and scored on the test set once, for the record: 0.8613 private and 0.8773 public, against 0.8840 and 0.8972 for the uncalibrated ensemble (`test_scores.csv`).

## Ablations

One change to one finalist, seed 42, run before the leak audit and compared with the original runs. d is the validation change from the family's original five-seed mean, d/G its share of the 0.00484 gap. A change counts only if it moves validation by more than max(2 sd, 0.002).

| Hypothesis | Change | d | d/G | Test |
|:--|:--|--:|--:|--:|
| H1 | AFNO V4, skips fuse all 10 hours | +0.00113 | +0.23 | 0.8748 |
| H2 | AFNO V4, zero-padded FFT | -0.00084 | -0.17 | 0.8745 |
| H3 | AFNO V4, no soft threshold | -0.00052 | -0.11 | 0.8758 |
| H4 | ResGRU-UNet, ConvGRU replaced | -0.00174 | -0.36 | 0.8798 |

None passes the threshold at one seed.

## Pipeline against backbone

The same network in its own earlier pipeline and in the V4 pipeline (test, seed 42, no ensemble or calibration).

| Network | Own pipeline | V4 pipeline | Gain |
|:--|--:|--:|--:|
| ResGRU-UNet | 0.8506 | 0.8806 | +0.0300 |
| FMG-WACLU | 0.8465 | 0.8710 | +0.0245 |
| patch AFNO | 0.8218 | 0.8530 | +0.0312 |

ResGRU-UNet: leak-free run. At the same setting the gap between ResGRU-UNet and AFNO V4 is +0.0047. AFNO V4's own test gain over V3 (+0.0224) splits into +0.0147 from the per-seed changes, +0.0024 from the two-seed ensemble and +0.0054 from calibration.

## Development iterations

Test score at each iteration ([`earlier_iterations.csv`](earlier_iterations.csv)). Iterations 1 to 4 were chosen on a random validation split, which leaked; iteration 5 introduced the temporal hold-out.

| Iteration | Model | Test |
|:--|:--|--:|
| 1 | patch AFNO, random split | 0.8218 |
| 2 | ResGRU-UNet | 0.8506 |
| 3 | ResGRU-UNet, fine-tuned on episode peaks | 0.8594 |
| 4 | ResGRU-UNet, quantile blends | 0.8648 |
| 5 | AFNO with a SimVP translator, blended with ResGRU-UNet; temporal hold-out | 0.8561 |
| 6 | AFNO V3 | 0.8609 |
| 7 | AFNO V4 | 0.8833 |
| 8 | ResGRU-UNet in the V4 pipeline, five seeds, calibration (leak-free) | 0.8915 |

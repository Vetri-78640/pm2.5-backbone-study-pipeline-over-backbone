<div align="center">

# Pipeline Over Backbone

### A Controlled Study of Deep Networks for PM<sub>2.5</sub> Forecasting over India

**Vetriselvan R**, Newton School of Technology, Rishihood University

[![Paper](https://img.shields.io/badge/paper-PDF-b31b1b.svg)](paper/paper.pdf)
[![License: MIT](https://img.shields.io/badge/license-MIT-2a78d6.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/built%20with-PyTorch-ee4c2c.svg)](https://pytorch.org)

[Paper](paper/paper.pdf) - [Results](results/README.md) - [Notebooks](notebooks/) - [Data](data/README.md) - [Citation](#citation)

</div>

<br>

<p align="center">
  <img src="paper/figures/fig_teaser.png" width="720" alt="Gain in held-out test score from moving each network into the shared pipeline, against the gain from choosing ResGRU-UNet over AFNO V4 inside it">
</p>

<p align="center"><em>Moving a network from its own earlier pipeline into the shared pipeline raised its held-out test score by 0.025 to 0.031 (coloured).<br>Choosing ResGRU-UNet over AFNO V4 inside that pipeline added 0.0042 to 0.0063 (grey).</em></p>

## Overview

Deep networks for gridded air-quality forecasting are usually compared with their inputs, validation, loss and post-processing changed along with the architecture, so a gain cannot be credited to the network. This study separates the two.

It forecasts PM2.5 over all of India 16 hours ahead, on a 140 x 124 grid of WRF-Chem fields, and trains five networks inside one fixed, physics-informed pipeline. Only the network changes. Decision rules were written down before each stage, and the two finalists were run with 1, 2 and 5 seeds. After a leak audit, both finalists were retrained with inputs that read training hours only; every finalist number here comes from those runs ([leak audit](#leak-audit)).

The [paper](paper/paper.pdf) gives the full method, the statistics, the ablations, an ML + DL hybrid, the threats to validity and every test score.

## Key findings

**1. The pipeline matters more than the network.**
Moving the same network into the shared pipeline raised its held-out test score by 0.025 to 0.031. That is 6 to 7 times the gain from choosing between the two best networks, and 4.8 times the gap with the full recipe.

**2. Inside one pipeline, the convolutional-recurrent U-Net wins.**
ResGRU-UNet beats the adaptive Fourier neural operator AFNO V4 on all 25 seed pairs (exact rank test, p ≈ 0.004), on both parts of the test set, at every lead hour, in every month and on every regression metric. It is also cheaper: 25.7 against 47.2 ms per forecast and 0.23 against 1.36 GB of GPU memory on a T4.

**3. Rankings and post-processing depend on the metric.**
In round one, AFNO V4 is second on the benchmark score but last on MAE, RMSE and R²; ConvLSTM is last on the score but second on RMSE and R². Per-hour calibration raises the benchmark score but worsens MAE, RMSE and R²: it lowers the MAE on the 1.8% of values that are pollution episodes by 6.1% and raises it on the other values by 13.4%.

## Results

### Main results

Validation: 214 windows, 5.9 x 10<sup>7</sup> values. Test: 218 windows from 2017 with hidden targets, scored by the organizers' server (private part). MAE and RMSE in µg/m³. The benchmark score combines global SMAPE, episode SMAPE and episode correlation; higher is better.

| Model | MAE | RMSE | R² | Val score | Test score |
|:--|--:|--:|--:|--:|--:|
| Persistence | 10.44 | 26.46 | 0.767 | 0.8515 | 0.7910 |
| Seasonal naive (24 h) | 11.53 | 26.80 | 0.761 | 0.7907 | |
| Ridge regression | 8.51 | 21.48 | 0.847 | 0.8637 | 0.7951 |
| AFNO V4, five seeds | 7.05 | 19.61 | 0.872 | 0.9149 | 0.8800 |
| AFNO V4, five seeds + calibration | 7.81 | 21.02 | 0.853 | 0.9151 | 0.8852 |
| ResGRU-UNet, five seeds | **6.34** | 18.20 | 0.890 | 0.9200 | 0.8840 |
| ResGRU-UNet, five seeds + calibration | 7.14 | 19.86 | 0.869 | **0.9214** | **0.8915** |
| ResGRU-UNet, five seeds + LightGBM correction | 6.39 | **17.83** | **0.894** | 0.9060 | 0.8613 |

- **Five seeds:** the mean forecast of five networks trained with different seeds.
- **Calibration:** one factor per lead hour, fitted on validation. The validation scores of these rows use factors fitted with the scored month left out.
- **LightGBM correction:** out of fold (fitted on three months, applied to the fourth). It lowers RMSE but also the benchmark score, so it is reported and not adopted. Its test score was taken after that verdict, with the correction fitted on all four months.
- **Seasonal naive** has no test score: for lead hours 1 to 14 the hour 24 h earlier lies before the ten input hours, which is all the test windows provide.

Validation scores are higher than test scores, but validation ranks 25 network forecasts much as the test does (Spearman 0.91).

### Round one: five networks, one pipeline

Seed 42, no ensemble or calibration. ResGRU-UNet and AFNO V4: leak-free runs.

| Network | Design | Params | Val score | Test score |
|:--|:--|--:|--:|--:|
| ResGRU-UNet | conv U-Net; ConvGRU unrolled over the 16 lead hours | 7.12M | **0.9178** | **0.8806** |
| AFNO V4 | per-hour conv encoder; AFNO blocks at two scales; temporal translator | 6.98M | 0.9113 | 0.8759 |
| FMG-WACLU | ConvLSTM U-Net with wind physics | 3.45M | 0.9099 | 0.8710 |
| patch AFNO | AFNO blocks on 4 x 4 patches | 5.71M | 0.9031 | 0.8530 |
| ConvLSTM | ConvLSTM; spectral block; wind-shift advection | 19.0M | 0.8945 | 0.8452 |

### Every seed

<p align="center">
  <img src="paper/figures/fig_seed_spread.png" width="520" alt="Validation and test scores of every seed of AFNO V4 and ResGRU-UNet">
</p>

Every ResGRU-UNet seed beats every AFNO V4 seed, on validation and on both parts of the test set. The five-seed validation gap is +0.00504, with a 95% block-bootstrap interval of [+0.00430, +0.00580].

### Lead time

<p align="center">
  <img src="paper/figures/fig_lead_metrics.png" width="860" alt="Validation MAE, RMSE and R² by lead hour for the baselines and the two finalists">
</p>

ResGRU-UNet is best at every lead hour. Its R² falls from 0.992 at hour 1 to 0.824 at hour 16, against 0.985 to 0.674 for persistence.

### Where the error is

<p align="center">
  <img src="paper/figures/fig_maps.png" width="860" alt="Time-averaged validation maps: mean PM2.5, episode frequency, MAE of persistence and of ResGRU-UNet, the MAE difference to AFNO V4, and R² over time">
</p>

*Time-averaged validation maps. (a) Mean PM2.5. (b) Share of hours that are episodes. (c, d) MAE of persistence and of the ResGRU-UNet five-seed mean. (e) MAE difference, ResGRU-UNet minus AFNO V4 (blue: ResGRU-UNet lower). (f) R² of each cell's time series, ResGRU-UNet.*

### Leak audit

The windows never shared hours, but two inputs did read validation hours: the static STL residual spread and the episode masks that weight the training loss came from a robust STL of each whole month. The audit (`src/leakcheck.py`, `results/leakcheck/`) reran STL on the training hours of each month alone.
- **Effect without retraining:** every model's validation score moved by 0.0003 to 0.0010; no ranking changed.
- **Retrained finalists:** all ten runs (`results/clean_resgru/`, `results/clean_afnov4/`) scored slightly higher than before, so the leak gave no advantage; the re-analysis is in `results/clean_round/`.
- **Not retrained:** FMG-WACLU, patch AFNO, ConvLSTM and the four ablations; their validation scores may be optimistic by up to 0.0007.
- **Test set:** unaffected. It is from 2017, and every statistic applied to it comes from the 2016 training months.
- **Guard:** `tests/test_no_leak.py` checks that windows, statistics and the clean STL inputs use training hours only.

All result tables: [`results/README.md`](results/README.md).

### Real-data check and live demonstration

Separate from the controlled comparison (Appendix D of the paper): ResGRU-UNet fine-tuned on real NOAA GFS weather and Copernicus CAMS PM<sub>2.5</sub> for December 2025 to November 2026, tested once on November 2026 against CAMS (not monitoring stations).

| Model | Score | MAE | RMSE | R<sup>2</sup> |
|:--|--:|--:|--:|--:|
| Persistence | 0.8479 | 7.55 | 15.60 | 0.750 |
| Study network, not retrained | 0.8725 | 6.26 | 12.37 | 0.843 |
| Fine-tuned on real data | **0.9014** | 4.90 | 9.44 | 0.909 |
| Trained from scratch | 0.8988 | **4.82** | **9.30** | **0.911** |

Over Delhi, 12 hours ahead, CAMS gave 126 ug/m3: the fine-tuned network 136, the study network 283. One seed, nine training months, one winter; treat it as a check, not a result of the study.

Against 361 Indian monitoring stations (OpenAQ, November 2026, `results/station_eval/`) it is about as accurate as CAMS itself: MAE 38.5 and RMSE 65.1 ug/m3, against 38.6 and 65.8 for CAMS and 41.9 and 69.8 for persistence (8% lower RMSE than persistence at +16 h). It forecasts too low where pollution is high (highest-reading quarter of stations: observed 135, forecast 99 ug/m3). The 39% above is measured against CAMS, not against stations.

- Live page (experimental, refreshed twice a day): https://huggingface.co/spaces/imvetri/pm25-live-india
- Model: https://huggingface.co/imvetri/resgru-unet-pm25-live; latest input and forecast: https://huggingface.co/datasets/imvetri/pm25-live
- A learned sharpener (`src/downscale.py`, trained on the WRF-Chem fields) adds fine detail to the coarser CAMS-based maps as a labelled option; on held-out 2016 hours it lowered the RMSE of the coarse map from 7.95 to 5.74 ug/m3. The added structure is learned from 2016, not measured.
- Code and records: `live/`, `src/realtrain.py`, `results/real_data/`, `results/downscale/`.

## Method

<p align="center">
  <img src="paper/figures/fig_overview.png" width="860" alt="One pipeline for every network: inputs, physics channels, the backbone, the persistence residual, post-processing and the forecast">
</p>

### Data

WRF-Chem fields released for the ANRF AISEHack 2026, Phase 2, Theme 2 challenge (IIT Delhi) on Kaggle:
- **Grid:** 140 x 124 cells, about 25 km each, over India.
- **Period:** April, July, October and December 2016, hourly.
- **Windows:** 10 input hours to 16 forecast hours.
- **Test:** 218 windows with hidden targets.

The data are simulations, not station measurements.

### Pipeline

The same for every network:
- **Inputs:** 20 channels per cell and hour: 9 fields, 4 physics channels (wind speed, ventilation, advection, tendency), the daily cycle and 4 static maps.
- **Output:** every network predicts the change of log(1 + PM2.5) from the last input hour, with a zero-initialized last layer, so an untrained network equals persistence.
- **Split:** validation is the last 18% of each month after a 12-hour gap, because windows one hour apart share 96% of their hours and a random split leaks. Normalization, climatology, the STL spread channel and the training episode masks use training hours only.
- **Loss:** combines a log-space Huber term with the three terms of the benchmark score, weighted toward later lead hours.
- **Post-processing:** seed ensembles and one calibration factor per lead hour, for the two finalists.

### Benchmark score

```math
S = w_1\left(1-\frac{G}{2}\right) + w_2\,\frac{1+\rho}{2} + w_3\left(1-\frac{E}{2}\right)
```

- $G$ is the SMAPE over all cells and hours.
- $E$ is the SMAPE over episode cells.
- $\rho$ is the Pearson correlation over episode cells, computed per hour and averaged.

An hour is an episode when the cell's robust STL residual is above 3 times its standard deviation and PM2.5 is above 1 µg/m³: 1.8% of validation values. The weights are not disclosed, so validation uses $w_i = 1/3$.

### Study design

- **Rule fixed before training:** a network is better than AFNO V4 only if it leads by more than 0.003 on validation and also scores higher on test.
- **Three stages:** five networks on one seed; the two finalists with two seeds and the full recipe; then five seeds per finalist with a block bootstrap.
- **Ablations:** four single-change ablations, with predictions written before the runs.
- **Hybrid:** a LightGBM correction of the ensemble, tested by leaving one month out.
- **Verification:** before training, every training run re-evaluated the original AFNO V4 checkpoint in the shared code: the round-one and ablation runs reproduced its validation score to five decimals, and the ten leak-free runs within 0.002 (their spread channel differs). The leak audit and the analysis stages carry 79 automated checks: 72 pass, and 7 fail by design for the models that were not retrained, whose scores are checked against the leak audit instead.

Each network is ported from its original notebook, and the port is checked to give exactly the original's output for the same weights.

## Repository layout

```
src/                 shared pipeline and all networks (study.py), stage sources, local loader
scripts/             builders for each Kaggle notebook, the ablation verdict, Kaggle tools
tests/               config test, port check (local_check.py), dry run of every stage
notebooks/           six local notebooks with outputs
notebooks/kaggle/    the Kaggle notebooks exactly as they ran, each with its run log
configs/             study settings (study.yaml), checked against the code by a test
results/             run records from Kaggle and the result tables
reference/           the AFNO V4 training script and the original notebooks of the ported networks
paper/               paper.tex, paper.pdf and figures
data/                download steps (data/README.md); no data included
```

## Reproduce

### Install

```bash
git clone https://github.com/Vetri-78640/pm2.5-backbone-study-pipeline-over-backbone.git
cd pm2.5-backbone-study-pipeline-over-backbone
pip install -e ".[dev]"            # or: pip install -r requirements.txt
```

### Data

Accept the competition rules on Kaggle, then follow [`data/README.md`](data/README.md). The data are not part of this repository.

### Trained weights

The five leak-free ResGRU-UNet networks of the main results, with the 16 calibration factors, the normalization statistics and the leak-free STL files, are on Kaggle: [imvetri0/resgru-unet-pm25](https://www.kaggle.com/models/imvetri0/resgru-unet-pm25) (version 3; versions 1 and 2 hold the original networks). With the challenge data attached, their five-seed mean reproduces exactly the forecasts that scored 0.8915 with calibration and 0.8840 without on the test set (difference 0; checked in `notebooks/kaggle/model_verify_leakfree/`).

### Tests

```bash
pytest                                          # config against the code, seconds
pytest -m dryrun                                # every stage on synthetic data and the port check, CPU, about 35 min
python tests/local_check.py reference/originals # port check only
```

### Notebooks

Each local notebook imports the code exactly as it ran on Kaggle (through `src/local.py`) and retrains nothing.
- Notebooks 01, 02, 03 and 05 need the downloaded data; 04 and 06 read only `results/`.
- All run on a laptop CPU; `03_models` takes about 3.5 minutes.

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_and_eda.ipynb
```

| Notebook | Contents |
|:--|:--|
| `01_data_and_eda` | files, grid, PM2.5 in space and time, predictability, transport |
| `02_preprocessing` | physics channels, normalization, episode masks, temporal split, hour estimation |
| `03_models` | the networks, a forward pass on a real window, the port check |
| `04_training` | recipe, loss, regularization, training curves |
| `05_evaluation` | score, baselines recomputed from raw data, MAE / RMSE / R², calibration |
| `06_analysis_and_ablations` | decision rules, the three stages, maps, ablations |

### Kaggle stages

Each stage in `notebooks/kaggle/` is built from `src/` by a script in `scripts/` and ran on Kaggle; the training stages used one T4 GPU.

<details>
<summary>Run a stage again</summary>

<br>

```bash
uvx --python 3.12 --from kaggle==2.2.5 --with six kaggle kernels push -p notebooks/kaggle/<stage> --accelerator NvidiaTeslaT4
```

| Stage | Builder |
|:--|:--|
| round one: `resgru`, `fmgwaclu`, `convlstm`, `patchafno` | `build_notebooks.py` |
| final round: `final` | `build_final.py` |
| seeds 1 to 3: `seeds_resgru`, `seeds_afnov4` | `build_seeds.py` |
| five-seed analysis: `analysis` | `build_analysis.py` |
| ablations: `ablations_a`, `ablations_b` | `build_ablations.py` |
| regression metrics, baselines, ridge, maps, hybrid | `build_regression.py`, `build_baselines.py`, `build_ridge.py`, `build_maps.py`, `build_hybrid.py` |
| persistence on the test set: `persistence` | none |
| check of the published weights: `model_verify` (version 1), `model_verify_leakfree` (version 3) | none |
| leak audit: `leakcheck` (and its CPU dry run, `leakcheck_dryrun`) | `build_leakcheck.py` |
| leak-free retraining: `clean_resgru`, `clean_afnov4_a`, `clean_afnov4_b` | `build_clean.py` |
| leak-free re-analysis: `clean_round` (and `clean_round_dryrun`) | `build_clean_round.py` |

- **Builders overwrite.** The builders write into `notebooks/kaggle/` and would overwrite the notebooks that ran, so run them in a copy.
- **Rebuilt notebooks.** They differ from the committed ones in two ways. The round-one notebooks hard-coded seed 42, where `study.py` now reads a top-level `SEED` (three lines). And two comment lines in `src/` were reworded after the runs.
- **Inputs.** Each notebook expects the competition data and the AFNO V4 run output (`imvetri0/afno-v4`) attached on Kaggle; the leak-free stages also expect the leak-audit output.

</details>

## Citation

```bibtex
@misc{vetriselvan2026pipeline,
  author       = {{Vetriselvan R}},
  title        = {Pipeline Over Backbone: A Controlled Study of Deep Networks for {PM2.5} Forecasting over {India}},
  year         = {2026},
  howpublished = {\url{https://github.com/Vetri-78640/pm2.5-backbone-study-pipeline-over-backbone}}
}
```

## Licence

The code, results and paper in this repository are released under the [MIT licence](LICENSE).

The competition data are not included and are not covered by this licence; they are subject to the challenge's own terms on Kaggle.

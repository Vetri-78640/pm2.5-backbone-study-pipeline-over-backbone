# Live data: does the model work on real 2026 inputs?

The networks were trained on WRF-Chem simulation fields from 2016. This folder feeds them real, recent data instead and measures the 16-hour forecasts. No network is retrained.

## Inputs

| Field | Source | Notes |
|:--|:--|:--|
| q2, t2, u10, v10, pblh, psfc, swdown, rain | NOAA GFS 0.25 deg, hourly, from the public AWS archive (`gfs_fetch.py`) | the 1- to 6-hour forecasts of each 6-hourly cycle give a continuous hourly series; only the 8 records are downloaded; sunlight and rain are turned from averages and totals since the cycle start into hourly values |
| PM2.5 | CAMS global atmospheric composition forecasts (Copernicus), served by Open-Meteo on a 0.5 deg grid (`pm_fetch.py`) | about 0.4 deg native; the free tier allows the whole grid about once a day |

Both are interpolated bilinearly to the model's 140 x 124 grid. The training hours are UTC (shortwave radiation in the training statistics peaks at hour 6, local noon in India), so the true UTC start hour is passed to the model.

## Test: 14 days of November 2026

`evaluate.py` runs the five leak-free networks (Hugging Face `imvetri/resgru-unet-pm25`) every 6 hours from 14 to 27 November 2026 (52 forecasts) and scores each 16-hour forecast against the CAMS PM2.5 that followed. Episodes are defined as in the benchmark (robust STL per cell over the period).

| | Persistence | ResGRU-UNet | ResGRU-UNet + calibration |
|:--|--:|--:|--:|
| Benchmark score | 0.849 | 0.879 | 0.883 |
| MAE (µg/m³) | 7.75 | 5.91 | 6.26 |
| RMSE (µg/m³) | 15.64 | 11.45 | 12.21 |
| R² | 0.731 | 0.856 | 0.836 |
| RMSE lower than persistence | | 26.8% | 21.9% |

- The network beats persistence in 45 of the 52 forecasts and has lower MAE in 81% of cells; at lead hour 16 its RMSE is 13.8 against 18.7.
- On the study's validation data the same model was 31.2% below persistence in RMSE, so most of the skill carries over to real inputs.
- Inputs: every field stays near the training distribution except surface pressure, whose per-cell z-scores spread 3.7 times wider (GFS and WRF-Chem use different terrain). Shifting each cell's pressure to its training mean (`PS_FIX=1`) changed little (score 0.881, RMSE 11.61), so it is optional.

Full numbers: `results/eval_nov2026.json`, `results/eval_nov2026_psfc_shift.json` and `results/eval_nov2026_pm_level_shift.json`.

### Delhi: a local failure

The map-wide numbers hide a local one. At the Delhi cell the network forecasts about twice the CAMS value from lead hour 6 on (CAMS about 108 µg/m³ on average, network 215 to 250), and its MAE there is 2 to 3 times that of persistence. Over the most polluted 2% of cells as a whole it still beats persistence (MAE 30 to 32 against 43 to 51 from hour 6). The likely cause is a level mismatch: in the 2016 WRF-Chem training data Delhi is far more polluted (December mean 466 µg/m³ at that cell) than in CAMS for November 2026, and the network's climatology inputs push it back toward that level.

Shifting each cell's PM2.5 into the training level on the way in and back on the way out (`PM_FIX=1`, in log space by the difference between the training mean and the period mean) halves the Delhi error (MAE 54 to 88 against 105 to 144) and keeps the map-wide skill (RMSE 26.8% below persistence, 83% of cells better), but Delhi stays worse than persistence. CAMS itself is known to underestimate winter PM2.5 over Delhi, so whether the network or CAMS is closer to the real air there can only be settled with station data.

## Live input

`make_live.py` builds the latest input (the last 10 hours of GFS and CAMS on the model grid, in the format of `example_input.npz`) and, with `--upload`, puts `latest.npz` and `latest.json` in the Hugging Face dataset `imvetri/pm25-live`. A run takes about 9 minutes, most of it pacing the Open-Meteo requests.

## Limits

- The truth here is CAMS, a model, not station measurements, and past CAMS hours from Open-Meteo are its forecasts joined in time. The test shows that the network forecasts the CAMS field better than persistence; a check against monitoring stations (OpenAQ or CPCB, which need a free API key) is still to do.
- There is no comparison with the CAMS forecast itself, which is not available here as it was issued.
- One period of 14 days in one season.
- The per-cell shifts (`PS_FIX`, `PM_FIX`) use the mean over the same 14 days; in live use they would come from the previous 14 days.

## Run

```bash
python gfs_fetch.py data/gfs 2026111318 2026112718
python pm_fetch.py data/pm.npz 2026-11-14 2026-11-27
python evaluate.py data <folder of imvetri/resgru-unet-pm25> <that folder>/stats.npz
```

Data attribution: CAMS global forecasts (Copernicus Atmosphere Monitoring Service) via Open-Meteo; GFS from NOAA.

## Live deployment (experimental)

- Model: https://huggingface.co/imvetri/resgru-unet-pm25-live (fine-tuned on real GFS and CAMS data, no calibration). `export/` holds the scripts that built it from the Kaggle training output (`build_repo.py` static channels and weights, `export_onnx.py` and `fp16.py` for ONNX, `parity.py` checks it against `src/study.py`: identical inputs and forecasts).
- `make_live.py OUT --upload` builds the last 10 hours of inputs, runs the model and replaces `latest.npz`, `forecast.npy` and `latest.json` in the dataset `imvetri/pm25-live`.
- `.github/workflows/live.yml` runs it at every 3 hours at minute 17 UTC (a run is skipped when the data is under 5 hours old; GitHub delivers scheduled runs late and drops some, so the extra slots are the backup) and needs the repository secrets `HF_TOKEN` (write access to `imvetri/pm25-live` only) and `OPENAQ_KEY` (for the station correction; without it the job publishes the network forecast only).
- Page: https://huggingface.co/spaces/imvetri/pm25-live-india. It only draws the latest files and is checked against CAMS, not monitoring stations.

## Sharpened view (learned from simulation)

The live forecast is built on CAMS PM2.5, which is coarser (about 40 to 50 km) than the 25 km WRF-Chem fields of the study. `src/downscale.py` trains a small U-Net on those fields to sharpen coarse maps: the coarse input is made from a WRF-Chem frame with the live pipeline's own operator (blur, sample on the 0.5 degree lattice, interpolate back), and the output is rescaled so that it averages back to the input map. `sharpen.py` applies it; `make_live.py` writes `sharp.npy` (10 input hours and 16 forecast hours); the page shows it as a switch, on by default and labelled.

Validation on 2016 simulation hours held out from training (`results/downscale/sharpener_results.json`, coarse blur of 1.2 cells): RMSE 7.95 to 5.74 ug/m3, MAE 2.64 to 2.05, fine-scale detail 60% to 77% of the truth's. This was tested on simulated coarsening, not on real CAMS against observations; the added structure is learned from 2016, not measured.

## Station correction (monitoring stations)

Against 356 OpenAQ stations, the live network forecast of 10 to 17 December 2026 (29 runs rebuilt with this code, identical to the published files for the runs still online) had RMSE 48.2 ug/m3, CAMS at the target hour 47.1 and persistence 50.8; it was too high in the cleanest places and too low in the most polluted.

`station_correction.py` corrects each run with the stations' readings. Station error e = log(1 + observed) - log(1 + CAMS at its cell); readings are labelled by the UTC hour their period starts in (Indian stations report on IST boundaries, 01:30 to 02:30 UTC is labelled 01 UTC). Two fields are spread over the grid with a Gaussian kernel (L = 50 km, kappa = 0.1, so they fade to zero away from stations): N from each station's latest error 3 to 5 hours before the last input hour, or before the clock time when the last input hour is still ahead of the clock (the readings the job has at run time), and H_k from each station's mean error at the hour of day of lead hour k over the last 48 hours. Lead hour k gets `a_k N + b_k H_k` as a log offset (`station_correction.json`; a falls from 0.44 at +1 h to 0.09 at +16 h, b rises from 0.44 to 0.69); without usable history it uses `w_k N` alone. The job writes it as `nudge.npy`; `forecast.npy` stays the network's own output, so the in-browser re-run still checks the published weights, and the page applies the offsets behind a switch, on by default. If OpenAQ fails or fewer than 50 stations report, the run is published without it.

Tests, each station scored without its own reading (`station_tests/`, `results/station_correction/`):

| Test | network | latest error only | latest + daily pattern |
|---|---|---|---|
| fitted on 10 to 13, tested on 14 to 17 December (latest only: L and kappa chosen on the fit half) | 50.2 | 47.6 | |
| fitted on 14 to 17, tested on 10 to 13 December | 47.4 | 43.8 | |
| daily pattern: fitted on 11 to 13, tested on 14 to 17 December | 50.2 | 48.4 | 46.7 |
| daily pattern: fitted on 14 to 17, tested on 11 to 13 December | 44.5 | 38.8 | 37.4 |

At the stations' own cells the latest + daily correction gives 43.8 and 34.1. Only one week of December was tested, and stations are mostly in cities, so away from them the map is the network's forecast.

## Running record

`record.py`: every run keeps its forecast at the station cells (network, corrected, persistence) in `archive/<last input hour>.npz` of the dataset; a later run whose 48 hours of station history cover all 16 target hours scores it against the stations, next to CAMS at the target hour, and appends a line to `scores.csv` (RMSE, MAE, bias and correlation of each). The page shows the last 7 days pooled. Archive files are kept 14 days; `scores.csv` is kept. The scoring was checked against an independent calculation on a rebuilt run (5,376 station-hours, network RMSE 51.13 in both).

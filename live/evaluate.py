"""Feed recent real data (GFS weather + CAMS PM2.5, Nov 2026) to the leak-free ResGRU-UNet and score its
16-hour forecasts against what CAMS later showed, with persistence as the baseline.
usage: python evaluate.py LIVE_DIR MODEL_DIR STATS_NPZ
"""
import os, sys, json, datetime as dt
import numpy as np
from scipy.interpolate import RegularGridInterpolator

L, MD, SP = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, MD)
import model as M

st = np.load(SP)
TLAT, TLON = st['lat'], st['lon']
pts = np.stack([TLAT.ravel(), TLON.ravel()], -1)


def regrid(field, lat, lon):
    """field (..., nlat, nlon) on a regular grid -> (..., 140, 124) by bilinear interpolation."""
    if lat[0] > lat[-1]:
        lat, field = lat[::-1], field[..., ::-1, :]
    lead = field.shape[:-2]
    f2 = field.reshape(-1, len(lat), len(lon))
    out = np.stack([RegularGridInterpolator((lat, lon), f, bounds_error=False, fill_value=None)(pts) for f in f2])
    return out.reshape(*lead, *TLAT.shape).astype(np.float32)


# PM2.5 (CAMS via Open-Meteo), hourly, UTC
P = np.load(os.path.join(L, 'pm.npz'))
times = [dt.datetime.strptime(t, '%Y-%m-%dT%H:%M') for t in P['time']]
pm_src = P['pm']
assert not np.isnan(pm_src).any(), 'missing PM2.5 values'
pm = np.maximum(regrid(pm_src, P['lat'], P['lon']), 0)

# GFS weather, hourly, same times
G = np.load(os.path.join(L, 'gfs', 'grid.npz'))
order = [str(x) for x in G['order']]
wx = np.stack([np.load(os.path.join(L, 'gfs', t.strftime('%Y%m%d%H') + '.npy')) for t in times])  # (T, 8, la, lo)
wx = regrid(wx, G['lat'], G['lon'])  # (T, 8, 140, 124)
wx[:, order.index('rain')] = np.maximum(wx[:, order.index('rain')], 0)
wx[:, order.index('swdown')] = np.maximum(wx[:, order.index('swdown')], 0)
T = len(times)
PS_FIX = os.environ.get('PS_FIX') == '1'
if PS_FIX:
    k = order.index('psfc')
    wx[:, k] = wx[:, k] - wx[:, k].mean(0) + st['mean'][M.FEATS.index('psfc')]
    print('psfc shifted to the training mean of each cell', flush=True)

fc = M.Forecaster(MD)
PM_FIX = os.environ.get('PM_FIX') == '1'
SHIFT = (st['mean'][0] - np.log1p(pm).mean(0)).astype(np.float32) if PM_FIX else np.zeros(TLAT.shape, np.float32)
if PM_FIX:
    print('PM2.5 shifted per cell to the training level (log space), forecasts shifted back', flush=True)
origins = [i for i in range(9, T - 16) if times[i].hour % 6 == 3]
print(f'{T} hours {times[0]} to {times[-1]}; {len(origins)} forecast origins', flush=True)

fcal, fraw, per, tru, hour_est = [], [], [], [], []
for i in origins:
    raw = {'cpm25': np.expm1(np.log1p(pm[i - 9:i + 1]) + SHIFT)}
    for k, n in enumerate(order):
        raw[n] = wx[i - 9:i + 1, k]
    h0 = times[i - 9].hour
    p_raw, _ = fc(raw, calibrate=False, start_hour=h0)
    p_raw = np.maximum(np.expm1(np.log1p(p_raw) - SHIFT), 0)
    fraw.append(p_raw)
    fcal.append(p_raw * fc.scales[:, None, None])
    _, he = fc(raw, calibrate=False)
    hour_est.append(((he - h0 + 12) % 24) - 12)
    per.append(np.repeat(pm[i][None], 16, 0))
    tru.append(pm[i + 1:i + 17])
fcal, fraw, per, tru = (np.stack(a).astype(np.float64) for a in (fcal, fraw, per, tru))

# episodes on the truth, as in the benchmark: robust STL (period 24) per cell over the whole period
from statsmodels.tsa.seasonal import STL
pmc = pm.reshape(T, -1).astype(np.float64)
ep = np.zeros_like(pmc, dtype=bool)
for j in range(pmc.shape[1]):
    r = STL(pmc[:, j], period=24, robust=True).fit().resid
    ep[:, j] = (r > 3 * r.std()) & (pmc[:, j] > 1)
ep = ep.reshape(T, *TLAT.shape)
msk = np.stack([ep[i + 1:i + 17] for i in origins])


def smape(p, y):
    return np.abs(p - y) / (0.5 * (np.abs(p) + np.abs(y)) + 1e-8)


def score(p, y, m):
    """Benchmark score with equal weights: per window and lead hour, then averaged."""
    s = smape(p, y)
    g = s.mean(axis=(2, 3))
    e = np.full(g.shape, np.nan); c = np.full(g.shape, np.nan)
    for w in range(p.shape[0]):
        for h in range(16):
            mm = m[w, h]
            if mm.sum() > 0:
                e[w, h] = s[w, h][mm].mean()
            if mm.sum() >= 3:
                a, b = p[w, h][mm], y[w, h][mm]
                if a.std() > 0 and b.std() > 0:
                    c[w, h] = np.corrcoef(a, b)[0, 1]
    return float((1 - np.nanmean(g) / 2 + (np.nanmean(c) + 1) / 2 + 1 - np.nanmean(e) / 2) / 3), dict(
        gsmape=float(np.nanmean(g)), esmape=float(np.nanmean(e)), ecorr=float(np.nanmean(c)))


def reg(p, y):
    d = p - y
    sst = ((y - y.mean()) ** 2).sum()
    return dict(mae=float(np.abs(d).mean()), rmse=float(np.sqrt((d * d).mean())), r2=float(1 - (d * d).sum() / sst),
                smape=float(smape(p, y).mean()), bias=float(d.mean()))


res = dict(period=[str(times[0]), str(times[-1])], n_windows=len(origins), episode_share=float(msk.mean()),
           hour_estimator_error_hours={str(k): int(v) for k, v in zip(*np.unique(hour_est, return_counts=True))},
           models={}, per_lead={})
for name, p in (('persistence', per), ('resgru_uncal', fraw), ('resgru_cal', fcal)):
    s, terms = score(p, tru, msk)
    res['models'][name] = dict(score=round(s, 5), **{k: round(v, 5) for k, v in terms.items()},
                               **{k: round(v, 4) for k, v in reg(p, tru).items()})
    res['per_lead'][name] = {k: [round(reg(p[:, h], tru[:, h])[k], 4) for h in range(16)] for k in ('mae', 'rmse', 'r2')}
    print(name, res['models'][name], flush=True)
pr = res['models']['persistence']['rmse']
for n in ('resgru_uncal', 'resgru_cal'):
    res['models'][n]['rmse_skill_vs_persistence'] = round(1 - res['models'][n]['rmse'] / pr, 4)

# where it wins and loses: by lead hour and cell, and windows won
w_rmse = lambda p: np.sqrt(((p - tru) ** 2).mean(axis=(1, 2, 3)))
res['windows_resgru_rmse_below_persistence'] = int((w_rmse(fraw) < w_rmse(per)).sum())
cell = lambda p: np.abs(p - tru).mean(axis=(0, 1))
res['cells_resgru_mae_below_persistence'] = round(float((cell(fraw) < cell(per)).mean()), 4)

# input shift: how far the live inputs sit from the training distribution (per-cell z-scores, before clipping)
names = M.FEATS
zs = {}
cube = {'cpm25': pm}
cube.update({n: wx[:, k] for k, n in enumerate(order)})
for i, n in enumerate(names):
    x = cube[n].astype(np.float64)
    if n in M.LOG_FEATS:
        x = np.log1p(np.maximum(x, 0))
    z = (x - st['mean'][i]) / st['std'][i]
    zs[n] = dict(mean=round(float(z.mean()), 3), sd=round(float(z.std()), 3), share_beyond_3=round(float((np.abs(z) > 3).mean()), 4),
                 share_clipped=round(float((np.abs(z) > 10).mean()), 5))
res['input_z_scores'] = zs
res['pm_levels'] = dict(live_cams_mean=round(float(pm.mean()), 2), live_cams_median=round(float(np.median(pm)), 2),
                        training_wrfchem_cell_mean_of_log_clim=round(float(np.expm1(st['mean'][0]).mean()), 2))
json.dump(res, open(os.path.join(L, ('eval_pmfix.json' if PM_FIX else 'eval_psfix.json' if PS_FIX else 'eval.json')), 'w'), indent=1)
np.savez_compressed(os.path.join(L, ('eval_arrays_pmfix.npz' if PM_FIX else 'eval_arrays_psfix.npz' if PS_FIX else 'eval_arrays.npz')), cal=fcal[:, [0, 5, 11, 15]].astype(np.float32),
                    per=per[:, [0, 5, 11, 15]].astype(np.float32), tru=tru[:, [0, 5, 11, 15]].astype(np.float32),
                    origins=np.array([str(times[i]) for i in origins]))
print(json.dumps({k: res[k] for k in ('n_windows', 'episode_share', 'hour_estimator_error_hours', 'windows_resgru_rmse_below_persistence',
                                      'cells_resgru_mae_below_persistence', 'pm_levels')}, indent=1))
print(json.dumps(zs, indent=1))

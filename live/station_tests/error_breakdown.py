"""Where the error against stations comes from. Input: station_errors.npz from the Kaggle kernel
code4cleanair-station-errors (src/stationerrors.py). Output: a JSON with
- floor: the within-cell floor. For grid cells with 2 or more stations reporting in the same hour, the best any single
  value for that cell can do is the stations' mean, so the RMSE of the readings around it is a lower bound for every
  25 km forecast on those station-hours. Shown next to CAMS, the network and the correction on the same station-hours.
- split: MSE of each forecast split into bias^2, station bias, station daily cycle and the rest (hour-to-hour, episodes).
- by level, region, hour of day (IST), lead, boundary-layer height and wind at the target hour.
Usage: python error_breakdown.py station_errors.npz out.json"""
import json, sys
import numpy as np

d = np.load(sys.argv[1])
obs, cams, grp = d['obs'], d['cams'], d['group']
offs = d['offs']
MON = ['DEC_25', 'JAN_26', 'FEB_26', 'MAR_26', 'APR_26', 'MAY_26', 'JUN_26', 'JUL_26', 'AUG_26', 'SEP_26', 'OCT_26', 'NOV_26']
cell = d['ri'] * 1000 + d['ci']


def met(o, p):
    ok = np.isfinite(o) & np.isfinite(p)
    o, p = o[ok].astype(np.float64), p[ok].astype(np.float64)
    if len(o) < 10:
        return dict(n=int(len(o)))
    e = p - o
    return dict(n=int(len(o)), rmse=round(float(np.sqrt((e * e).mean())), 2), mae=round(float(np.abs(e).mean()), 2),
                bias=round(float(e.mean()), 2), r=round(float(np.corrcoef(o, p)[0, 1]), 3), mean_obs=round(float(o.mean()), 1))


def cell_dev(o):
    """(T, S) readings -> deviations from the cell-hour mean where 2 or more stations of the cell report, else NaN."""
    dev = np.full_like(o, np.nan)
    for c in np.unique(cell):
        j = np.flatnonzero(cell == c)
        if len(j) < 2:
            continue
        x = o[:, j]
        n = np.isfinite(x).sum(1)
        mu = np.nanmean(np.where(n[:, None] >= 2, x, np.nan), 1)
        dev[:, j] = np.where(n[:, None] >= 2, x - mu[:, None], np.nan)
    return dev


def pairs(role):
    """Forecast pairs (window, lead, station) for one role: obs, CAMS, persistence, network, corrected, target hour."""
    gs = d[f'{role}_gs']
    t = gs[:, None] + 10 + np.arange(16)[None]
    return dict(t=t, obs=obs[t], cams=cams[t], pers=np.repeat(cams[gs + 9][:, None], 16, 1),
                net=d[f'{role}_net'], corr=d[f'{role}_corr'])


def split(o, p, st_idx, hod):
    """MSE = bias^2 + station-bias variance + station daily-cycle variance + rest, as shares of the MSE."""
    ok = np.isfinite(o) & np.isfinite(p)
    e, s, h = (p - o)[ok].astype(np.float64), st_idx[ok], hod[ok]
    mse = (e * e).mean()
    b = e.mean()
    sm = np.bincount(s, e, s.max() + 1) / np.maximum(np.bincount(s, None, s.max() + 1), 1)
    e1 = e - sm[s]
    k = s * 24 + h
    km = np.bincount(k, e1, k.max() + 1) / np.maximum(np.bincount(k, None, k.max() + 1), 1)
    e2 = e1 - km[k]
    parts = dict(bias2=b * b, station_bias=((sm[s] - b) ** 2).mean(), station_daily_cycle=(km[k] ** 2).mean(), rest=(e2 * e2).mean())
    return dict(mse=round(float(mse), 1), **{k: round(float(v / mse), 3) for k, v in parts.items()})


res = {}
dev = cell_dev(obs)
fl = {}
for i, m in enumerate(MON):
    a, b = offs[i], offs[i + 1] if i + 1 < len(offs) else len(obs)
    x = dev[a:b]
    ok = np.isfinite(x)
    oc = obs[a:b][ok]
    fl[m] = dict(n=int(ok.sum()), cells=int(len({c for c in cell[ok.any(0)]})), floor_rmse=round(float(np.sqrt(np.mean(x[ok] ** 2))), 2),
                 cams_rmse_same=round(float(np.sqrt(np.mean((cams[a:b][ok] - oc) ** 2))), 2), mean_obs=round(float(oc.mean()), 1))
res['floor_by_month'] = fl

out = {}
for role in ('val', 'test'):
    P = pairs(role)
    S = obs.shape[1]
    st = np.broadcast_to(np.arange(S)[None, None], P['obs'].shape)
    hod_ist = (P['t'][:, :, None] + 5) % 24 * np.ones((1, 1, S), int)
    lead = np.broadcast_to(np.arange(1, 17)[None, :, None], P['obs'].shape)
    fc = {k: P[k] for k in ('cams', 'pers', 'net', 'corr')}
    r = {}
    devp = dev[P['t']]
    fm = np.isfinite(devp) & np.isfinite(P['obs'])
    r['floor_same_pairs'] = dict(n=int(fm.sum()), floor=round(float(np.sqrt(np.mean(devp[fm] ** 2))), 2),
                                 **{k: met(P['obs'][fm], v[fm]).get('rmse') for k, v in fc.items()},
                                 corr_T_only=met(P['obs'][fm & (grp == 'T')[None, None]], P['corr'][fm & (grp == 'T')[None, None]]).get('rmse'))
    for g in ('T', 'all'):
        gm = np.ones(S, bool) if g == 'all' else grp == g
        o = P['obs'][:, :, gm]
        sel = lambda a: a[:, :, gm]
        rg = dict(overall={k: met(o, sel(v)) for k, v in fc.items()},
                  split={k: split(o, sel(v), sel(st), sel(hod_ist)) for k, v in fc.items()})
        okk = np.isfinite(o)
        q = np.nanpercentile(o, [50, 90, 99])
        for k in ('net', 'corr'):
            e2 = np.where(okk, (sel(fc[k]) - o) ** 2, 0)
            tot = e2.sum()
            rg.setdefault('share_of_se', {})[k] = {f'obs_top{p}': round(float(e2[o >= np.nanpercentile(o, 100 - p)].sum() / tot), 3) for p in (1, 10)}
        rg['obs_percentiles_50_90_99'] = [round(float(x), 1) for x in q]
        bins = [0, 30, 60, 90, 150, 250, 1000]
        rg['by_obs_level'] = {f'{lo}-{hi}': {k: met(o[(o >= lo) & (o < hi)], sel(v)[(o >= lo) & (o < hi)]) for k, v in fc.items()}
                              for lo, hi in zip(bins[:-1], bins[1:])}
        lat, lon = d['lat'][gm], d['lon'][gm]
        reg = {'Indo-Gangetic Plain': (lat >= 24) & (lat < 32) & (lon >= 73) & (lon < 89),
               'west and central': (lat >= 18) & (lat < 24) | ((lat >= 24) & (lon < 73)),
               'south': lat < 18, 'east and north-east': (lat >= 24) & (lon >= 89)}
        rg['by_region'] = {nm: dict(n_stations=int(m.sum()), **{k: met(o[:, :, m], sel(v)[:, :, m]) for k, v in fc.items()}) for nm, m in reg.items() if m.any()}
        rg['by_hour_ist'] = {str(h): {k: met(o[sel(hod_ist) == h], sel(v)[sel(hod_ist) == h]).get('rmse') for k, v in fc.items()} for h in range(0, 24, 3)}
        rg['by_lead'] = {str(j): {k: met(o[:, j - 1], sel(v)[:, j - 1]).get('rmse') for k, v in fc.items()} for j in (1, 4, 8, 12, 16)}
        for f, edges in (('pblh', [0, 100, 300, 700, 1500, 9e9]), ('ws', [0, 1, 2, 4, 9e9])):
            if f == 'pblh':
                x = d['met_pblh'][P['t']][:, :, gm]
            else:
                x = np.sqrt(d['met_u10'][P['t']] ** 2 + d['met_v10'][P['t']] ** 2)[:, :, gm]
            rg[f'by_{f}'] = {f'{lo:g}-{hi:g}': dict(share=round(float(((x >= lo) & (x < hi) & okk).sum() / okk.sum()), 3),
                                                     **{k: met(o[(x >= lo) & (x < hi)], sel(v)[(x >= lo) & (x < hi)]) for k, v in fc.items()})
                              for lo, hi in zip(edges[:-1], edges[1:])}
        e2 = np.where(okk, (sel(fc['corr']) - o) ** 2, 0).sum((0, 1))
        top = np.argsort(e2)[::-1][:10]
        rg['top10_stations_corr_se_share'] = round(float(e2[top].sum() / e2.sum()), 3)
        rg['top10_stations'] = [dict(location=int(d['locations'][gm][j]), lat=round(float(lat[j]), 3), lon=round(float(lon[j]), 3),
                                     se_share=round(float(e2[j] / e2.sum()), 3), **{k: met(o[:, :, j], sel(v)[:, :, j]).get('rmse') for k, v in fc.items()})
                                for j in top]
        ok2 = okk & np.isfinite(sel(fc['corr']))
        for k in ('cams', 'net', 'corr'):
            p = sel(fc[k])[ok2]
            rg.setdefault('obs_on_forecast_slope', {})[k] = round(float(np.polyfit(p, o[ok2], 1)[0]), 3)
        r[g] = rg
    out[role] = r
res.update(out)
json.dump(res, open(sys.argv[2], 'w'), indent=1)
print(json.dumps(res['floor_by_month'], indent=0))
for role in ('val', 'test'):
    print(role, 'floor same pairs', res[role]['floor_same_pairs'])
    print(role, 'T split', res[role]['T']['split'])

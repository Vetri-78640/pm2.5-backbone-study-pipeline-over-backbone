"""Score the real-data model against monitoring stations (OpenAQ) on the November 2026 test month.

The truth of the real-data retraining was CAMS. Here the same forecasts (every test window, 16 lead hours) are read at the
grid cell of each Indian station and compared with the station's hourly PM2.5, next to two references on the same pairs:
persistence (the last input hour) and CAMS itself at the target hour, which is what a perfect forecast of CAMS would give.
Appended after src/realtrain.py in the Kaggle kernel; uses its helpers and those of src/study.py and src/analysis.py.
"""
import json


def load_stations(path, lat2d, lon2d, T, max_km=30.0, min_cov=0.7):
    rows, out = [json.loads(l) for l in open(path)], []
    for r in rows:
        obs = np.full(T, np.nan, np.float32)
        h, v = np.array(r['hours'], int), np.array(r['values'], np.float32)
        ok = (h >= 0) & (h < T) & (v >= 0) & (v < 1000)
        obs[h[ok]] = v[ok]
        if np.isfinite(obs).mean() < min_cov:
            continue
        d2 = (lat2d - r['lat']) ** 2 + ((lon2d - r['lon']) * np.cos(np.radians(r['lat']))) ** 2
        i = np.unravel_index(np.argmin(d2), d2.shape)
        if np.sqrt(d2[i]) * 111.0 > max_km:
            continue
        out.append(dict(name=r['name'], lat=r['lat'], lon=r['lon'], provider=r['provider'], ri=int(i[0]), ci=int(i[1]), obs=obs))
    return out


def pair_metrics(obs, x):
    ok = np.isfinite(obs) & np.isfinite(x)
    o, p = obs[ok], x[ok]
    if len(o) < 10:
        return dict(n=int(len(o)))
    return dict(n=int(len(o)), mae=float(np.abs(p - o).mean()), rmse=float(np.sqrt(((p - o) ** 2).mean())), bias=float((p - o).mean()),
                r=float(np.corrcoef(p, o)[0, 1]), mean_obs=float(o.mean()), mean_pred=float(p.mean()))


def station_eval(stations_path, ckpt, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    stats = rt_stats()
    sig = [np.load(art(f'ep_mask_{m}.npz'))['sigma'] for m in RT if role_of(m) == 'train']
    static = build_static(stats, np.mean(sig, axis=0))
    months, _ = rt_load(stats, only=['NOV_26'])
    ds = RealWindows(months, static, stats, 'test')
    model = BACKBONES['resgru']().to(DEVICE)
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=False)['model'])
    pred, tgt, _ = val_arrays(model, ds)                       # raw ug/m3: model and CAMS at the target hours
    T = months['NOV_26']['T']
    st = load_stations(stations_path, stats['lat'], stats['lon'], T)
    print(f'{len(st)} stations kept; {len(ds)} windows', flush=True)
    ri, ci = np.array([s['ri'] for s in st]), np.array([s['ci'] for s in st])
    P, Cm = pred[:, :, ri, ci], tgt[:, :, ri, ci]                # (N, 16, S)
    starts = np.array([s for _, s in ds.samples])
    raw = months['NOV_26']['raw']
    Pers = np.repeat(raw[starts + C.T_IN - 1][:, ri, ci][:, None, :], C.T_OUT, 1)
    OBS = np.stack([s['obs'] for s in st], 1)                    # (T, S)
    tidx = starts[:, None] + C.T_IN + np.arange(C.T_OUT)[None]   # (N, 16) target hour index

    def obs_at(shift):
        idx = tidx + shift
        o = np.full(P.shape, np.nan, np.float32)
        ok = (idx >= 0) & (idx < T)
        o[ok] = OBS[idx[ok]]
        return o
    # alignment convention: hourly station averages are stamped by the start of the hour; choose the shift by CAMS alone
    best_shift, best_r = 0, -1
    for shift in (-1, 0, 1):
        r = pair_metrics(obs_at(shift), Cm).get('r', -1)
        print('shift', shift, 'CAMS vs stations r', round(r, 4), flush=True)
        if r > best_r:
            best_shift, best_r = shift, r
    O = obs_at(best_shift)
    names = {'model': P, 'cams_at_target': Cm, 'persistence': Pers}
    lat_s, lon_s = np.array([s['lat'] for s in st]), np.array([s['lon'] for s in st])
    mean_obs = np.nanmean(OBS, 0)
    groups = {'all': np.ones(len(st), bool),
              'delhi_area_0.6deg': (np.abs(lat_s - 28.61) < 0.6) & (np.abs(lon_s - 77.21) < 0.6),
              'most_polluted_quarter': mean_obs >= np.nanpercentile(mean_obs, 75),
              'least_polluted_quarter': mean_obs <= np.nanpercentile(mean_obs, 25)}
    res = dict(n_stations=len(st), n_windows=len(ds), shift_hours=best_shift, groups={})
    for g, m in groups.items():
        if m.sum() == 0:
            continue
        res['groups'][g] = dict(n_stations=int(m.sum()),
                                pooled={k: pair_metrics(O[:, :, m], v[:, :, m]) for k, v in names.items()},
                                by_lead={str(j + 1): {k: pair_metrics(O[:, j, m], v[:, j, m]) for k, v in names.items()} for j in (0, 5, 11, 15)})
    for g in res['groups']:
        p = res['groups'][g]['pooled']
        print(g, {k: {a: round(b, 2) for a, b in v.items() if a in ('mae', 'rmse', 'bias', 'r')} for k, v in p.items()}, flush=True)
    table = []
    for j, s in enumerate(st):
        row = dict(name=s['name'], provider=s['provider'], lat=round(s['lat'], 3), lon=round(s['lon'], 3), n_hours=int(np.isfinite(s['obs']).sum()),
                   mean_obs=float(np.nanmean(s['obs'])), mean_cams=float(raw[:, s['ri'], s['ci']].mean()), mean_model_lead6=float(P[:, 5, j].mean()))
        table.append(row)
    import csv
    with open(os.path.join(out_dir, 'station_table.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
    rng = np.random.default_rng(0)
    ok = np.isfinite(O)
    sel = np.flatnonzero(ok.ravel())
    sel = rng.choice(sel, min(len(sel), 150000), replace=False)
    lead = np.broadcast_to(np.arange(1, C.T_OUT + 1)[None, :, None], O.shape).ravel()[sel]
    np.savez_compressed(os.path.join(out_dir, 'station_pairs.npz'), obs=O.ravel()[sel], model=P.ravel()[sel], cams=Cm.ravel()[sel],
                        persistence=Pers.ravel()[sel], lead=lead.astype(np.int8))
    json.dump(res, open(os.path.join(out_dir, 'station_eval.json'), 'w'), indent=1)
    return res

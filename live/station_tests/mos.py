"""Learned station correction (MOS, model output statistics) for the live network, tested on held-out stations.

Target: y = log1p(obs) - log1p(network forecast) at a station, lead 1 to 16. Model: LightGBM on
- the forecast: log1p(network), log1p(CAMS) at the target hour, log1p(CAMS) at the last input hour, lead
- the weather at the target hour at the station cell (GFS): boundary layer, wind, temperature, humidity, rain, sun;
  hour of day (IST)
- nearby stations, from the A stations only, readings up to the cut-off (last input hour - lag): kernel-spread latest
  error (N), 48 h hour-of-day mean error at the target hour (H), 7-day mean error (E7), the nearby pollution level,
  closeness W and the distance to the nearest station used
- optionally latitude and longitude.
Training targets are A stations with every station of their own grid cell left out of the station features, so the
model learns places without a station (the test stations' cells have no A station by construction).
Months: Dec to Aug fit, Sep-Oct selection at the V stations (loss, lat/lon on or off, number of trees), then one refit
on Dec to Oct. November is a screening check only: it was used before (experiment 14 and the error breakdown) and
informed the features. The decision test is December 2026 in shadow.
Rule fixed before the November check: MOS RMSE and MAE at the T stations below the deployed correction's, and RMSE at
the A stations (all A stations as input, as live) not above the deployed correction's.
Usage: python mos.py station_errors.npz station_net_train.npz out_dir"""
import json, os, sys, time
import numpy as np
import lightgbm as lgb

L_KM, KAPPA, LAG = 50.0, 0.1, 3
E, NT, OUT = np.load(sys.argv[1]), np.load(sys.argv[2]), sys.argv[3]
os.makedirs(OUT, exist_ok=True)
assert (E['locations'] == NT['locations']).all()
obs, cams, grp = E['obs'], E['cams'], E['group']
S = obs.shape[1]
A, V, T = grp == 'A', grp == 'V', grp == 'T'
lat, lon, cell = E['lat'], E['lon'], E['ri'] * 1000 + E['ci']
err = np.log1p(obs) - np.log1p(cams)
lnobs = np.log1p(obs)
km = 111.0 * np.sqrt((lat[:, None] - lat[None]) ** 2 + ((lon[:, None] - lon[None]) * np.cos(np.radians(lat[:, None]))) ** 2)
G = np.exp(-(km / L_KM) ** 2)
ws = np.sqrt(E['met_u10'] ** 2 + E['met_v10'] ** 2)
MET = dict(pblh=E['met_pblh'], ws=ws, t2=E['met_t2'], q2=E['met_q2'], rain=E['met_rain'], sw=E['met_swdown'])
FEATS = ['ln_net', 'ln_cams_t', 'ln_cams_last', 'lead', 'hod', *MET, 'N', 'H', 'E7', 'lvl', 'W', 'dnear', 'lat', 'lon']


def latest(x, cut):
    v = np.full(S, np.nan, np.float32)
    for b in (0, 1, 2):
        m = np.isnan(v) & np.isfinite(x[cut - b])
        v[m] = x[cut - b][m]
    return v


def spread(K, x, kappa=KAPPA):
    m = np.isfinite(x)
    num = K @ np.where(m, x, 0)
    den = K @ m.astype(np.float64)
    return num / (den + kappa), den


def window(gs, net, targets, loo):
    """Features (16, n_targets, F) and targets y (16, n_targets) for one window starting at gs."""
    cut = gs + 9 - LAG
    K = G[targets] * A[None]
    if loo:
        K = K * (cell[targets][:, None] != cell[None])
    eN, lv = latest(err, cut), latest(lnobs, cut)
    N, den = spread(K, eN)
    W = den / (den + KAPPA)
    lvl = np.where(den > 1e-3, (K @ np.nan_to_num(lv)) / np.maximum(K @ np.isfinite(lv), 1e-9), np.nan)
    d = np.where((K > 0) & np.isfinite(eN)[None], km[targets], np.inf).min(1)
    h7 = err[max(0, cut - 167):cut + 1]
    n7 = np.isfinite(h7).sum(0)
    e7 = np.where(n7 >= 24, np.nansum(h7, 0) / np.maximum(n7, 1), np.nan)
    E7, _ = spread(K, e7)
    hh = np.arange(cut - 47, cut + 1)
    Eh = err[np.clip(hh, 0, None)].copy()
    Eh[hh < 0] = np.nan
    B = np.full((24, S), np.nan)
    for h in range(24):
        x = Eh[hh % 24 == h]
        ok = np.isfinite(x).any(0)
        B[h, ok] = np.nanmean(x[:, ok], 0)
    n = len(targets)
    X = np.empty((16, n, len(FEATS)), np.float32)
    y = np.empty((16, n), np.float32)
    lc = np.log1p(cams[gs + 9, targets])
    for k in range(16):
        t = gs + 10 + k
        Hk, _ = spread(K, B[t % 24])
        cols = [np.log1p(net[k]), np.log1p(cams[t, targets]), lc, np.full(n, k + 1), np.full(n, (t + 5) % 24),
                *[MET[f][t, targets] for f in MET], N, Hk, E7, lvl, W, np.minimum(d, 2000), lat[targets], lon[targets]]
        X[k] = np.stack(cols, 1)
        y[k] = lnobs[t, targets] - np.log1p(net[k])
    return X, y


def build(gs_all, net_all, targets, loo, frac=1.0, seed=0):
    rng = np.random.default_rng(seed)
    Xs, ys, ix = [], [], []
    for w, gs in enumerate(gs_all):
        X, y = window(int(gs), net_all[w][:, targets], targets, loo)
        X, y = X.reshape(-1, X.shape[-1]), y.ravel()
        keep = np.isfinite(y) & (rng.random(len(y)) < frac)
        Xs.append(X[keep]); ys.append(y[keep])
        ix.append(np.flatnonzero(keep) + w * len(y))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ix)


def met(o, p):
    e = p - o
    return dict(n=int(len(o)), rmse=round(float(np.sqrt(np.mean(e * e))), 3), mae=round(float(np.mean(np.abs(e))), 3),
                bias=round(float(np.mean(e)), 3), r=round(float(np.corrcoef(o, p)[0, 1]), 4))


def to_ug(net_flat, yhat):
    return np.maximum((1 + net_flat) * np.exp(yhat) - 1, 0)


def pairs(role, targets, loo):
    """Rows for scoring: features, obs, network and deployed correction (flattened in window, lead, station order)."""
    gs, net, corr = E[f'{role}_gs'], E[f'{role}_net'], E[f'{role}_corr']
    X, y, ix = build(gs, net, targets, loo)
    nf = net[:, :, targets].reshape(-1)[ix]
    cf = corr[:, :, targets].reshape(-1)[ix]
    o = (np.expm1(y + np.log1p(nf))).astype(np.float64)
    return X, o, nf, cf, ix


t0 = time.time()
tA = np.flatnonzero(A)
Xtr, ytr, _ = build(NT['train_gs'], NT['train_net'], tA, loo=True, frac=0.35)
print('train rows', Xtr.shape, round(time.time() - t0), 's', flush=True)
Xv, ov, nv, cv, _ = pairs('val', np.flatnonzero(V), loo=False)
print('val rows', Xv.shape, flush=True)
res = dict(features=FEATS, rows=dict(train=int(len(ytr)), val=int(len(ov))), val_reference=dict(network=met(ov, nv), deployed_correction=met(ov, cv)), candidates={})
ROUNDS = list(range(100, 2001, 100))
best = None
for weighted in (False, True):
    for use_ll in (False, True):
        cols = [i for i, f in enumerate(FEATS) if use_ll or f not in ('lat', 'lon')]
        prm = dict(objective='l2', learning_rate=0.03, num_leaves=63, min_data_in_leaf=500, feature_fraction=0.8,
                   bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=8, seed=0)
        wt = np.expm1(ytr + Xtr[:, 0]).clip(0) + 1 if weighted else None
        wt = None if wt is None else wt / wt.mean()
        bst = lgb.train(prm, lgb.Dataset(Xtr[:, cols], ytr, weight=wt), num_boost_round=ROUNDS[-1])
        curve = {r: met(ov, to_ug(nv, bst.predict(Xv[:, cols], num_iteration=r)))['rmse'] for r in ROUNDS}
        r_best = min(curve, key=curve.get)
        name = f"{'weighted' if weighted else 'plain'}_{'latlon' if use_ll else 'nolatlon'}"
        res['candidates'][name] = dict(best_rounds=r_best, val_V=met(ov, to_ug(nv, bst.predict(Xv[:, cols], num_iteration=r_best))), curve=curve)
        print(name, res['candidates'][name]['val_V'], 'rounds', r_best, round(time.time() - t0), 's', flush=True)
        if best is None or curve[r_best] < best[0]:
            best = (curve[r_best], name, weighted, cols, r_best)
res['chosen'] = best[1]
print('chosen', best[:2], 'deployed correction at V:', res['val_reference']['deployed_correction'], flush=True)

_, name, weighted, cols, r_best = best
Xva, yva, _ = build(E['val_gs'], E['val_net'], tA, loo=True, frac=0.35, seed=1)
Xall, yall = np.concatenate([Xtr, Xva]), np.concatenate([ytr, yva])
wt = None
if weighted:
    wt = np.expm1(yall + Xall[:, 0]).clip(0) + 1
    wt = wt / wt.mean()
prm = dict(objective='l2', learning_rate=0.03, num_leaves=63, min_data_in_leaf=500, feature_fraction=0.8,
           bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=8, seed=0)
final = lgb.train(prm, lgb.Dataset(Xall[:, cols], yall, weight=wt), num_boost_round=int(round(r_best * 1.1)))
final.save_model(os.path.join(OUT, 'mos.txt'))
json.dump(dict(features=[FEATS[i] for i in cols], L_KM=L_KM, KAPPA=KAPPA, lag=LAG, rounds=final.current_iteration()),
          open(os.path.join(OUT, 'mos_meta.json'), 'w'), indent=1)

test = {}
for g, tg in (('T', np.flatnonzero(T)), ('V', np.flatnonzero(V)), ('A', tA)):
    X, o, nf, cf, ix = pairs('test', tg, loo=False)
    p = to_ug(nf, final.predict(X[:, cols]))
    r = dict(network=met(o, nf), deployed_correction=met(o, cf), mos=met(o, p))
    lv = {}
    for lo, hi in ((0, 30), (30, 60), (60, 90), (90, 150), (150, 250), (250, 1000)):
        m = (o >= lo) & (o < hi)
        lv[f'{lo}-{hi}'] = dict(deployed_correction=met(o[m], cf[m]), mos=met(o[m], p[m]))
    r['by_obs_level'] = lv
    if g == 'T':
        d = np.repeat(E['dist_A'][tg][None], 16 * len(E['test_gs']), 0).ravel()
        d = d[ix]
        r['by_dist_A'] = {f'{lo}-{hi}': dict(n_stations=int(((E['dist_A'][tg] >= lo) & (E['dist_A'][tg] < hi)).sum()),
                                             deployed_correction=met(o[(d >= lo) & (d < hi)], cf[(d >= lo) & (d < hi)]),
                                             mos=met(o[(d >= lo) & (d < hi)], p[(d >= lo) & (d < hi)]))
                          for lo, hi in ((0, 10), (10, 30), (30, 100), (100, 1e9))}
    test[g] = r
    print('Nov', g, {k: (v['rmse'], v['mae'], v['bias']) for k, v in r.items() if k in ('network', 'deployed_correction', 'mos')}, flush=True)
res['test_november_screen'] = test
t_, a_ = test['T'], test['A']
res['rule_passed'] = bool(t_['mos']['rmse'] < t_['deployed_correction']['rmse'] and t_['mos']['mae'] < t_['deployed_correction']['mae']
                          and a_['mos']['rmse'] <= a_['deployed_correction']['rmse'])
imp = final.feature_importance('gain')
res['importance_gain_share'] = {FEATS[c]: round(float(v / imp.sum()), 3) for c, v in sorted(zip(cols, imp), key=lambda z: -z[1])}
res['minutes'] = round((time.time() - t0) / 60, 1)
json.dump(res, open(os.path.join(OUT, 'mos_results.json'), 'w'), indent=1)
print('rule passed:', res['rule_passed'])
print('importance', res['importance_gain_share'])

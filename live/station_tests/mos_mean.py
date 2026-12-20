"""Learned station correction (MOS), second attempt: predicts the mean reading (Tweedie or gamma objective, log link) instead
of the median of the log error, no latitude or longitude, and a blend with the deployed correction chosen on Sep-Oct.
Everything below is shared with the first attempt (mos.py), only the objective, the features and the blend differ.

First attempt description:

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
otr = np.expm1(ytr + Xtr[:, 0])
Xv, ov, nv, cv, _ = pairs('val', np.flatnonzero(V), loo=False)
cols = [i for i, f in enumerate(FEATS) if f not in ('lat', 'lon')]
print('train rows', Xtr.shape, 'val rows', Xv.shape, flush=True)
res = dict(features=[FEATS[i] for i in cols], rows=dict(train=int(len(ytr)), val=int(len(ov))),
           val_reference=dict(network=met(ov, nv), deployed_correction=met(ov, cv)), candidates={})
ROUNDS = list(range(100, 2001, 100))
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
base = dict(learning_rate=0.03, num_leaves=63, min_data_in_leaf=500, feature_fraction=0.8, bagging_fraction=0.8,
            bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=8, seed=0)
OBJ = {'tweedie': dict(objective='tweedie', tweedie_variance_power=1.5), 'gamma': dict(objective='gamma')}
best = None
for name, o in OBJ.items():
    bst = lgb.train({**base, **o}, lgb.Dataset(Xtr[:, cols], otr), num_boost_round=ROUNDS[-1])
    curve = {r: met(ov, bst.predict(Xv[:, cols], num_iteration=r))['rmse'] for r in ROUNDS}
    r_best = min(curve, key=curve.get)
    pv = bst.predict(Xv[:, cols], num_iteration=r_best)
    blend = {a: met(ov, a * pv + (1 - a) * cv) for a in ALPHAS}
    a_best = min(blend, key=lambda a: blend[a]['rmse'])
    res['candidates'][name] = dict(best_rounds=r_best, curve=curve, blend_val_V={str(a): v for a, v in blend.items()}, alpha=a_best)
    print(name, 'rounds', r_best, {a: (v['rmse'], v['mae'], v['bias']) for a, v in blend.items()}, round(time.time() - t0), 's', flush=True)
    if best is None or blend[a_best]['rmse'] < best[0]:
        best = (blend[a_best]['rmse'], name, r_best, a_best)
_, name, r_best, alpha = best
res['chosen'] = dict(objective=name, rounds=r_best, alpha=alpha)
print('chosen', res['chosen'], flush=True)
Xva, yva, _ = build(E['val_gs'], E['val_net'], tA, loo=True, frac=0.35, seed=1)
Xall = np.concatenate([Xtr, Xva])
oall = np.concatenate([otr, np.expm1(yva + Xva[:, 0])])
final = lgb.train({**base, **OBJ[name]}, lgb.Dataset(Xall[:, cols], oall), num_boost_round=int(round(r_best * 1.1)))
final.save_model(os.path.join(OUT, 'mos_mean.txt'))
json.dump(dict(features=[FEATS[i] for i in cols], objective=name, alpha=alpha, L_KM=L_KM, KAPPA=KAPPA, lag=LAG,
               rounds=final.current_iteration()), open(os.path.join(OUT, 'mos_mean_meta.json'), 'w'), indent=1)
test = {}
for g, tg in (('T', np.flatnonzero(T)), ('V', np.flatnonzero(V)), ('A', tA)):
    X, o, nf, cf, ix = pairs('test', tg, loo=False)
    p = alpha * final.predict(X[:, cols]) + (1 - alpha) * cf
    r = dict(network=met(o, nf), deployed_correction=met(o, cf), mos=met(o, p))
    r['by_obs_level'] = {f'{lo}-{hi}': dict(deployed_correction=met(o[(o >= lo) & (o < hi)], cf[(o >= lo) & (o < hi)]),
                                            mos=met(o[(o >= lo) & (o < hi)], p[(o >= lo) & (o < hi)]))
                         for lo, hi in ((0, 30), (30, 60), (60, 90), (90, 150), (150, 250), (250, 1000))}
    if g == 'T':
        d = np.repeat(E['dist_A'][tg][None], 16 * len(E['test_gs']), 0).ravel()[ix]
        r['by_dist_A'] = {f'{lo}-{hi}': dict(deployed_correction=met(o[(d >= lo) & (d < hi)], cf[(d >= lo) & (d < hi)]),
                                             mos=met(o[(d >= lo) & (d < hi)], p[(d >= lo) & (d < hi)]))
                          for lo, hi in ((0, 10), (10, 30), (30, 100), (100, 1e9))}
    test[g] = r
    print('Nov (used before, screen only)', g, {k: (v['rmse'], v['mae'], v['bias']) for k, v in r.items() if k in ('network', 'deployed_correction', 'mos')}, flush=True)
res['test_november_screen_used_before'] = test
imp = final.feature_importance('gain')
res['importance_gain_share'] = {FEATS[c]: round(float(v / imp.sum()), 3) for c, v in sorted(zip(cols, imp), key=lambda z: -z[1])}
res['minutes'] = round((time.time() - t0) / 60, 1)
json.dump(res, open(os.path.join(OUT, 'mos_mean_results.json'), 'w'), indent=1)
print('importance', res['importance_gain_share'])

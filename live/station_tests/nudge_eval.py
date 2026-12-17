"""Tune and test the station correction on rebuilt live runs. Fit on early runs, test on late runs.
Correction: log1p(fc_k) + w_k * N(x), N = sum_i g_i e_i / (sum_i g_i + kappa), g_i = exp(-(d_i / L)^2),
e_i = log1p(obs_i) - log1p(CAMS_i) at the station's latest hour among now-3, now-4, now-5 (now = last input hour).
Scored leave-one-station-out (the station's own error is left out of N at its cell).
usage: python nudge_eval.py WORK OBS_JSONL FIRST_DAY(YYYYMMDD) SPLIT(YYYYMMDDHH) [rev]"""
import json, glob, os, sys, datetime as dt, numpy as np

W, OBSF, T0 = sys.argv[1], sys.argv[2], dt.datetime.strptime(sys.argv[3], '%Y%m%d')
split = dt.datetime.strptime(sys.argv[4], '%Y%m%d%H')
g = np.load(f'{W}/grid.npz'); lat2d, lon2d = g['lat'], g['lon']
cz = np.load(f'{W}/cams.npz'); cams, c0 = cz['pm'], dt.datetime.strptime(str(cz['t0']), '%Y%m%d%H')
NT = 24 * 18
st = []
for l in open(OBSF):
    r = json.loads(l)
    obs = np.full(NT, np.nan, np.float32)
    h, v = np.array(r['hours'], int), np.array(r['values'], np.float32)
    ok = (h >= 0) & (h < NT) & (v >= 0) & (v < 1000)
    obs[h[ok]] = v[ok]
    if np.isfinite(obs).sum() < 48: continue
    d2 = (lat2d - r['lat']) ** 2 + ((lon2d - r['lon']) * np.cos(np.radians(r['lat']))) ** 2
    i = np.unravel_index(np.argmin(d2), d2.shape)
    if np.sqrt(d2[i]) * 111 > 30: continue
    st.append(dict(lat=r['lat'], lon=r['lon'], ri=i[0], ci=i[1], obs=obs))
S = len(st)
slat, slon = np.array([s['lat'] for s in st]), np.array([s['lon'] for s in st])
OBS = np.stack([s['obs'] for s in st]); RI = np.array([s['ri'] for s in st]); CI = np.array([s['ci'] for s in st])
KM = 111 * np.sqrt((slat[:, None] - slat[None]) ** 2 + ((slon[:, None] - slon[None]) * np.cos(np.radians(slat[:, None]))) ** 2)
ci = lambda t: int((t - c0).total_seconds() // 3600)
ti = lambda t: int((t - T0).total_seconds() // 3600)

runs = []
for f in sorted(glob.glob(f'{W}/fc_*.npy')):
    c = dt.datetime.strptime(os.path.basename(f)[3:13], '%Y%m%d%H')
    now = c + dt.timedelta(hours=6)
    e = np.full(S, np.nan)
    for back in (3, 4, 5):
        t = now - dt.timedelta(hours=back)
        if not 0 <= ti(t) < NT: continue
        o = OBS[:, ti(t)]
        m = cams[ci(t)][RI, CI]
        new = np.isnan(e) & np.isfinite(o)
        e[new] = np.log1p(o[new]) - np.log1p(m[new])
    fc = np.load(f)[:, RI, CI]
    tgt = np.full((16, S), np.nan)
    for k in range(16):
        t = now + dt.timedelta(hours=k + 1)
        if ti(t) < NT: tgt[k] = OBS[:, ti(t)]
    runs.append(dict(c=c, e=e, fc=fc, tgt=tgt))
print('stations', S, 'runs', len(runs), 'with station errors', sum(np.isfinite(r['e']).sum() > 50 for r in runs))


def field(e, L, kap, loo):
    ok = np.isfinite(e)
    gk = np.exp(-(KM[:, ok] / L) ** 2)
    if loo: gk = np.where(KM[:, ok] < 1e-6, 0, gk)
    return (gk * e[ok]).sum(1) / (gk.sum(1) + kap)


def stack(rs, L, kap, loo):
    X, Y, P, K = [], [], [], []
    for r in rs:
        n = field(r['e'], L, kap, loo)
        for k in range(16):
            ok = np.isfinite(r['tgt'][k])
            X.append(n[ok]); Y.append(np.log1p(r['tgt'][k][ok]) - np.log1p(r['fc'][k][ok])); P.append(r['fc'][k][ok]); K.append(np.full(ok.sum(), k))
    return [np.concatenate(a) for a in (X, Y, P, K)]


def met(p, o):
    return dict(mae=round(float(np.abs(p - o).mean()), 2), rmse=round(float(np.sqrt(((p - o) ** 2).mean())), 2), bias=round(float((p - o).mean()), 2),
                r=round(float(np.corrcoef(p, o)[0, 1]), 3))


rev = len(sys.argv) > 5
tr = [r for r in runs if r['c'] + dt.timedelta(hours=22) < split]
te = [r for r in runs if r['c'] >= split]
if rev:
    tr, te = te, [r for r in runs if r['c'] + dt.timedelta(hours=22) < split]
best = None
for L in (25, 50, 75, 100, 150):
    for kap in (0.1, 0.3, 1.0):
        X, Y, P, K = stack(tr, L, kap, True)
        w = np.array([(X[K == k] * Y[K == k]).sum() / (X[K == k] ** 2).sum() for k in range(16)])
        corr = np.clip(w[K] * X, -1.2, 1.2)
        o = np.expm1(Y + np.log1p(P))
        sc = met(np.expm1(np.log1p(P) + corr), o)['rmse']
        if best is None or sc < best[0]: best = (sc, L, kap, w)
        print('L', L, 'kappa', kap, 'train rmse', sc, 'w(+1h,+8h,+16h)', w[[0, 7, 15]].round(2), flush=True)
_, L, kap, w = best
res = dict(L_km=L, kappa=kap, w=[round(float(x), 3) for x in w], n_train_runs=len(tr), n_test_runs=len(te), split=str(split))
for loo in (True, False):
    X, Y, P, K = stack(te, L, kap, loo)
    o = np.expm1(Y + np.log1p(P))
    pc = np.expm1(np.log1p(P) + np.clip(w[K] * X, -1.2, 1.2))
    q = o >= np.quantile(o, .75)
    tag = 'test_leave_one_out' if loo else 'test_station_included'
    res[tag] = dict(n=int(len(o)), model=met(P, o), corrected=met(pc, o), high_quarter_model=met(P[q], o[q]), high_quarter_corrected=met(pc[q], o[q]),
                    by_lead_rmse={int(k): [met(P[K == k], o[K == k])['rmse'], met(pc[K == k], o[K == k])['rmse']] for k in (0, 3, 7, 11, 15)})
json.dump(res, open(f'{W}/nudge_eval' + ('_rev' if rev else '') + '.json', 'w'), indent=1)
print(json.dumps(res, indent=1))

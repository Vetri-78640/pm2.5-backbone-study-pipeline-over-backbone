"""Test the daily-pattern term of the station correction (history of HDAYS days, environment variable, default 3; 2 is deployed)
against the latest-error correction alone, fitted on one part of the week and tested on the other.
Original header of nudge_eval.py follows. Tune and test the station correction on rebuilt live runs. Fit on early runs, test on late runs.
Correction: log1p(fc_k) + w_k * N(x), N = sum_i g_i e_i / (sum_i g_i + kappa), g_i = exp(-(d_i / L)^2),
e_i = log1p(obs_i) - log1p(CAMS_i) at the station's latest hour among now-2, now-3, now-4 (now = last input hour).
Scored leave-one-station-out (the station's own error is left out of N at its cell)."""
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


DAYS = int(os.environ.get('HDAYS', 3))
runs = []
for f in sorted(glob.glob(f'{W}/fc_*.npy')):
    c = dt.datetime.strptime(os.path.basename(f)[3:13], '%Y%m%d%H')
    now = c + dt.timedelta(hours=6)
    e = np.full(S, np.nan)
    for back in (3, 4, 5):
        t = now - dt.timedelta(hours=back)
        if not 0 <= ti(t) < NT: continue
        o = OBS[:, ti(t)]; m = cams[ci(t)][RI, CI]
        new = np.isnan(e) & np.isfinite(o)
        e[new] = np.log1p(o[new]) - np.log1p(m[new])
    # history: label hours from now-3-24*DAYS to now-3
    t1 = now - dt.timedelta(hours=3); t0 = t1 - dt.timedelta(hours=24 * DAYS - 1)
    if t0 < T0 or ci(t0) < 0: continue
    hs = [t0 + dt.timedelta(hours=j) for j in range(24 * DAYS)]
    E = np.stack([np.log1p(OBS[:, ti(t)]) - np.log1p(cams[ci(t)][RI, CI]) for t in hs], 1)   # (S, 24*DAYS)
    hod = np.array([t.hour for t in hs])
    B = np.full((S, 24), np.nan)
    for h in range(24):
        x = E[:, hod == h]; n = np.isfinite(x).sum(1)
        B[:, h] = np.where(n >= max(1, DAYS - 1), np.nanmean(np.where(np.isfinite(x), x, np.nan), 1) if n.any() else np.nan, np.nan)
    fc = np.load(f)[:, RI, CI]
    tgt = np.full((16, S), np.nan); hk = []
    for k in range(16):
        t = now + dt.timedelta(hours=k + 1)
        if ti(t) < NT: tgt[k] = OBS[:, ti(t)]
        hk.append(t.hour)
    runs.append(dict(c=c, e=e, B=B, hk=hk, fc=fc, tgt=tgt))
print('runs with history', len(runs))


def field(e, L, kap, loo):
    ok = np.isfinite(e)
    gk = np.exp(-(KM[:, ok] / L) ** 2)
    if loo: gk = np.where(KM[:, ok] < 1e-6, 0, gk)
    return (gk * e[ok]).sum(1) / (gk.sum(1) + kap)


def stack(rs, loo):
    X1, X2, Y, P, K = [], [], [], [], []
    for r in rs:
        n = field(r['e'], 50, 0.1, loo)
        for k in range(16):
            h = field(r['B'][:, r['hk'][k]], 50, 0.1, loo)
            ok = np.isfinite(r['tgt'][k])
            X1.append(n[ok]); X2.append(h[ok]); Y.append(np.log1p(r['tgt'][k][ok]) - np.log1p(r['fc'][k][ok])); P.append(r['fc'][k][ok]); K.append(np.full(ok.sum(), k))
    return [np.concatenate(a) for a in (X1, X2, Y, P, K)]


def met(p, o):
    return dict(mae=round(float(np.abs(p - o).mean()), 2), rmse=round(float(np.sqrt(((p - o) ** 2).mean())), 2), bias=round(float((p - o).mean()), 2), r=round(float(np.corrcoef(p, o)[0, 1]), 3))


def fitpred(tr, te):
    X1, X2, Y, P, K = stack(tr, True)
    w1 = np.zeros(16); W = np.zeros((16, 2))
    for k in range(16):
        a = K == k
        w1[k] = (X1[a] * Y[a]).sum() / (X1[a] ** 2).sum()
        W[k] = np.linalg.lstsq(np.stack([X1[a], X2[a]], 1), Y[a], rcond=None)[0]
    out = {}
    for loo in (True, False):
        X1, X2, Y, P, K = stack(te, loo)
        o = np.expm1(Y + np.log1p(P))
        p1 = np.expm1(np.log1p(P) + np.clip(w1[K] * X1, -1.2, 1.2))
        p2 = np.expm1(np.log1p(P) + np.clip(W[K, 0] * X1 + W[K, 1] * X2, -1.2, 1.2))
        q = o >= np.quantile(o, .75)
        out['loo' if loo else 'incl'] = dict(n=len(o), network=met(P, o), latest_only=met(p1, o), latest_plus_daily=met(p2, o),
            high_q=[met(P[q], o[q])['bias'], met(p1[q], o[q])['bias'], met(p2[q], o[q])['bias']],
            rmse_by_lead={int(k): [met(x[K == k], o[K == k])['rmse'] for x in (P, p1, p2)] for k in (0, 7, 15)})
    out['W(+1,+8,+16)'] = W[[0, 7, 15]].round(2).tolist()
    return out

a = [r for r in runs if r['c'] + dt.timedelta(hours=22) < split]
b = [r for r in runs if r['c'] >= split]
print('fold 1 (fit early, test late)', len(a), len(b)); print(json.dumps(fitpred(a, b), indent=0))
print('fold 2 (fit late, test early)'); print(json.dumps(fitpred(b, a), indent=0))

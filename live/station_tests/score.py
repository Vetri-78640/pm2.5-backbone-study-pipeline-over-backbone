"""Score rebuilt live runs (hindcast.py, in ./work) against OpenAQ stations (dec.jsonl from ../openaq_fetch.py, 2026-12-10 to 12-17)
and test three simple corrections (fit on early runs, test on late runs)."""
import json, glob, os, datetime as dt, numpy as np

W = 'work'
T0 = dt.datetime(2026, 12, 10)
g = np.load(f'{W}/grid.npz')
lat2d, lon2d = g['lat'], g['lon']
cz = np.load(f'{W}/cams.npz')
cams, c0 = cz['pm'], dt.datetime.strptime(str(cz['t0']), '%Y%m%d%H')
NT = 24 * 9

st = []
for l in open('dec.jsonl'):
    r = json.loads(l)
    obs = np.full(NT, np.nan, np.float32)
    h, v = np.array(r['hours'], int), np.array(r['values'], np.float32)
    ok = (h >= 0) & (h < NT) & (v >= 0) & (v < 1000)
    obs[h[ok]] = v[ok]
    if np.isfinite(obs).sum() < 48:
        continue
    d2 = (lat2d - r['lat']) ** 2 + ((lon2d - r['lon']) * np.cos(np.radians(r['lat']))) ** 2
    i = np.unravel_index(np.argmin(d2), d2.shape)
    if np.sqrt(d2[i]) * 111 > 30:
        continue
    st.append(dict(name=r['name'], prov=r['provider'], lat=r['lat'], lon=r['lon'], ri=i[0], ci=i[1], obs=obs))
S = len(st)
slat, slon = np.array([s['lat'] for s in st]), np.array([s['lon'] for s in st])
OBS = np.stack([s['obs'] for s in st])
RI, CI = np.array([s['ri'] for s in st]), np.array([s['ci'] for s in st])
km = 111 * np.sqrt((slat[:, None] - slat[None]) ** 2 + ((slon[:, None] - slon[None]) * np.cos(np.radians(slat[:, None]))) ** 2)
print('stations', S, 'CPCB', sum(s['prov'] == 'CPCB' for s in st))

rows = []
for f in sorted(glob.glob(f'{W}/fc_*.npy')):
    c = dt.datetime.strptime(os.path.basename(f)[3:13], '%Y%m%d%H')
    fc = np.load(f)
    now = c + dt.timedelta(hours=6)
    pers = cams[int((now - c0).total_seconds() // 3600)][RI, CI]
    t_obs = int((c + dt.timedelta(hours=4) - T0).total_seconds() // 3600)
    o_now = OBS[:, t_obs] if 0 <= t_obs < NT else np.full(S, np.nan)
    m_now = cams[int((c + dt.timedelta(hours=4) - c0).total_seconds() // 3600)][RI, CI]
    for k in range(16):
        v = now + dt.timedelta(hours=k + 1)
        ti = int((v - T0).total_seconds() // 3600)
        if ti >= NT:
            continue
        o = OBS[:, ti]
        cm = cams[int((v - c0).total_seconds() // 3600)][RI, CI]
        for s in np.flatnonzero(np.isfinite(o)):
            rows.append((c.timestamp(), k, s, o[s], fc[k, RI[s], CI[s]], cm[s], pers[s], o_now[s], m_now[s]))
R = np.array(rows)
run, lead, sid, o, m, cm, ps, onow, mnow = R.T
sid = sid.astype(int); lead = lead.astype(int)
print('pairs', len(R), 'runs', len(np.unique(run)))


def met(p, o):
    ok = np.isfinite(p) & np.isfinite(o)
    p, o = p[ok], o[ok]
    return dict(n=int(len(o)), mae=round(float(np.abs(p - o).mean()), 2), rmse=round(float(np.sqrt(((p - o) ** 2).mean())), 2),
                bias=round(float((p - o).mean()), 2), r=round(float(np.corrcoef(p, o)[0, 1]), 3), obs=round(float(o.mean()), 1), pred=round(float(p.mean()), 1))


res = {'all': {n: met(x, o) for n, x in [('model', m), ('cams_target', cm), ('persistence', ps)]}}
res['by_lead'] = {int(k): {n: met(x[lead == k], o[lead == k]) for n, x in [('model', m), ('cams_target', cm), ('persistence', ps)]} for k in (0, 3, 7, 11, 15)}
q = np.quantile(o, [.25, .75])
res['high_quarter'] = {n: met(x[o >= q[1]], o[o >= q[1]]) for n, x in [('model', m), ('cams_target', cm)]}
res['low_quarter'] = {n: met(x[o <= q[0]], o[o <= q[0]]) for n, x in [('model', m), ('cams_target', cm)]}
dl = (np.abs(slat - 28.61) < 0.6) & (np.abs(slon - 77.21) < 0.6)
res['delhi_ncr'] = {n: met(x[dl[sid]], o[dl[sid]]) for n, x in [('model', m), ('cams_target', cm)]}

split = dt.datetime(2026, 12, 14).timestamp()
tr = run <= dt.datetime(2026, 12, 13, 6).timestamp()
te = run >= split
lo, lm, lc = np.log1p(o), np.log1p(m), np.log1p(cm)

# A: one log-linear map per lead, applied to every cell
pA = np.full(len(o), np.nan)
for k in range(16):
    a, b = (tr & (lead == k)), (te & (lead == k))
    X = np.stack([np.ones(a.sum()), lm[a]], 1)
    w = np.linalg.lstsq(X, lo[a], rcond=None)[0]
    pA[b] = np.expm1(w[0] + w[1] * lm[b])
# B: blend of the model and the CAMS forecast for the target hour, per lead
pB = np.full(len(o), np.nan)
for k in range(16):
    a, b = (tr & (lead == k)), (te & (lead == k))
    X = np.stack([np.ones(a.sum()), lm[a], lc[a]], 1)
    w = np.linalg.lstsq(X, lo[a], rcond=None)[0]
    pB[b] = np.expm1(w[0] + w[1] * lm[b] + w[2] * lc[b])
# C: station nudging: log error of CAMS at the last station hour (now - 2 h), from OTHER stations within 75 km,
#    distance weighted, added to the model with a weight per lead fitted on the early runs
err = np.log1p(onow) - np.log1p(mnow)
pC = np.full(len(o), np.nan)
near = (km < 75) & ~np.eye(S, dtype=bool)
wd = np.where(near, 1 / (km + 5), 0)
nud = np.full(len(o), np.nan)
for u in np.unique(run):
    i = np.flatnonzero(run == u)
    e = np.full(S, np.nan); e[sid[i]] = err[i]
    ok = np.isfinite(e)
    num, den = (wd[:, ok] * e[ok]).sum(1), wd[:, ok].sum(1)
    nn = np.where(den > 0, num / np.maximum(den, 1e-9), 0.0)
    nud[i] = nn[sid[i]]
for k in range(16):
    a, b = (tr & (lead == k)), (te & (lead == k))
    y = lo[a] - lm[a]
    X = np.stack([np.ones(a.sum()), nud[a]], 1)
    w = np.linalg.lstsq(X, y, rcond=None)[0]
    pC[b] = np.expm1(lm[b] + w[0] + w[1] * nud[b])
res['test_runs'] = dict(model=met(m[te], o[te]), cams_target=met(cm[te], o[te]), persistence=met(ps[te], o[te]),
                        A_log_linear=met(pA[te], o[te]), B_model_cams_blend=met(pB[te], o[te]), C_station_nudge=met(pC[te], o[te]))
res['test_runs_high_quarter'] = {n: met(x[te & (o >= q[1])], o[te & (o >= q[1])]) for n, x in [('model', m), ('A', pA), ('B', pB), ('C', pC)]}
res['test_runs_by_lead_rmse'] = {int(k): {n: met(x[te & (lead == k)], o[te & (lead == k)])['rmse'] for n, x in [('model', m), ('A', pA), ('B', pB), ('C', pC)]} for k in (0, 3, 7, 15)}

# the screenshot run: GFS 2026-12-16 18Z, Gurugram / Delhi stations
c = dt.datetime(2026, 12, 16, 18).timestamp()
pick = (run == c) & dl[sid]
res['screenshot_run_delhi_ncr'] = {}
for k in range(16):
    j = pick & (lead == k)
    if j.sum():
        v = dt.datetime.fromtimestamp(c) + dt.timedelta(hours=7 + k)
        res['screenshot_run_delhi_ncr'][f'+{k+1}h ({(v + dt.timedelta(hours=5, minutes=30)).strftime("%d %b %H:%M")} IST)'] = dict(
            stations=int(j.sum()), observed=round(float(o[j].mean()), 1), model=round(float(m[j].mean()), 1), cams=round(float(cm[j].mean()), 1))
gu = [i for i, s in enumerate(st) if 'urugram' in s['name'] or 'urgaon' in s['name']]
res['gurugram_stations'] = [st[i]['name'] for i in gu]
json.dump(res, open('score.json', 'w'), indent=1)
print(json.dumps(res, indent=1))

"""Station correction of the live forecast with hourly PM2.5 of Indian monitoring stations (OpenAQ).

Station error e = log(1 + observed) - log(1 + CAMS at the station's grid cell). Readings are labelled by the UTC hour
their period starts in (Indian stations report periods on IST boundaries, e.g. 01:30-02:30 UTC is labelled 01 UTC).
Two error fields are spread over the grid with a Gaussian kernel that fades to zero away from stations,
F(x) = sum g e / (sum g + kappa), g = exp(-(d / L)^2):
  N   from each station's latest error among the hours t1, t1 - 1 and t1 - 2, where t1 is 3 hours before the last
      input hour or before the clock time, whichever is earlier (the last input hour can be ahead of the clock);
  H_k from each station's mean error at the hour of day of lead hour k over the 48 hours ending at t1.
Lead hour k gets the log offset clip(a_k N + b_k H_k); with no usable history it falls back to clip(w_k N).
Readings pass a quality check first (qc_series: range, stuck sensors, spikes).
The page applies it as (1 + y) * exp(offset) - 1. Parameters (station_correction.json) were fitted on rebuilt live runs
of December 2026 and tested on other runs. The network's own forecast (forecast.npy) is not changed.
"""
import os, json, time, datetime as dt, urllib.request, urllib.error
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
HIST = 48


def api_key():
    k = os.environ.get('OPENAQ_KEY', '').strip()
    if not k and os.path.exists(os.path.expanduser('~/.openaq_key')):
        k = open(os.path.expanduser('~/.openaq_key')).read().strip()
    return k


def get(url, key):
    for attempt in range(2):
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, headers={'X-API-Key': key}), timeout=15)
            if int(r.headers.get('x-ratelimit-remaining', 5)) < 2:
                time.sleep(int(r.headers.get('x-ratelimit-reset', 30)) + 1)
            return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise
            if e.code in (404, 410):
                return {'results': []}
            time.sleep(10)
        except (urllib.error.URLError, OSError, ValueError):
            time.sleep(2)
    return {'results': []}


def fetch(stations, t_from, t_to, key, budget_s=720):
    """Hourly values {sensor: {label hour (UTC hour the period starts in): value}} for t_from <= label <= t_to."""
    out, t_end = {}, time.time() + budget_s
    a, b = (t_from - dt.timedelta(hours=1)).strftime('%Y-%m-%dT%H:00:00Z'), (t_to + dt.timedelta(hours=3)).strftime('%Y-%m-%dT%H:00:00Z')
    for s in stations:
        if time.time() > t_end:
            break
        d = get(f"https://api.openaq.org/v3/sensors/{s['sensor']}/hours?datetime_from={a}&datetime_to={b}&limit=200", key)
        v = {}
        for r in d.get('results', []):
            x = r.get('value')
            if x is not None and 0 <= x < 1000:
                t = dt.datetime.strptime(r['period']['datetimeFrom']['utc'], '%Y-%m-%dT%H:%M:%SZ').replace(minute=0)
                if t_from <= t <= t_to:
                    v[t] = float(x)
        out[s['sensor']] = v
    return out


def qc_series(v):
    """Same quality control as the station training (src/stationtrain.py): keep 1 to 999 ug/m3, drop runs of 6 or more
    identical readings (stuck sensor) and single readings more than 3 times and 100 above both neighbours (spikes)."""
    v = v.astype(np.float32).copy()
    v[~((v >= 1) & (v < 1000))] = np.nan
    T, i = len(v), 0
    while i < T:
        if np.isnan(v[i]):
            i += 1
            continue
        j = i
        while j + 1 < T and v[j + 1] == v[i]:
            j += 1
        if j - i + 1 >= 6:
            v[i:j + 1] = np.nan
        i = j + 1
    nb = np.fmax(np.r_[np.nan, v[:-1]], np.r_[v[1:], np.nan])
    v[np.isfinite(nb) & (v > 3 * nb) & (v - nb > 100)] = np.nan
    return v


def spread(lat2d, lon2d, slat, slon, e, L, kappa):
    ok = np.isfinite(e)
    if not ok.any():
        return np.zeros(lat2d.shape)
    la, lo, ee = slat[ok], slon[ok], e[ok]
    km = 111 * np.sqrt((lat2d.ravel()[:, None] - la[None]) ** 2 + ((lon2d.ravel()[:, None] - lo[None]) * np.cos(np.radians(lat2d.ravel()[:, None]))) ** 2)
    g = np.exp(-(km / L) ** 2)
    return ((g * ee).sum(1) / (g.sum(1) + kappa)).reshape(lat2d.shape)


def correction(cams, chours, lat2d, lon2d, key, n_lead=16):
    """cams: (T, H, W) CAMS in ug/m3 for the UTC hours `chours` (oldest first; the last one is the last input hour;
    HIST + 3 hours or more for the daily term). Returns (offsets (n_lead, H, W), info, ctx), ctx = station data used."""
    P = json.load(open(os.path.join(HERE, 'station_correction.json')))
    stations = json.load(open(os.path.join(HERE, 'stations.json')))
    now = chours[-1]
    clock = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None, minute=0, second=0, microsecond=0)
    t1 = min(now, clock) - dt.timedelta(hours=3)
    hh = [t1 - dt.timedelta(hours=HIST - 1 - j) for j in range(HIST)]
    obs = fetch(stations, hh[0], t1, key)
    sel = []
    for s in stations:
        d2 = (lat2d - s['lat']) ** 2 + ((lon2d - s['lon']) * np.cos(np.radians(s['lat']))) ** 2
        i = np.unravel_index(np.argmin(d2), d2.shape)
        if np.sqrt(d2[i]) * 111 <= 30 and obs.get(s['sensor']):
            sel.append((s, int(i[0]), int(i[1])))
    S = len(sel)
    slat, slon = np.array([s['lat'] for s, _, _ in sel]), np.array([s['lon'] for s, _, _ in sel])
    ri, ci = np.array([r for _, r, _ in sel], int), np.array([c for _, _, c in sel], int)
    idx = {t: j for j, t in enumerate(chours)}
    O = np.array([qc_series(np.array([obs[s['sensor']].get(t, np.nan) for t in hh], np.float32)) for s, _, _ in sel]).reshape(S, HIST)
    C = np.stack([cams[idx[t]][ri, ci] if t in idx else np.full(S, np.nan) for t in hh], 1)
    E = np.log1p(O) - np.log1p(C)
    e = np.full(S, np.nan)
    for b in (0, 1, 2):
        j = hh.index(t1 - dt.timedelta(hours=b))
        m = np.isnan(e) & np.isfinite(E[:, j])
        e[m] = E[m, j]
    if np.isfinite(e).sum() < P['min_stations']:
        raise RuntimeError(f'only {int(np.isfinite(e).sum())} stations reported in the last hours')
    N = spread(lat2d, lon2d, slat, slon, e, P['L_km'], P['kappa'])
    hod = np.array([t.hour for t in hh])
    B = np.full((S, 24), np.nan)
    for h in range(24):
        x = E[:, hod == h]
        n = np.isfinite(x).sum(1) > 0
        B[n, h] = np.nanmean(x[n], 1)
    use_hist = int((np.isfinite(B).sum(1) >= 20).sum()) >= P['min_stations']
    off = np.zeros((n_lead, *lat2d.shape), np.float32)
    for k in range(n_lead):
        if use_hist:
            Hk = spread(lat2d, lon2d, slat, slon, B[:, (now + dt.timedelta(hours=k + 1)).hour], P['L_km'], P['kappa'])
            off[k] = np.clip(P['a'][k] * N + P['b'][k] * Hk, -P['clip'], P['clip'])
        else:
            off[k] = np.clip(P['w'][k] * N, -P['clip'], P['clip'])
    info = dict(stations=int(np.isfinite(e).sum()), stations_listed=len(stations), daily_pattern=bool(use_hist),
                hours_utc=[(t1 - dt.timedelta(hours=b)).strftime('%Y-%m-%dT%H:00Z') for b in (2, 1, 0)],
                median_station_log_error=round(float(np.nanmedian(e)), 3))
    ctx = dict(sensors=np.array([s['sensor'] for s, _, _ in sel]), locations=np.array([s['location'] for s, _, _ in sel]),
               lat=slat, lon=slon, ri=ri, ci=ci, hours=hh, obs=O, cams=C)
    return off, info, ctx

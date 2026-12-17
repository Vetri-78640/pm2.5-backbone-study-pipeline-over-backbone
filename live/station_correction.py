"""Station correction of the live forecast with the latest hourly PM2.5 of Indian monitoring stations (OpenAQ).

For each station, e = log(1 + observed) - log(1 + CAMS input at its cell), at its latest hour among the last input hour
minus 3, 4 and 5 hours (an hourly reading is labelled by the UTC hour its period starts in; Indian stations report
periods on IST boundaries, e.g. 01:30-02:30 UTC is labelled 01 UTC, as in the fit). These errors are spread over the grid with a Gaussian kernel that fades to zero away from
stations, N(x) = sum g e / (sum g + kappa), g = exp(-(d / L)^2), and lead hour k gets the log offset clip(w_k N(x)).
The page applies it as (1 + y) * exp(offset) - 1. Parameters (station_correction.json) were fitted on rebuilt live runs
of December 2026 and tested on later runs. The network's own forecast (forecast.npy) is not changed.
"""
import os, json, time, datetime as dt, urllib.request, urllib.error
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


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
        d = get(f"https://api.openaq.org/v3/sensors/{s['sensor']}/hours?datetime_from={a}&datetime_to={b}&limit=100", key)
        v = {}
        for r in d.get('results', []):
            x = r.get('value')
            if x is not None and 0 <= x < 1000:
                t = dt.datetime.strptime(r['period']['datetimeFrom']['utc'], '%Y-%m-%dT%H:%M:%SZ').replace(minute=0)
                if t_from <= t <= t_to:
                    v[t] = float(x)
        out[s['sensor']] = v
    return out


def correction(cams_in, hours, lat2d, lon2d, key, n_lead=16):
    """cams_in: (10, H, W) CAMS input in ug/m3 for the UTC hours `hours` (oldest first). Returns (offsets (n_lead, H, W), info)."""
    P = json.load(open(os.path.join(HERE, 'station_correction.json')))
    stations = json.load(open(os.path.join(HERE, 'stations.json')))
    now = hours[-1]
    want = [now - dt.timedelta(hours=b) for b in (3, 4, 5)]
    obs = fetch(stations, want[-1], want[0], key)
    lat, lon, err = [], [], []
    for s in stations:
        v = obs.get(s['sensor'], {})
        t = next((t for t in want if t in v), None)
        if t is None:
            continue
        d2 = (lat2d - s['lat']) ** 2 + ((lon2d - s['lon']) * np.cos(np.radians(s['lat']))) ** 2
        i = np.unravel_index(np.argmin(d2), d2.shape)
        if np.sqrt(d2[i]) * 111 > 30:
            continue
        lat.append(s['lat']); lon.append(s['lon'])
        err.append(np.log1p(v[t]) - np.log1p(cams_in[hours.index(t)][i]))
    if len(err) < P['min_stations']:
        raise RuntimeError(f'only {len(err)} stations reported in the last hours')
    lat, lon, err = np.array(lat), np.array(lon), np.array(err)
    km = 111 * np.sqrt((lat2d.ravel()[:, None] - lat[None]) ** 2 + ((lon2d.ravel()[:, None] - lon[None]) * np.cos(np.radians(lat2d.ravel()[:, None]))) ** 2)
    g = np.exp(-(km / P['L_km']) ** 2)
    N = ((g * err).sum(1) / (g.sum(1) + P['kappa'])).reshape(lat2d.shape)
    w = np.array(P['w'])[:n_lead]
    off = np.clip(w[:, None, None] * N[None], -P['clip'], P['clip']).astype(np.float32)
    info = dict(stations=int(len(err)), stations_listed=len(stations), hours_utc=[t.strftime('%Y-%m-%dT%H:00Z') for t in want[::-1]],
                median_station_log_error=round(float(np.median(err)), 3))
    return off, info

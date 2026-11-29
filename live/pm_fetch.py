"""Hourly CAMS global PM2.5 over India from the Open-Meteo air-quality API on a 0.5 deg grid.
usage: python pm_fetch.py OUT.npz START_DATE END_DATE   (dates as YYYY-MM-DD, UTC, inclusive)
Data: CAMS global atmospheric composition forecasts (Copernicus), served by Open-Meteo.
"""
import sys, time, json, urllib.request, urllib.error
import numpy as np

out, a, b = sys.argv[1], sys.argv[2], sys.argv[3]
LAT = np.arange(6.5, 38.51, 0.5)
LON = np.arange(67.5, 98.51, 0.5)
pts = [(la, lo) for la in LAT for lo in LON]
data, times = np.full((len(pts), 0), np.nan, np.float32), None
cols = []
for i in range(0, len(pts), 100):
    chunk = pts[i:i + 100]
    q = (f"https://air-quality-api.open-meteo.com/v1/air-quality?latitude={','.join(f'{p[0]:.2f}' for p in chunk)}"
         f"&longitude={','.join(f'{p[1]:.2f}' for p in chunk)}&hourly=pm2_5&domains=cams_global&timezone=GMT"
         f"&start_date={a}&end_date={b}")
    for attempt in range(6):
        try:
            d = json.load(urllib.request.urlopen(q, timeout=120))
            break
        except urllib.error.HTTPError as e:
            msg = e.read().decode()[:200]
            print('HTTP', e.code, msg, flush=True)
            if attempt == 5:
                raise
            time.sleep(30 * (attempt + 1))
    d = d if isinstance(d, list) else [d]
    if times is None:
        times = d[0]['hourly']['time']
    for r in d:
        assert r['hourly']['time'] == times
        cols.append(np.array([np.nan if v is None else v for v in r['hourly']['pm2_5']], np.float32))
    print(f'{i + len(chunk)}/{len(pts)}', flush=True)
    time.sleep(1.5)
pm = np.stack(cols).reshape(len(LAT), len(LON), -1).transpose(2, 0, 1)
np.savez_compressed(out, pm=pm, lat=LAT, lon=LON, time=np.array(times))
print('saved', pm.shape, 'nan share', float(np.isnan(pm).mean()), 'mean', float(np.nanmean(pm)))

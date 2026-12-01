import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'eccodes'], check=True)
import time
"""Hourly GFS 0.25 deg fields over India from the NOAA AWS archive, as continuous hourly series.

Each 6-hourly cycle C gives valid hours C+1..C+6 from its 1- to 6-hour forecasts. Only the needed
records are downloaded (HTTP byte ranges from the .idx files). DSWRF (average since the cycle start)
and APCP (accumulation since the cycle start) are turned into hourly values.
usage: python gfs_fetch.py OUT_DIR START_CYCLE END_CYCLE   (cycles as YYYYMMDDHH, HH in 00 06 12 18)
"""
import os, sys, datetime as dt, concurrent.futures as cf
import numpy as np, requests, eccodes

URL = 'https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{d}/{c:02d}/atmos/gfs.t{c:02d}z.pgrb2.0p25.f{k:03d}'
WANT = {'TMP:2 m above ground': 't2', 'SPFH:2 m above ground': 'q2', 'UGRD:10 m above ground': 'u10',
        'VGRD:10 m above ground': 'v10', 'HPBL:surface': 'pblh', 'PRES:surface': 'psfc',
        'DSWRF:surface': 'swdown', 'APCP:surface': 'rain'}
ORDER = ['q2', 't2', 'u10', 'v10', 'pblh', 'psfc', 'swdown', 'rain']
LAT = np.arange(90, -90.001, -0.25)
LON = np.arange(0, 360, 0.25)
LI = np.where((LAT >= 6.0) & (LAT <= 39.0))[0]
LJ = np.where((LON >= 67.0) & (LON <= 99.0))[0]
S = requests.Session()


def records(url):
    lines = S.get(url + '.idx', timeout=60).text.strip().splitlines()
    out = {}
    for i, ln in enumerate(lines):
        p = ln.split(':')
        key = f'{p[3]}:{p[4]}'
        if key in WANT and WANT[key] not in out:
            start = int(p[1])
            end = int(lines[i + 1].split(':')[1]) - 1 if i + 1 < len(lines) else ''
            out[WANT[key]] = (start, end)
    assert set(out) == set(ORDER), (url, sorted(out))
    return out


def fetch(url):
    rec = records(url)
    res = {}
    for name, (a, b) in rec.items():
        r = S.get(url, headers={'Range': f'bytes={a}-{b}'}, timeout=120)
        r.raise_for_status()
        g = eccodes.codes_new_from_message(r.content)
        try:
            ni, nj = eccodes.codes_get(g, 'Ni'), eccodes.codes_get(g, 'Nj')
            v = eccodes.codes_get_values(g).reshape(nj, ni)
        finally:
            eccodes.codes_release(g)
        res[name] = v[np.ix_(LI, LJ)].astype(np.float32)
    return res


def cycle(out, t0):
    d, c = t0.strftime('%Y%m%d'), t0.hour
    raw = {}
    for k in range(1, 7):
        for attempt in range(4):
            try:
                raw[k] = fetch(URL.format(d=d, c=c, k=k))
                break
            except Exception as e:
                if attempt == 3:
                    raise
    for k in range(1, 7):
        f = dict(raw[k])
        prev = raw.get(k - 1)
        f['swdown'] = k * raw[k]['swdown'] - ((k - 1) * prev['swdown'] if prev else 0)
        f['rain'] = raw[k]['rain'] - (prev['rain'] if prev else 0)
        f['swdown'] = np.maximum(f['swdown'], 0)
        f['rain'] = np.maximum(f['rain'], 0)
        t = t0 + dt.timedelta(hours=k)
        np.save(os.path.join(out, t.strftime('%Y%m%d%H') + '.npy'), np.stack([f[n] for n in ORDER]))
    return t0



import subprocess, sys
OUT = '/kaggle/working'
MONTHS = [(2025, 12)] + [(2026, m) for m in range(1, 12)]


def month_cycles(y, m):
    a = dt.datetime(y, m, 1) - dt.timedelta(hours=6)
    b = (dt.datetime(y + (m == 12), m % 12 + 1, 1)) - dt.timedelta(hours=6)
    t, out = a, []
    while t <= b:
        out.append(t)
        t += dt.timedelta(hours=6)
    return out


tmp = '/tmp/gfs'
os.makedirs(tmp, exist_ok=True)
for y, m in MONTHS:
    name = os.path.join(OUT, f'gfs_{y}{m:02d}.npz')
    if os.path.exists(name):
        continue
    cyc = month_cycles(y, m)
    t0 = time.time()
    with cf.ThreadPoolExecutor(16) as ex:
        list(ex.map(lambda c: cycle(tmp, c), cyc))
    hours = []
    t = dt.datetime(y, m, 1)
    while t.month == m:
        hours.append(t)
        t += dt.timedelta(hours=1)
    arr = np.stack([np.load(os.path.join(tmp, h.strftime('%Y%m%d%H') + '.npy')) for h in hours]).astype(np.float32)
    assert np.isfinite(arr).all(), 'non-finite GFS values'
    np.savez_compressed(name, wx=arr, first_hour=hours[0].strftime('%Y-%m-%dT%H'), order=np.array(ORDER), lat=LAT[LI], lon=LON[LJ])
    for f in os.listdir(tmp):
        os.remove(os.path.join(tmp, f))
    print(f'{y}-{m:02d}: {arr.shape} in {time.time() - t0:.0f} s, finite {bool(np.isfinite(arr).all())}', flush=True)
print('done', flush=True)

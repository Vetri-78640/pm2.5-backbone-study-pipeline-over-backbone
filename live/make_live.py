"""Build the latest live input for the model: the last 10 hours of GFS weather and CAMS PM2.5 over India on
the model's 140 x 124 grid, in the format of example_input.npz, run the real-data ResGRU-UNet on it, and write
latest.npz (input), forecast.npy (16, 140, 124 in ug/m3), sharp.npy (sharpened maps), nudge.npy (station correction,
log offsets per lead hour, see station_correction.py), station_forecast.npy (station network, in shadow), latest.json (times), and the running record against stations
(archive/<hour>.npz and scores.csv, see record.py).
With --upload it replaces those files, in one commit, in the Hugging Face dataset imvetri/pm25-live
(token from the HF_TOKEN environment variable or the local Hugging Face login).
usage: python make_live.py OUT_DIR [--upload]
"""
import os, sys, json, time, datetime as dt, urllib.request, urllib.error, tempfile, importlib.util
import numpy as np, requests
from scipy.interpolate import RegularGridInterpolator
from huggingface_hub import snapshot_download, HfApi, CommitOperationAdd, CommitOperationDelete

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gfs_fetch as G
import sharpen as SH
import station_correction as SC
import record as RC
import station_inputs as SI

REPO = 'imvetri/pm25-live'
MODEL = 'imvetri/resgru-unet-pm25-live'
STATION_MODEL = 'imvetri/resgru-unet-pm25-stations'
FEATS = ['cpm25', 'q2', 't2', 'u10', 'v10', 'pblh', 'psfc', 'swdown', 'rain']


def latest_cycle(now):
    t = now.replace(minute=0, second=0, microsecond=0, hour=now.hour - now.hour % 6)
    for _ in range(8):
        url = G.URL.format(d=t.strftime('%Y%m%d'), c=t.hour, k=6) + '.idx'
        if requests.head(url, timeout=30).status_code == 200:
            return t
        t -= dt.timedelta(hours=6)
    raise RuntimeError('no complete GFS cycle in the last 48 hours')


def regrid(field, lat, lon, pts, shape):
    if lat[0] > lat[-1]:
        lat, field = lat[::-1], field[..., ::-1, :]
    lead = field.shape[:-2]
    f2 = field.reshape(-1, len(lat), len(lon))
    out = np.stack([RegularGridInterpolator((lat, lon), f, bounds_error=False, fill_value=None)(pts) for f in f2])
    return out.reshape(*lead, *shape).astype(np.float32)


def cams_pm(hours):
    """CAMS PM2.5 from Open-Meteo on a 0.5 deg grid for the given UTC hours -> (len(hours), 65, 63)."""
    lat, lon = np.arange(6.5, 38.51, 0.5), np.arange(67.5, 98.51, 0.5)
    pts = [(a, b) for a in lat for b in lon]
    want = [h.strftime('%Y-%m-%dT%H:00') for h in hours]
    a, b = hours[0].strftime('%Y-%m-%d'), hours[-1].strftime('%Y-%m-%d')
    cols = []
    for i in range(0, len(pts), 100):
        ch = pts[i:i + 100]
        q = (f"https://air-quality-api.open-meteo.com/v1/air-quality?latitude={','.join(f'{p[0]:.2f}' for p in ch)}"
             f"&longitude={','.join(f'{p[1]:.2f}' for p in ch)}&hourly=pm2_5&domains=cams_global&timezone=GMT"
             f"&start_date={a}&end_date={b}")
        for attempt in range(8):
            try:
                d = json.load(urllib.request.urlopen(q, timeout=120))
                break
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 502, 503, 504) or attempt == 7:
                    raise
                time.sleep(20 * (attempt + 1))
            except (urllib.error.URLError, OSError, ValueError):
                if attempt == 7:
                    raise
                time.sleep(10 * (attempt + 1))
        for r in (d if isinstance(d, list) else [d]):
            idx = [r['hourly']['time'].index(w) for w in want]
            v = [r['hourly']['pm2_5'][j] for j in idx]
            if any(x is None for x in v):
                raise RuntimeError('CAMS PM2.5 missing for some of the input hours')
            cols.append(np.array(v, np.float32))
        time.sleep(10)
    return np.stack(cols, 1).reshape(len(hours), len(lat), len(lon)), lat, lon


def station_network(raw, ctx, hours, st):
    """Forecast of the station network (station readings as input, src/stationtrain.py), run in shadow next to the
    live network: published as station_forecast.npy and scored in the record."""
    sdir = snapshot_download(STATION_MODEL)
    spec = importlib.util.spec_from_file_location('model_station', os.path.join(sdir, 'model.py'))
    MS = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(MS)
    blocked = json.load(open(os.path.join(sdir, 'station_blocklist.json')))
    ch = SI.channels(ctx, hours, st['lat'], st['lon'], blocked)
    fs, _ = MS.Forecaster(sdir)(raw, ch, start_hour=hours[0].hour)
    assert fs.shape == (16, *st['lat'].shape) and np.isfinite(fs).all() and fs.min() >= 0
    return fs.astype(np.float32)


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    mdir = snapshot_download(MODEL, allow_patterns=['*.py', '*.npz', '*.npy', '*.safetensors', '*.pt'])
    sys.path.insert(0, mdir)
    import model as M
    st = np.load(os.path.join(mdir, 'stats.npz'))
    pts = np.stack([st['lat'].ravel(), st['lon'].ravel()], -1)
    shape = st['lat'].shape
    c = latest_cycle(dt.datetime.now(dt.timezone.utc).replace(tzinfo=None))
    last = c + dt.timedelta(hours=6)
    hours = [last - dt.timedelta(hours=9 - k) for k in range(10)]
    with tempfile.TemporaryDirectory() as tmp:
        for cy in (c - dt.timedelta(hours=6), c):
            G.cycle(tmp, cy)
        wx = np.stack([np.load(os.path.join(tmp, h.strftime('%Y%m%d%H') + '.npy')) for h in hours])
    wx = regrid(wx, G.LAT[G.LI], G.LON[G.LJ], pts, shape)
    raw = {n: wx[:, k] for k, n in enumerate(G.ORDER)}
    raw['rain'] = np.maximum(raw['rain'], 0)
    raw['swdown'] = np.maximum(raw['swdown'], 0)
    chours = [hours[-1] - dt.timedelta(hours=SC.HIST + 5 - k) for k in range(SC.HIST + 6)]
    try:
        pm, la, lo = cams_pm(chours)
    except Exception as e:
        print('CAMS history failed, the station correction will use the latest readings only:', repr(e), flush=True)
        chours = hours
        pm, la, lo = cams_pm(chours)
    cams_all = np.maximum(regrid(pm, la, lo, pts, shape), 0)
    raw['cpm25'] = cams_all[-10:]
    assert all(raw[f].shape == (10, *shape) and np.isfinite(raw[f]).all() for f in FEATS)
    np.savez_compressed(os.path.join(out, 'latest.npz'), **{f: raw[f] for f in FEATS})
    fc, _ = M.Forecaster(mdir)(raw, start_hour=hours[0].hour)
    assert fc.shape == (16, *shape) and np.isfinite(fc).all() and fc.min() >= 0
    np.save(os.path.join(out, 'forecast.npy'), fc.astype(np.float32))
    corr = ctx = arch = fs = None
    try:
        key = SC.api_key()
        if not key:
            raise RuntimeError('no OpenAQ key')
        off, corr, ctx = SC.correction(cams_all, chours, st['lat'], st['lon'], key)
        np.save(os.path.join(out, 'nudge.npy'), off.astype(np.float32))
        print('station correction:', json.dumps(corr), flush=True)
        try:
            fs = station_network(raw, ctx, hours, st)
            np.save(os.path.join(out, 'station_forecast.npy'), fs)
            print('station network: mean', round(float(fs.mean()), 2), flush=True)
        except Exception as e:
            print('station network skipped:', repr(e), flush=True)
        arch = RC.save_run(out, hours[-1], ctx, fc, off, raw['cpm25'][-1], fs)
    except Exception as e:
        print('station correction skipped, the page will show the network forecast only:', repr(e), flush=True)
    try:
        sharp = SH.sharpen_maps(np.concatenate([raw['cpm25'], fc]), hours[-1].month, os.path.join(mdir, 'sharpener'))
        np.save(os.path.join(out, 'sharp.npy'), sharp)
    except Exception as e:
        sharp = None
        print('sharpening failed, the page will show the plain forecast only:', repr(e), flush=True)
    info = dict(first_hour_utc=hours[0].strftime('%Y-%m-%dT%H:00Z'), last_hour_utc=hours[-1].strftime('%Y-%m-%dT%H:00Z'),
                start_hour=hours[0].hour, gfs_cycle=c.strftime('%Y-%m-%dT%H:00Z'),
                created_utc=dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%MZ'),
                sources=dict(weather='NOAA GFS 0.25 deg, 1- to 6-hour forecasts of the last two cycles',
                             pm25='CAMS global atmospheric composition forecasts (Copernicus) via Open-Meteo, 0.5 deg'),
                pm25_mean_now=round(float(raw['cpm25'][-1].mean()), 2), forecast_mean=[round(float(x), 2) for x in fc.mean((1, 2))],
                model=MODEL, sharpened=sharp is not None, station_correction=corr,
                station_network=dict(model=STATION_MODEL, status='shadow: scored in the record, not shown') if fs is not None else None)
    json.dump(info, open(os.path.join(out, 'latest.json'), 'w'), indent=1)
    print(json.dumps(info), flush=True)
    if '--upload' in sys.argv:
        api = HfApi(token=os.environ.get('HF_TOKEN') or None)
        names = ['latest.npz', 'forecast.npy'] + (['sharp.npy'] if sharp is not None else []) + (['nudge.npy'] if corr else []) + (['station_forecast.npy'] if fs is not None else []) + ['latest.json']
        have = set(api.list_repo_files(REPO, repo_type='dataset'))
        ops = [CommitOperationAdd(path_in_repo=f, path_or_fileobj=os.path.join(out, f)) for f in names]
        ops += [CommitOperationDelete(path_in_repo=f) for f in ('sharp.npy', 'nudge.npy', 'station_forecast.npy') if f in have and f not in names]
        if arch:
            ops.append(CommitOperationAdd(path_in_repo=arch, path_or_fileobj=os.path.join(out, arch)))
            try:
                text, old = RC.score(api, REPO, ctx, hours[-1])
                if text:
                    open(os.path.join(out, 'scores.csv'), 'w').write(text)
                    ops.append(CommitOperationAdd(path_in_repo='scores.csv', path_or_fileobj=os.path.join(out, 'scores.csv')))
                    print('scored, record now', text.count('\n') - 1, 'runs', flush=True)
                ops += [CommitOperationDelete(path_in_repo=f) for f in old]
            except Exception as e:
                print('scoring skipped:', repr(e), flush=True)
        api.create_commit(repo_id=REPO, repo_type='dataset', operations=ops, commit_message=f'Live input {info["last_hour_utc"]}')
        api.super_squash_history(repo_id=REPO, repo_type='dataset', commit_message='Latest live input only')
        print('uploaded to', REPO, flush=True)


if __name__ == '__main__':
    main()

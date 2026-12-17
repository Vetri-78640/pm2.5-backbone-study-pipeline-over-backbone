"""Rebuild the live runs of past GFS cycles with the live code (make_live.py), without uploading.
usage: python hindcast.py WORK FIRST_CYCLE LAST_CYCLE   (cycles as YYYYMMDDHH)"""
import os, sys, datetime as dt, numpy as np
L = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, L)
import make_live as ML, gfs_fetch as G
from huggingface_hub import snapshot_download

work, a, b = sys.argv[1], dt.datetime.strptime(sys.argv[2], '%Y%m%d%H'), dt.datetime.strptime(sys.argv[3], '%Y%m%d%H')
gdir = os.path.join(work, 'gfs')
mdir = snapshot_download(ML.MODEL, allow_patterns=['*.py', '*.npz', '*.npy', '*.safetensors', '*.pt'])
sys.path.insert(0, mdir)
import model as M
st = np.load(os.path.join(mdir, 'stats.npz'))
pts = np.stack([st['lat'].ravel(), st['lon'].ravel()], -1)
shape = st['lat'].shape
np.savez(os.path.join(work, 'grid.npz'), lat=st['lat'], lon=st['lon'])

cyc = []
t = a
while t <= b:
    cyc.append(t)
    t += dt.timedelta(hours=6)
allh = [a - dt.timedelta(hours=3) + dt.timedelta(hours=k) for k in range(int((b - a).total_seconds() // 3600) + 3 + 6 + 16 + 1)]
cf = os.path.join(work, 'cams.npz')
if not os.path.exists(cf):
    pm, la, lo = ML.cams_pm(allh)
    np.savez(cf, pm=ML.regrid(pm, la, lo, pts, shape), t0=allh[0].strftime('%Y%m%d%H'))
cams = np.load(cf)['pm']
Forecaster = M.Forecaster(mdir)
out = []
for c in cyc:
    last = c + dt.timedelta(hours=6)
    hours = [last - dt.timedelta(hours=9 - k) for k in range(10)]
    wx = np.stack([np.load(os.path.join(gdir, h.strftime('%Y%m%d%H') + '.npy')) for h in hours])
    wx = ML.regrid(wx, G.LAT[G.LI], G.LON[G.LJ], pts, shape)
    raw = {n: wx[:, k] for k, n in enumerate(G.ORDER)}
    raw['rain'] = np.maximum(raw['rain'], 0)
    raw['swdown'] = np.maximum(raw['swdown'], 0)
    i0 = allh.index(hours[0])
    raw['cpm25'] = np.maximum(cams[i0:i0 + 10], 0)
    fc, _ = Forecaster(raw, start_hour=hours[0].hour)
    np.save(os.path.join(work, 'fc_' + c.strftime('%Y%m%d%H') + '.npy'), fc.astype(np.float32))
    print('run', c, 'first valid', (last + dt.timedelta(hours=1)).strftime('%Y-%m-%d %HZ'), 'mean', round(float(fc.mean()), 2), flush=True)
print('done', flush=True)

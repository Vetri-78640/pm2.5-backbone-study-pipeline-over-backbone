import os, sys, subprocess
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'netCDF4'], check=True)


def find_dir(root, must, depth=6):
    base = root.rstrip(os.sep).count(os.sep)
    for dp, dn, _ in os.walk(root):
        if all(os.path.exists(os.path.join(dp, m)) for m in must):
            return dp
        if dp.count(os.sep) - base >= depth:
            dn[:] = []
    return None

"""Assemble the real-data training set on the model grid, in the layout of the challenge data:
raw/<MONTH>/{cpm25,q2,t2,u10,v10,pblh,psfc,swdown,rain}.npy with shape (hours, 140, 124), and raw/lat_long.npy.

Weather: NOAA GFS 0.25 deg (monthly files from gfs_fetch.py). PM2.5: CAMS global forecasts (one NetCDF for the year from
ads_fetch.py), lead hours 0 to 11 of the 00 and 12 UTC runs, in ug/m3. Both are interpolated bilinearly to the model grid.
usage: python realdata_build.py GFS_DIR CAMS_DIR GRID_NPZ OUT_DIR   (GRID_NPZ holds lat and lon of the 140 x 124 grid)
"""
import os, sys, datetime as dt
import numpy as np

FEATS = ['cpm25', 'q2', 't2', 'u10', 'v10', 'pblh', 'psfc', 'swdown', 'rain']
MONTHS = [(2025, 12)] + [(2026, m) for m in range(1, 12)]
NAMES = {(2025, 12): 'DEC_25', **{(2026, m): n for m, n in zip(range(1, 12), ['JAN_26', 'FEB_26', 'MAR_26', 'APR_26', 'MAY_26', 'JUN_26', 'JUL_26', 'AUG_26', 'SEP_26', 'OCT_26', 'NOV_26'])}}


def weights(src_lat, src_lon, tlat, tlon):
    """Bilinear indices and weights for target points (tlat, tlon) on a regular source grid (any axis direction)."""
    ilat = np.argsort(src_lat)
    sl = src_lat[ilat]
    y = np.clip(np.searchsorted(sl, tlat) - 1, 0, len(sl) - 2)
    wy = np.clip((tlat - sl[y]) / (sl[y + 1] - sl[y]), 0, 1)
    x = np.clip(np.searchsorted(src_lon, tlon) - 1, 0, len(src_lon) - 2)
    wx = np.clip((tlon - src_lon[x]) / (src_lon[x + 1] - src_lon[x]), 0, 1)
    return ilat[y], ilat[y + 1], x, wy, wx


def apply(f, w):
    """f (..., nlat, nlon) -> (..., *target shape)."""
    y0, y1, x0, wy, wx = w
    return ((1 - wy) * (1 - wx) * f[..., y0, x0] + (1 - wy) * wx * f[..., y0, x0 + 1]
            + wy * (1 - wx) * f[..., y1, x0] + wy * wx * f[..., y1, x0 + 1]).astype(np.float32)


def main():
    gfs_dir, cams_dir, grid, out = sys.argv[1:5]
    g = np.load(grid)
    tlat, tlon = g['lat'], g['lon']
    os.makedirs(os.path.join(out, 'raw'), exist_ok=True)
    np.save(os.path.join(out, 'raw', 'lat_long.npy'), np.stack([tlat, tlon], -1).astype(np.float32))
    import netCDF4 as nc
    ds = nc.Dataset(os.path.join(cams_dir, 'cams_pm25_2025-12_to_2026-11.nc'))
    pm = np.ma.getdata(ds['pm2p5'][:]).astype(np.float32)  # (lead, ref, lat, lon), kg/m3
    vt = np.ma.getdata(ds['valid_time'][:]).astype(np.int64)  # (ref, lead) seconds since 1970
    clat, clon = (np.ma.getdata(ds[k][:]).astype(np.float64) for k in ('latitude', 'longitude'))
    start = int(dt.datetime(2025, 12, 1, tzinfo=dt.timezone.utc).timestamp())
    total = 365 * 24
    year = np.full((total, pm.shape[2], pm.shape[3]), np.nan, np.float32)
    for r in range(vt.shape[0]):
        for l in range(vt.shape[1]):
            h = (vt[r, l] - start) // 3600
            if 0 <= h < total:
                year[h] = pm[l, r] * 1e9  # ug/m3
    assert np.isfinite(year).all(), f'CAMS hours missing: {int((~np.isfinite(year).all((1, 2))).sum())}'
    del pm
    wg = None
    wc = weights(clat, clon, tlat, tlon)
    for y, m in MONTHS:
        name = NAMES[(y, m)]
        d = os.path.join(out, 'raw', name)
        if os.path.exists(os.path.join(d, 'rain.npy')):
            continue
        os.makedirs(d, exist_ok=True)
        G = np.load(os.path.join(gfs_dir, f'gfs_{y}{m:02d}.npz'))
        order = [str(x) for x in G['order']]
        wx = G['wx']
        T = wx.shape[0]
        assert np.isfinite(wx).all()
        if wg is None:
            wg = weights(G['lat'], G['lon'], tlat, tlon)
        for k, n in enumerate(order):
            np.save(os.path.join(d, f'{n}.npy'), apply(wx[:, k], wg))
        offset = (dt.datetime(y, m, 1) - dt.datetime(2025, 12, 1)).days * 24
        np.save(os.path.join(d, 'cpm25.npy'), np.maximum(apply(year[offset:offset + T], wc), 0))
        print(name, T, 'hours; PM2.5 mean', round(float(np.load(os.path.join(d, 'cpm25.npy')).mean()), 2), flush=True)
    print('done')



import sys
G = find_dir('/kaggle/input', ['gfs_202512.npz'])
A = find_dir('/kaggle/input', ['cams_pm25_2025-12_to_2026-11.nc'])
sys.argv = ['x', G, A, os.path.join(A, 'grid.npz'), '/kaggle/working']
main()

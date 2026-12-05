"""Compare the live PM2.5 source (CAMS through Open-Meteo, 0.5 deg lattice, regridded the way make_live.py does) with the CAMS
download used in training (Copernicus ADS, regridded the way realdata_build.py does) on the hours both cover, on the model grid.
usage: python input_check.py ADS_NC OPENMETEO_NPZ STATS_NPZ OUT_JSON   (OPENMETEO_NPZ from pm_fetch.py; STATS_NPZ holds lat and lon)"""
import sys, json, datetime as dt
import numpy as np
import netCDF4 as nc
from scipy.interpolate import RegularGridInterpolator
import realdata_build as RB

ads_nc, om_npz, stats_npz, out = sys.argv[1:5]
om = np.load(om_npz)
times = [str(t) for t in om['time']]
ds = nc.Dataset(ads_nc)
pm = np.ma.getdata(ds['pm2p5'][:]).astype(np.float32)
vt = np.ma.getdata(ds['valid_time'][:]).astype(np.int64)
clat, clon = (np.ma.getdata(ds[k][:]).astype(np.float64) for k in ('latitude', 'longitude'))
idx = {int(vt[r, l]): (l, r) for r in range(vt.shape[0]) for l in range(vt.shape[1])}
st = np.load(stats_npz)
tlat, tlon = st['lat'], st['lon']
wc = RB.weights(clat, clon, tlat, tlon)
pts = np.stack([tlat.ravel(), tlon.ravel()], -1)
gi = lambda a: np.abs(np.diff(np.log1p(a), axis=0)).mean() + np.abs(np.diff(np.log1p(a), axis=1)).mean()
rows = []
for k, t in enumerate(times):
    ts = int(dt.datetime.strptime(t, '%Y-%m-%dT%H:%M').replace(tzinfo=dt.timezone.utc).timestamp())
    if ts not in idx or np.isnan(om['pm'][k]).any():
        continue
    l, r = idx[ts]
    ads = np.maximum(RB.apply(pm[l, r] * 1e9, wc), 0)
    live = np.maximum(RegularGridInterpolator((om['lat'], om['lon']), om['pm'][k], bounds_error=False, fill_value=None)(pts).reshape(tlat.shape), 0)
    rows.append((ads.mean(), live.mean(), np.corrcoef(np.log1p(ads).ravel(), np.log1p(live).ravel())[0, 1], np.sqrt(((ads - live) ** 2).mean()), gi(live) / gi(ads)))
rows = np.array(rows)
res = dict(first_hour=times[0], last_hour=times[-1], matched_hours=len(rows), mean_pm_training_source=float(rows[:, 0].mean()), mean_pm_live_source=float(rows[:, 1].mean()),
           mean_ratio_live_to_training=float(rows[:, 1].mean() / rows[:, 0].mean()), log_correlation_mean=float(rows[:, 2].mean()), log_correlation_min=float(rows[:, 2].min()),
           rmse_between_ugm3=float(rows[:, 3].mean()), gradient_energy_ratio_live_to_training=float(rows[:, 4].mean()))
json.dump(res, open(out, 'w'), indent=1)
print(json.dumps(res, indent=1))

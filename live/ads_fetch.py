"""Hourly CAMS global PM2.5 over India for Dec 2025 to Nov 2026 from the Atmosphere Data Store, one NetCDF for the whole year (a single request, because ADS queues each user's requests one or two at a time).

The series is built from the first 12 forecast hours of the 00 and 12 UTC runs (lead hours 0 to 11), which gives
every hour once. The key is read from ~/.adsapirc (lines "url: ..." and "key: ...") and never printed.
usage: python ads_fetch.py OUT_DIR
"""
import os, sys
import cdsapi

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
cfg = dict(l.strip().split(': ', 1) for l in open(os.path.expanduser('~/.adsapirc')) if ': ' in l)
f = os.path.join(out, 'cams_pm25_2025-12_to_2026-11.nc')
if not os.path.exists(f):
    cl = cdsapi.Client(url=cfg['url'], key=cfg['key'], quiet=True)
    cl.retrieve('cams-global-atmospheric-composition-forecasts', {
        'variable': ['particulate_matter_2.5um'],
        'date': ['2025-12-01/2026-11-30'],
        'time': ['00:00', '12:00'],
        'leadtime_hour': [str(h) for h in range(12)],
        'type': ['forecast'],
        'data_format': 'netcdf',
        'area': [39, 67, 6, 99],
    }, f + '.part')
    os.replace(f + '.part', f)
print('saved', f, round(os.path.getsize(f) / 1e6, 1), 'MB', flush=True)

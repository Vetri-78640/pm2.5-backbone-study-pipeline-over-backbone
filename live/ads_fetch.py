"""Hourly CAMS global PM2.5 over India for Dec 2025 to Nov 2026 from the Atmosphere Data Store, one NetCDF per month.

The series is built from the first 12 forecast hours of the 00 and 12 UTC runs (lead hours 0 to 11), which gives
every hour once. The key is read from ~/.adsapirc (lines "url: ..." and "key: ...") and never printed.
usage: python ads_fetch.py OUT_DIR
"""
import os, sys, calendar
import cdsapi

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
cfg = dict(l.strip().split(': ', 1) for l in open(os.path.expanduser('~/.adsapirc')) if ': ' in l)
c = cdsapi.Client(url=cfg['url'], key=cfg['key'], quiet=True)
for y, m in [(2025, 12)] + [(2026, k) for k in range(1, 12)]:
    f = os.path.join(out, f'cams_pm25_{y}{m:02d}.nc')
    if os.path.exists(f):
        continue
    days = [f'{d:02d}' for d in range(1, calendar.monthrange(y, m)[1] + 1)]
    c.retrieve('cams-global-atmospheric-composition-forecasts', {
        'variable': ['particulate_matter_2.5um'],
        'date': [f'{y}-{m:02d}-{days[0]}/{y}-{m:02d}-{days[-1]}'],
        'time': ['00:00', '12:00'],
        'leadtime_hour': [str(h) for h in range(12)],
        'type': ['forecast'],
        'data_format': 'netcdf',
        'area': [39, 67, 6, 99],
    }, f + '.part')
    os.replace(f + '.part', f)
    print('saved', f, round(os.path.getsize(f) / 1e6, 1), 'MB', flush=True)
print('done')

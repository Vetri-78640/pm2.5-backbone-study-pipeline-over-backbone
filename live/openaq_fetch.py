"""Hourly PM2.5 of the Indian monitoring stations in OpenAQ for one month (UTC), one line per station in a JSONL file.
Key from ~/.openaq_key (never printed). Resumes an interrupted run. usage: python openaq_fetch.py LOCATIONS_JSON OUT_JSONL START END
(START and END as YYYY-MM-DD, UTC, END inclusive)."""
import sys, os, json, time, datetime as dt, urllib.request, urllib.error

locs_f, out, a, b = sys.argv[1:5]
K = open(os.path.expanduser('~/.openaq_key')).read().strip()
t0 = dt.datetime.strptime(a, '%Y-%m-%d')
done = set()
if os.path.exists(out):
    done = {json.loads(l)['location'] for l in open(out)}
locs = json.load(open(locs_f))


def get(url):
    for attempt in range(8):
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, headers={'X-API-Key': K}), timeout=60)
            if int(r.headers.get('x-ratelimit-remaining', 5)) < 2:
                time.sleep(int(r.headers.get('x-ratelimit-reset', 30)) + 1)
            return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(30 * (attempt + 1)); continue
            if e.code in (404, 410): return {'results': []}
            if e.code >= 500:
                time.sleep(15 * (attempt + 1)); continue
            raise
        except Exception:
            time.sleep(10)
    print('skipped after retries:', url, flush=True)
    return {'results': []}


with open(out, 'a') as f:
    for i, L in enumerate(locs):
        if L['id'] in done: continue
        s = [x for x in L['sensors'] if x['parameter']['name'] == 'pm25' and 'g/m' in x['parameter']['units']]
        if not s: continue
        d = get(f"https://api.openaq.org/v3/sensors/{s[0]['id']}/hours?datetime_from={a}T00:00:00Z&datetime_to={b}T23:59:59Z&limit=1000")
        rows = [(int((dt.datetime.strptime(r['period']['datetimeFrom']['utc'], '%Y-%m-%dT%H:%M:%SZ') - t0).total_seconds() // 3600), r['value'])
                for r in d['results'] if r.get('value') is not None]
        f.write(json.dumps(dict(location=L['id'], sensor=s[0]['id'], name=L['name'], lat=L['coordinates']['latitude'], lon=L['coordinates']['longitude'],
                                monitor=L.get('isMonitor'), provider=L['provider']['name'], hours=[r[0] for r in rows], values=[r[1] for r in rows])) + '\n')
        f.flush()
        if i % 25 == 0: print(i, len(locs), flush=True)
        time.sleep(1.1)
print('done', flush=True)

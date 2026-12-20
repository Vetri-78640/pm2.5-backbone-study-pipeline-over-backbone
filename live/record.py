"""Running accuracy record of the live forecast against monitoring stations.

Each run keeps its forecast at the stations' grid cells (network, station-corrected, and persistence = CAMS at the
last input hour) in archive/<last input hour>.npz of the dataset. Once all 16 target hours of an archived run fall
inside the station history fetched by a later run (labels up to 3 hours before its last input hour or the clock time, whichever is earlier), that later run
scores it against the stations, next to CAMS at the target hour, and appends one line to scores.csv.
When the run also has the station network's forecast (in shadow), it is scored too (station_*).
Each line also keeps the 10th and 90th percentiles of log(1 + observed) - log(1 + corrected), from which the page shows a
likely range. Archive files older than KEEP_DAYS are deleted; scores.csv is kept.
"""
import os, io, csv, datetime as dt
import numpy as np

KEEP_DAYS = 14
COLS = (['run_last_hour_utc', 'scored_utc', 'pairs', 'stations'] + [f'{m}_{s}' for m in ('network', 'corrected', 'cams', 'persistence') for s in ('rmse', 'mae', 'bias', 'r')]
        + ['corrected_lq10', 'corrected_lq90'] + [f'station_{s}' for s in ('rmse', 'mae', 'bias', 'r')])


def save_run(out, last_hour, ctx, fc, off, cams_last, station=None):
    ri, ci = ctx['ri'], ctx['ci']
    net = fc[:, ri, ci]
    cor = np.maximum((1 + net) * np.exp(off[:, ri, ci]) - 1, 0)
    name = 'archive/' + last_hour.strftime('%Y%m%d%H') + '.npz'
    os.makedirs(os.path.join(out, 'archive'), exist_ok=True)
    extra = {} if station is None else dict(station=station[:, ri, ci].astype(np.float32))
    np.savez_compressed(os.path.join(out, name), sensors=ctx['sensors'], network=net.astype(np.float32), corrected=cor.astype(np.float32),
                        persistence=cams_last[ri, ci].astype(np.float32), last_hour=last_hour.strftime('%Y%m%d%H'), **extra)
    return name


def metrics(p, o):
    e = p - o
    return [round(float(np.sqrt((e ** 2).mean())), 2), round(float(np.abs(e).mean()), 2), round(float(e.mean()), 2), round(float(np.corrcoef(p, o)[0, 1]), 3)]


def score(api, repo, ctx, now):
    """Score archived runs whose 16 target hours are inside ctx['hours']. Returns (csv text or None, archive files to delete)."""
    from huggingface_hub import hf_hub_download
    files = api.list_repo_files(repo, repo_type='dataset')
    rows = []
    if 'scores.csv' in files:
        rows = list(csv.DictReader(open(hf_hub_download(repo, 'scores.csv', repo_type='dataset', force_download=True))))
    done = {r['run_last_hour_utc'] for r in rows}
    hh = ctx['hours']
    pos = {t: j for j, t in enumerate(hh)}
    col = {s: j for j, s in enumerate(ctx['sensors'].tolist())}
    old, new = [], 0
    for f in sorted(x for x in files if x.startswith('archive/') and x.endswith('.npz')):
        R = dt.datetime.strptime(f[8:18], '%Y%m%d%H')
        if now - R > dt.timedelta(days=KEEP_DAYS):
            old.append(f)
        tag = R.strftime('%Y-%m-%dT%H:00Z')
        tg = [R + dt.timedelta(hours=k + 1) for k in range(16)]
        if tag in done or not all(t in pos for t in tg):
            continue
        a = np.load(hf_hub_download(repo, f, repo_type='dataset'))
        has_st = 'station' in a.files
        P = {m: [] for m in ('network', 'corrected', 'cams', 'persistence', 'obs', 'station')}
        st = set()
        for j, s in enumerate(a['sensors'].tolist()):
            if s not in col:
                continue
            o = ctx['obs'][col[s], [pos[t] for t in tg]]
            c = ctx['cams'][col[s], [pos[t] for t in tg]]
            ok = np.isfinite(o) & np.isfinite(c)
            if not ok.any():
                continue
            st.add(s)
            P['obs'].append(o[ok]); P['cams'].append(c[ok])
            P['network'].append(a['network'][:, j][ok]); P['corrected'].append(a['corrected'][:, j][ok])
            P['persistence'].append(np.full(ok.sum(), a['persistence'][j]))
            if has_st:
                P['station'].append(a['station'][:, j][ok])
        if len(st) < 50:
            continue
        P = {m: np.concatenate(v) for m, v in P.items() if v}
        r = [tag, now.strftime('%Y-%m-%dT%H:%MZ'), len(P['obs']), len(st)]
        for m in ('network', 'corrected', 'cams', 'persistence'):
            r += metrics(P[m], P['obs'])
        lr = np.log1p(P['obs']) - np.log1p(P['corrected'])
        r += [round(float(np.percentile(lr, 10)), 3), round(float(np.percentile(lr, 90)), 3)]
        r += metrics(P['station'], P['obs']) if has_st else ['', '', '', '']
        rows.append(dict(zip(COLS, r)))
        new += 1
    if not new and 'scores.csv' in files:
        return None, old
    rows.sort(key=lambda r: r['run_last_hour_utc'])
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLS, lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue(), old

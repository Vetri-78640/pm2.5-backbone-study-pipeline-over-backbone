# %% [markdown]
# ## 18. Station readings as input to the live network (post-training)
#
# The live network was trained to forecast CAMS, so against monitoring stations it is about as good as CAMS. Here it
# gets three more input channels built from hourly OpenAQ station readings, and a second loss against the stations:
#
# - **Channels** (per input hour): E = station log error log(1 + obs) - log(1 + CAMS at the cell), spread over the grid
#   with a Gaussian kernel, F = sum g e / (sum g + kappa), g = exp(-(d / 50 km)^2); W = sum g / (sum g + kappa), how
#   close stations are; E48 = the same spread of each station's mean error over the 48 hours before the cut-off.
# - **No look-ahead:** readings of the last `lag` input hours are blanked (live they are not published yet). Training
#   draws lag from 3 to 7 hours; validation and test use 3, and the test also reports 6.
# - **Station split by grid cell** (seed 0): 65% of cells are input stations (A), 15% select the epoch (V), 20% are the
#   test (T). V and T stations are never an input and never in the loss.
# - **Station dropout:** each training window drops 20 to 50% of the A stations from the input; the loss scores all A
#   stations, the dropped ones with weight 2, so the network learns places without a station, not only copying.
# - **Start:** the live network's weights, with the new input weights at zero, so training starts from its forecast.
# - **Loss:** the live network's loss against CAMS + lambda x Huber in log space against the A stations. Two lambdas;
#   the epoch and the lambda are chosen by RMSE at the V stations in September and October.
# - **Rule fixed before the test:** the new network replaces the live network + station correction only if, in November
#   (lag 3), its RMSE and MAE at the T stations and its RMSE at the A stations are lower.

# %%
import json

ST = dict(L_KM=50.0, KAPPA=0.1, LAG=3, LAGS_TRAIN=(3, 4, 5, 6, 7), DROP=(0.2, 0.5), DROP_W=2.0,
          SPLIT=(0.65, 0.15, 0.20), SEED=0, MAX_KM=30.0, MIN48=12, EPOCHS=5, LR=1e-4, LAMBDAS=(0.5, 2.0))
C_BASE, C_ST = 20, 3
ST_FILES = {'DEC_25': 'openaq_2025-12.jsonl', 'JAN_26': 'openaq_2026-01.jsonl', 'FEB_26': 'openaq_2026-02.jsonl',
            'MAR_26': 'openaq_2026-03.jsonl', 'APR_26': 'openaq_2026-04.jsonl', 'MAY_26': 'openaq_2026-05.jsonl',
            'JUN_26': 'openaq_2026-06.jsonl', 'JUL_26': 'openaq_2026-07.jsonl', 'AUG_26': 'openaq_2026-08.jsonl',
            'SEP_26': 'openaq_2026-09.jsonl', 'OCT_26': 'openaq_2026-10.jsonl', 'NOV_26': 'nov2026.jsonl'}


def qc_series(v):
    """Quality control of one station's hourly series (NaN = missing): keep 1 to 999 ug/m3, drop runs of 6 or more
    identical readings (stuck sensor) and single readings more than 3 times and 100 above both neighbours (spikes)."""
    v = v.astype(np.float32).copy()
    v[~((v >= 1) & (v < 1000))] = np.nan
    T, i = len(v), 0
    while i < T:
        if np.isnan(v[i]):
            i += 1
            continue
        j = i
        while j + 1 < T and v[j + 1] == v[i]:
            j += 1
        if j - i + 1 >= 6:
            v[i:j + 1] = np.nan
        i = j + 1
    nb = np.fmax(np.r_[np.nan, v[:-1]], np.r_[v[1:], np.nan])
    v[np.isfinite(nb) & (v > 3 * nb) & (v - nb > 100)] = np.nan
    return v


def gauss(lat2d, lon2d, slat, slon):
    """(S, H*W) kernel weights g = exp(-(d / L)^2), d in km."""
    la, lo = lat2d.ravel()[None], lon2d.ravel()[None]
    km = 111.0 * np.sqrt((la - slat[:, None]) ** 2 + ((lo - slon[:, None]) * np.cos(np.radians(la))) ** 2)
    return np.exp(-(km / ST['L_KM']) ** 2).astype(np.float32)


def st_load(sdirs, stations_json, stats, months):
    """Station data on one timeline (hour 0 = 2025-12-01 00 UTC): obs (T, S), CAMS at the station cells, errors, cells,
    split groups, the blocklist (stations whose readings do not follow CAMS in the training months) and the kernel."""
    stl = json.load(open(stations_json))
    lat2d, lon2d = stats['lat'], stats['lon']
    offs, t_all = {}, 0
    for m in RT:
        offs[m] = t_all
        t_all += months[m]['T']
    col = {s['location']: j for j, s in enumerate(stl)}
    obs = np.full((t_all, len(stl)), np.nan, np.float32)
    for m in RT:
        p = next((os.path.join(d, ST_FILES[m]) for d in sdirs if os.path.exists(os.path.join(d, ST_FILES[m]))), None)
        if p is None:
            raise RuntimeError(f'no station file for {m}')
        seen = set()
        for line in open(p):
            r = json.loads(line)
            j = col.get(r['location'])
            if j is None or j in seen:
                continue
            seen.add(j)
            h = np.array(r['hours'], int) + offs[m]
            v = np.array([np.nan if x is None else x for x in r['values']], np.float32)
            ok = (h >= 0) & (h < t_all)
            obs[h[ok], j] = v[ok]
    ri, ci, keep = [], [], []
    for s in stl:
        d2 = (lat2d - s['lat']) ** 2 + ((lon2d - s['lon']) * np.cos(np.radians(s['lat']))) ** 2
        i = np.unravel_index(np.argmin(d2), d2.shape)
        ri.append(int(i[0])); ci.append(int(i[1])); keep.append(np.sqrt(d2[i]) * 111.0 <= ST['MAX_KM'])
    ri, ci = np.array(ri), np.array(ci)
    cams = np.concatenate([months[m]['raw'][:, ri, ci] for m in RT], 0).astype(np.float32)
    raw_n = np.isfinite(obs).sum(0)
    for j in range(len(stl)):
        obs[:, j] = qc_series(obs[:, j])
    qc_n = np.isfinite(obs).sum(0)
    tr_end = offs[next(m for m in RT if role_of(m) != 'train')]
    block = []
    for j in range(len(stl)):
        o, c = obs[:tr_end, j], cams[:tr_end, j]
        ok = np.isfinite(o)
        if ok.sum() < min(500, 0.5 * tr_end):
            block.append(j)
            continue
        lr = np.log1p(o[ok]) - np.log1p(c[ok])
        r = np.corrcoef(np.log1p(o[ok]), np.log1p(c[ok]))[0, 1]
        if not np.isfinite(r) or r < 0.1 or abs(np.median(lr)) > 1.5:
            block.append(j)
    keep = np.array(keep) & ~np.isin(np.arange(len(stl)), block)
    cells = sorted({(ri[j], ci[j]) for j in np.flatnonzero(keep)})
    rng = np.random.default_rng(ST['SEED'])
    u = rng.random(len(cells))
    a, v = ST['SPLIT'][0], ST['SPLIT'][0] + ST['SPLIT'][1]
    gcell = {c: ('A' if x < a else 'V' if x < v else 'T') for c, x in zip(cells, u)}
    group = np.array([gcell[(ri[j], ci[j])] if keep[j] else '-' for j in range(len(stl))])
    sel = np.flatnonzero(keep)
    obs, cams, ri, ci, group = obs[:, sel], cams[:, sel], ri[sel], ci[sel], group[sel]
    slat, slon = np.array([stl[j]['lat'] for j in sel]), np.array([stl[j]['lon'] for j in sel])
    err = (np.log1p(obs) - np.log1p(cams)).astype(np.float32)
    A = group == 'A'
    dA = np.array([np.min(111.0 * np.sqrt((slat[A] - slat[j]) ** 2 + ((slon[A] - slon[j]) * np.cos(np.radians(slat[j]))) ** 2))
                   for j in range(len(sel))])
    info = dict(stations_listed=len(stl), kept=int(len(sel)), blocked=[stl[j]['location'] for j in block],
                groups={g: int((group == g).sum()) for g in 'AVT'}, cells={g: int(sum(1 for c in cells if gcell[c] == g)) for g in 'AVT'},
                readings_raw=int(raw_n[sel].sum()), readings_after_qc=int(qc_n[sel].sum()))
    print('stations:', info, flush=True)
    return dict(obs=obs, cams=cams, err=err, ri=ri, ci=ci, group=group, A=A, V=group == 'V', T=group == 'T', lat=slat, lon=slon,
                dist_A=dA.astype(np.float32), offs=offs, G=gauss(lat2d, lon2d, slat, slon),
                locations=np.array([stl[j]['location'] for j in sel]), info=info)


def spread_rows(e, m, G):
    """e, m: (n, S) errors and use-mask -> fields (n, H*W) F = sum g e / (sum g + kappa) and W = sum g / (sum g + kappa)."""
    num = np.where(m, e, 0).astype(np.float32) @ G
    den = m.astype(np.float32) @ G
    return num / (den + ST['KAPPA']), den / (den + ST['KAPPA'])


def station_channels(SD, gs, use, lag):
    """The three station channels (3, T_IN, H, W) for a window whose first input hour is gs on the station timeline."""
    e = SD['err'][gs:gs + C.T_IN]
    m = np.isfinite(e) & use[None]
    m[C.T_IN - lag:] = False
    Fe, Fw = spread_rows(e, m, SD['G'])
    cut = gs + C.T_IN - 1 - lag
    h = SD['err'][max(0, cut - 47):cut + 1]
    n = np.isfinite(h).sum(0)
    m48 = (n >= ST['MIN48']) & use
    e48 = np.where(m48, np.nansum(h, 0) / np.maximum(n, 1), 0)
    F48, _ = spread_rows(e48[None], m48[None], SD['G'])
    out = np.empty((C_ST, C.T_IN, C.H, C.W), np.float32)
    out[0] = Fe.reshape(C.T_IN, C.H, C.W)
    out[1] = Fw.reshape(C.T_IN, C.H, C.W)
    out[2] = F48.reshape(1, C.H, C.W)
    return out


class StationWindows(RealWindows):
    """RealWindows with the station channels appended and the station readings at the 16 target hours.
    Train: random lag and station dropout among the A stations; loss weights on A (dropped ones x DROP_W).
    Other roles: all A stations as input, fixed lag; weights mark the stations to score (V or T)."""

    def __init__(self, months, static, stats, role, SD, lag=None, score='V'):
        super().__init__(months, static, stats, role)
        self.SD, self.lag, self.score = SD, lag, score

    def __getitem__(self, i):
        x, t_log, t_raw, last_log, mask = super().__getitem__(i)
        k, s = self.samples[i]
        SD = self.SD
        gs = SD['offs'][k] + s
        if self.role == 'train':
            rng = np.random.default_rng((torch.initial_seed() + 7919 * i) % 2 ** 32)
            lag = int(rng.choice(ST['LAGS_TRAIN']))
            drop = SD['A'] & (rng.random(len(SD['A'])) < rng.uniform(*ST['DROP']))
            use = SD['A'] & ~drop
            w = np.where(drop, ST['DROP_W'], 1.0) * SD['A']
        else:
            lag, use = self.lag or ST['LAG'], SD['A']
            w = SD[self.score].astype(np.float32)
        sc = station_channels(SD, gs, use, lag)
        o = SD['obs'][gs + C.T_IN:gs + C.WIN]
        sw = (np.isfinite(o) * w[None]).astype(np.float32)
        st = np.log1p(np.nan_to_num(o, nan=0.0)).astype(np.float32)
        return (torch.cat([x, torch.from_numpy(sc)], 0), t_log, t_raw, last_log, mask, torch.from_numpy(st), torch.from_numpy(sw))


def widen(state, c_old=C_BASE, c_new=C_BASE + C_ST, t_in=10):
    """Live network weights for c_new input channels: the new input columns of the first conv and its skip are zero."""
    sd = {k: v.clone() for k, v in state.items()}
    for k in ('enc0.c1.weight', 'enc0.skip.weight'):
        w = sd[k]
        z = torch.zeros(w.shape[0], (c_new - c_old) * t_in, *w.shape[2:], dtype=w.dtype)
        sd[k] = torch.cat([w, z], 1)
    return sd


@torch.no_grad()
def st_predict(model, ds, SD, base=False):
    """Forecasts (N, 16, S) in ug/m3 at the station cells; base=True feeds the first 20 channels to a 20-channel model.
    Also returns the benchmark terms against CAMS over the whole map."""
    model.eval()
    dl = DataLoader(ds, batch_size=4, shuffle=False, num_workers=C.WORKERS, pin_memory=True)
    ri, ci = torch.as_tensor(SD['ri'], device=DEVICE), torch.as_tensor(SD['ci'], device=DEVICE)
    out, acc = [], defaultdict(list)
    for x, t_log, t_raw, last_log, mask, st, sw in dl:
        x = x[:, :C_BASE] if base else x
        with torch.autocast('cuda', enabled=DEVICE.type == 'cuda'):
            pl = model(x.to(DEVICE), last_log.to(DEVICE))
        pr = F.relu(torch.expm1(pl.float().clamp(max=13.0)))
        comp_metric_batch(pr, t_raw.to(DEVICE), mask.to(DEVICE), acc)
        out.append(pr[:, :, ri, ci].cpu().numpy())
    return np.concatenate(out), comp_metric_final(acc)


def st_obs_targets(ds, SD):
    """(N, 16, S) station readings, CAMS at the target hours and persistence (CAMS at the last input hour)."""
    gs = np.array([SD['offs'][k] + s for k, s in ds.samples])
    t = gs[:, None] + C.T_IN + np.arange(C.T_OUT)[None]
    return SD['obs'][t], SD['cams'][t], np.repeat(SD['cams'][gs + C.T_IN - 1][:, None], C.T_OUT, 1), gs


def st_metrics(o, p):
    ok = np.isfinite(o) & np.isfinite(p)
    o, p = o[ok].astype(np.float64), p[ok].astype(np.float64)
    if len(o) < 10:
        return dict(n=int(len(o)))
    d = p - o
    return dict(n=int(len(o)), rmse=round(float(np.sqrt((d * d).mean())), 3), mae=round(float(np.abs(d).mean()), 3),
                bias=round(float(d.mean()), 3), r=round(float(np.corrcoef(p, o)[0, 1]), 4), mean_obs=round(float(o.mean()), 2))


def sc_correct(pred, SD, gs, lag, P):
    """The deployed station correction (live/station_correction.py) applied to forecasts at the station cells, with the
    A stations as input: N from the latest error among cut, cut-1, cut-2; H_k from the 48-hour hour-of-day means."""
    Gc = SD['G'][:, SD['ri'] * C.W + SD['ci']]
    out = np.empty_like(pred)
    A = SD['A']
    for i, g in enumerate(gs):
        cut = g + C.T_IN - 1 - lag
        e = np.full(len(A), np.nan, np.float32)
        for b in (0, 1, 2):
            x = SD['err'][cut - b]
            m = np.isnan(e) & np.isfinite(x)
            e[m] = x[m]
        mN = np.isfinite(e) & A
        N = (np.where(mN, e, 0) @ Gc) / (mN.astype(np.float32) @ Gc + P['kappa'])
        hh = np.arange(cut - 47, cut + 1)
        Eh = SD['err'][np.clip(hh, 0, None)]
        Eh[hh < 0] = np.nan
        B = np.full((len(A), 24), np.nan, np.float32)
        for h in range(24):
            x = Eh[hh % 24 == h]
            n = np.isfinite(x).sum(0) > 0
            B[n, h] = np.nanmean(x[:, n], 0)
        use_hist = int(((np.isfinite(B).sum(1) >= 20) & A).sum()) >= P['min_stations']
        for k in range(C.T_OUT):
            if use_hist:
                b = B[:, (g + C.T_IN + k) % 24]
                mH = np.isfinite(b) & A
                Hk = (np.where(mH, b, 0) @ Gc) / (mH.astype(np.float32) @ Gc + P['kappa'])
                off = np.clip(P['a'][k] * N + P['b'][k] * Hk, -P['clip'], P['clip'])
            else:
                off = np.clip(P['w'][k] * N, -P['clip'], P['clip'])
            out[i, k] = np.maximum((1 + pred[i, k]) * np.exp(off) - 1, 0)
    return out


def st_train(model, name, tr, va, SD, lam, epochs, lr):
    """Fine-tune with the CAMS loss + lam x station loss; keep the epoch with the lowest RMSE at the V stations."""
    crit = CompositeLoss(C.LOSS_A, C.EP_WT_A)
    ri, ci = torch.as_tensor(SD['ri'], device=DEVICE), torch.as_tensor(SD['ci'], device=DEVICE)
    hw = horizon_weights(DEVICE)[None, :, None]
    tl = DataLoader(tr, batch_size=4, shuffle=True, num_workers=C.WORKERS, pin_memory=True, drop_last=True,
                    persistent_workers=C.WORKERS > 0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=C.WD)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=len(tl) * epochs, pct_start=0.05,
                                                div_factor=20, final_div_factor=200)
    scaler = torch.amp.GradScaler('cuda', enabled=DEVICE.type == 'cuda')
    ema = EMA(model, C.EMA_DECAY)
    O, _, _, _ = st_obs_targets(va, SD)
    best, log = (np.inf, 0), []
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        acc = defaultdict(float)
        for i, (x, t_log, t_raw, last_log, mask, st, sw) in enumerate(tl):
            x, t_log, t_raw = x.to(DEVICE, non_blocking=True), t_log.to(DEVICE), t_raw.to(DEVICE)
            last_log, mask, st, sw = last_log.to(DEVICE), mask.to(DEVICE), st.to(DEVICE), sw.to(DEVICE)
            with torch.autocast('cuda', enabled=DEVICE.type == 'cuda'):
                pl = model(x, last_log)
            pl = pl.float()
            lc, _ = crit(pl, t_log, t_raw, mask)
            ws = sw * hw
            ls = (F.smooth_l1_loss(pl[:, :, ri, ci], st, beta=1.0, reduction='none') * ws).sum() / (ws.sum() + EPS)
            loss = lc + lam * ls
            if not torch.isfinite(loss):
                print(f'  [{name} E{ep} {i}] non-finite loss, skipped', flush=True)
                opt.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update(model)
            opt.zero_grad(set_to_none=True)
            acc['cams'] += lc.item(); acc['station'] += ls.item(); acc['n'] += 1
            if i % 400 == 0:
                print(f'  [{name} E{ep} {i}/{len(tl)}] cams {lc.item():.4f} station {ls.item():.4f}', flush=True)
        raw_sd = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema.state_for_eval(model))
        P, sc = st_predict(model, va, SD)
        rm = st_metrics(O[:, :, SD['V']], P[:, :, SD['V']])
        row = dict(epoch=ep, train_cams=acc['cams'] / max(acc['n'], 1), train_station=acc['station'] / max(acc['n'], 1),
                   val_V_rmse=rm.get('rmse'), val_V_mae=rm.get('mae'), val_cams_score=round(sc['score'], 5), minutes=round((time.time() - t0) / 60, 1))
        print(f'[{name}] {row}', flush=True)
        log.append(row)
        if rm['rmse'] < best[0]:
            best = (rm['rmse'], ep)
            torch.save({'model': ema.state_for_eval(model), 'epoch': ep, 'val': row, 'c_in': C_BASE + C_ST}, os.path.join(C.WORK, f'{name}_best.pt'))
        model.load_state_dict(raw_sd)
    return best, log


def st_report(models, ds_by_lag, SD, P_sc):
    """Test scores at the T, V and A stations for every model, lags 3 and 6; T stations also by distance to an A station."""
    res = {}
    bins = [(0, 10), (10, 30), (30, 100), (100, 1e9)]
    for lag, ds in ds_by_lag.items():
        O, Cm, Pers, gs = st_obs_targets(ds, SD)
        preds = {'cams_at_target': Cm, 'persistence': Pers}
        score = {}
        for nm, (m, base) in models.items():
            p, sc = st_predict(m, ds, SD, base=base)
            preds[nm] = p
            score[nm] = {k: round(v, 5) for k, v in sc.items() if k in ('score', 'gsmape', 'esmape', 'ecorr')}
            if base:
                preds[nm + ' + station correction'] = sc_correct(p, SD, gs, lag, P_sc)
        r = dict(benchmark_vs_cams=score, groups={})
        for g in ('T', 'V', 'A'):
            m = SD[g]
            r['groups'][g] = {nm: st_metrics(O[:, :, m], p[:, :, m]) for nm, p in preds.items()}
        for lo, hi in bins:
            m = SD['T'] & (SD['dist_A'] >= lo) & (SD['dist_A'] < hi)
            if m.any():
                r['groups'][f'T_{lo}_{int(min(hi, 9999))}km'] = dict(n_stations=int(m.sum()), **{nm: st_metrics(O[:, :, m], p[:, :, m]) for nm, p in preds.items()})
        r['T_by_lead'] = {str(j + 1): {nm: st_metrics(O[:, j][:, SD['T']], p[:, j][:, SD['T']]) for nm, p in preds.items()} for j in (0, 5, 11, 15)}
        res[f'lag{lag}'] = r
        for g in ('T', 'A'):
            print(f'lag {lag} {g}:', {nm: (v.get('rmse'), v.get('mae')) for nm, v in r['groups'][g].items()}, flush=True)
    return res


def station_run(sdirs, stations_json, init_ckpt, sc_json):
    t0 = time.time()
    if C.IS_KAGGLE:
        check_gpu()
    stats = rt_stats()
    months, sig = rt_load(stats)
    static = build_static(stats, np.mean(sig, axis=0))
    SD = st_load(sdirs, stations_json, stats, months)
    P_sc = json.load(open(sc_json))
    res = dict(settings={k: list(v) if isinstance(v, tuple) else v for k, v in ST.items()}, stations=SD['info'], runs={})
    np.savez_compressed(os.path.join(C.WORK, 'station_split.npz'), locations=SD['locations'], group=SD['group'],
                        ri=SD['ri'], ci=SD['ci'], dist_A=SD['dist_A'])
    tr = StationWindows(months, static, stats, 'train', SD)
    va = StationWindows(months, static, stats, 'val', SD, score='V')
    base_sd = torch.load(init_ckpt, map_location='cpu', weights_only=False)['model']
    best = None
    for lam in ST['LAMBDAS']:
        seed_all(42)
        model = ResGRUUNet(C_BASE + C_ST).to(DEVICE)
        model.load_state_dict(widen(base_sd))
        name = f'station_lam{lam}'
        b, log = st_train(model, name, tr, va, SD, lam, ST['EPOCHS'], ST['LR'])
        res['runs'][name] = dict(best_val_V_rmse=b[0], best_epoch=b[1], log=log)
        if best is None or b[0] < best[0]:
            best = (b[0], name)
        del model
        gc.collect(); torch.cuda.empty_cache()
        json.dump(res, open(os.path.join(C.WORK, 'station_results.json'), 'w'), indent=1)
    res['chosen'] = best[1]
    print('chosen by V-station RMSE in Sep-Oct:', best, flush=True)
    base = ResGRUUNet(C_BASE).to(DEVICE)
    base.load_state_dict(base_sd)
    new = ResGRUUNet(C_BASE + C_ST).to(DEVICE)
    new.load_state_dict(torch.load(os.path.join(C.WORK, f'{best[1]}_best.pt'), map_location=DEVICE, weights_only=False)['model'])
    models = {'live network': (base, True), 'station network': (new, False)}
    res['val'] = st_report(models, {3: va}, SD, P_sc)
    te = {lag: StationWindows(months, static, stats, 'test', SD, lag=lag, score='T') for lag in (3, 6)}
    res['test'] = st_report(models, te, SD, P_sc)
    t = res['test']['lag3']['groups']
    nw, old = t['T']['station network'], t['T']['live network + station correction']
    res['rule_passed'] = bool(nw['rmse'] < old['rmse'] and nw['mae'] < old['mae']
                              and t['A']['station network']['rmse'] < t['A']['live network + station correction']['rmse'])
    print('rule passed:', res['rule_passed'], flush=True)
    res['minutes'] = round((time.time() - t0) / 60, 1)
    json.dump(res, open(os.path.join(C.WORK, 'station_results.json'), 'w'), indent=1)
    return res

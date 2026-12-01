# %% [markdown]
# ## 17. Retraining on real data (GFS weather and CAMS PM2.5), Dec 2025 to Nov 2026
#
# The study networks learned from 4 months of 2016 WRF-Chem simulation. Here the same pipeline, loss and recipe are
# trained on a year of real inputs: NOAA GFS weather and CAMS PM2.5, on the 140 x 124 grid (live/realdata_build.py).
#
# - **Roles:** December 2025 to August 2026 train, September and October validate (best epoch, calibration),
#   November is the test, scored once. Between roles the last 12 hours are left out so no window is adjacent.
# - **No leaks:** normalization, climatology, hour templates, the STL spread channel and the training episode masks
#   come from the training months only; STL runs on each month by itself.
# - **Clock:** the true UTC hour of every window is used for all splits, as a live forecast knows it.
# - **Variants:** fine-tune the leak-free study network (seed 42), and train one from scratch.
# - **Reported:** the benchmark score (episodes from STL on each month's truth), MAE, RMSE, R², persistence, the
#   study network without retraining, calibration fitted on validation, and Delhi and the most polluted cells.

# %%
C.MASKDIR = None


def art(name):
    for d in (C.WORK, C.RESUME_DIR, C.MASKDIR):
        if d:
            p = os.path.join(d, name)
            if os.path.exists(p):
                return p
    return None


R = dict(
    MONTHS=['DEC_25', 'JAN_26', 'FEB_26', 'MAR_26', 'APR_26', 'MAY_26', 'JUN_26', 'JUL_26', 'AUG_26', 'SEP_26', 'OCT_26', 'NOV_26'],
    ROLES={'DEC_25': 'train', 'JAN_26': 'train', 'FEB_26': 'train', 'MAR_26': 'train', 'APR_26': 'train', 'MAY_26': 'train',
           'JUN_26': 'train', 'JUL_26': 'train', 'AUG_26': 'train', 'SEP_26': 'val', 'OCT_26': 'val', 'NOV_26': 'test'},
    TEST_STRIDE=1,
)
RT = R['MONTHS']
C.MONTHS = RT
C.V4_DIR = None
C.CLEAN_STL = False


def role_of(month):
    return R['ROLES'][month]


def next_role(month):
    i = RT.index(month)
    return R['ROLES'][RT[i + 1]] if i + 1 < len(RT) else None


def rt_stats():
    """Normalization statistics from the training months only (every hour of them)."""
    cached = os.path.join(C.WORK, 'stats_real.npz')
    if os.path.exists(cached):
        d = np.load(cached)
        return {k: d[k] for k in d.files}
    nf = C.N_PRE
    s = np.zeros((nf, C.H, C.W), np.float64); sq = np.zeros_like(s)
    n = 0
    clim24 = np.zeros((24, C.H, C.W), np.float64); clim_cnt = np.zeros(24)
    dpm_s = np.zeros((C.H, C.W), np.float64); dpm_sq = np.zeros_like(dpm_s); dpm_n = 0
    sw_prof = np.zeros(24); t2_prof = np.zeros(24); cnt = np.zeros(24)
    for month in [m for m in RT if role_of(m) == 'train']:
        arrs = {f: np.load(os.path.join(C.RAW, month, f'{f}.npy')).astype(np.float32) for f in C.FEATS}
        T = arrs['cpm25'].shape[0]
        for f in C.FEATS:
            x = np.log1p(arrs[f]) if f in C.LOG_FEATS else arrs[f]
            i = C.FEATS.index(f)
            s[i] += x.sum(0); sq[i] += (x.astype(np.float64) ** 2).sum(0)
        ws, vent, adv = _derived(arrs)
        for i, x in zip(range(9, 12), (ws, vent, adv)):
            s[i] += x.sum(0); sq[i] += (x.astype(np.float64) ** 2).sum(0)
        n += T
        logc = np.log1p(arrs['cpm25'])
        for h in range(24):
            sel = logc[h::24]
            clim24[h] += sel.sum(0); clim_cnt[h] += sel.shape[0]
        d = np.diff(logc, axis=0)
        dpm_s += d.sum(0); dpm_sq += (d.astype(np.float64) ** 2).sum(0); dpm_n += d.shape[0]
        sm, tm = arrs['swdown'].mean(axis=(1, 2)), arrs['t2'].mean(axis=(1, 2))
        for i in range(T):
            sw_prof[i % 24] += sm[i]; t2_prof[i % 24] += tm[i]; cnt[i % 24] += 1
        del arrs; gc.collect()
    mean = (s / n).astype(np.float32)
    std = np.sqrt(np.maximum(sq / n - (s / n) ** 2, 1e-12)).astype(np.float32)
    med = np.median(std.reshape(nf, -1), axis=1)
    std = np.maximum(std, 0.1 * med[:, None, None])
    dpm_std = np.sqrt(np.maximum(dpm_sq / dpm_n - (dpm_s / dpm_n) ** 2, 1e-12)).astype(np.float32)
    dpm_std = np.maximum(dpm_std, 0.1 * np.median(dpm_std))
    ll = np.load(os.path.join(C.RAW, 'lat_long.npy')).astype(np.float32)
    out = dict(mean=mean, std=std, clim24=(clim24 / clim_cnt[:, None, None]).astype(np.float32), dpm_std=dpm_std,
               sw_prof=(sw_prof / cnt).astype(np.float32), t2_prof=(t2_prof / cnt).astype(np.float32),
               lat=ll[..., 0], lon=ll[..., 1])
    np.savez(cached, **out)
    return out


def rt_load(stats, only=None):
    """Months as in load_months; masks from the per-month STL files; the spread channel from training months only."""
    months, sig = {}, []
    for month in (only or RT):
        mp = art(f'ep_mask_{month}.npz')
        if not mp:
            raise RuntimeError(f'no STL file for {month}: run the masks stage first')
        d = np.load(mp)
        arrs = {f: np.load(os.path.join(C.RAW, month, f'{f}.npy')).astype(np.float32) for f in C.FEATS}
        months[month] = dict(feats=normalize_feats(arrs, stats), raw=arrs['cpm25'], log=np.log1p(arrs['cpm25']),
                             mask=d['mask'], T=arrs['cpm25'].shape[0], sw_mean=arrs['swdown'].mean(axis=(1, 2)),
                             t2_mean=arrs['t2'].mean(axis=(1, 2)))
        if role_of(month) == 'train':
            sig.append(d['sigma'])
        del arrs; gc.collect()
    return months, sig


class RealWindows(Dataset):
    """Windows of one role. Same items as PM25Windows; the true UTC hour is used for every split."""

    def __init__(self, months, static, stats, role):
        self.months, self.static, self.stats, self.role = months, static, stats, role
        self.keys = [k for k in months if role_of(k) == role]
        self.samples = []
        for k in self.keys:
            T = months[k]['T']
            gap = C.GAP if next_role(k) not in (None, role) else 0
            stride = 1 if role == 'train' else (R['TEST_STRIDE'] if role == 'test' else C.VAL_STRIDE)
            self.samples += [(k, s) for s in range(0, T - C.WIN - gap + 1, stride)]
        self.density = np.array([months[k]['mask'][s + C.T_IN:s + C.WIN].mean() for k, s in self.samples], np.float32)
        print(f'  {role}: {len(self.samples)} windows from {self.keys}')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        k, s = self.samples[i]
        m = self.months[k]
        h0 = s % 24
        x = np.empty((C.C_IN, C.T_IN, C.H, C.W), np.float32)
        x[:C.N_PRE] = m['feats'][s:s + C.T_IN].astype(np.float32).transpose(1, 0, 2, 3)
        dpm, anom = window_channels(m['log'][s:s + C.T_IN], h0, self.stats)
        x[12] = dpm
        hs, hc = hour_channels(h0)
        x[13] = hs[:, None, None]; x[14] = hc[:, None, None]
        x[15] = anom
        x[16:20] = self.static[:, None]
        t_log = m['log'][s + C.T_IN:s + C.WIN]
        t_raw = m['raw'][s + C.T_IN:s + C.WIN]
        return (torch.from_numpy(x), torch.from_numpy(t_log.copy()), torch.from_numpy(t_raw.copy()),
                torch.from_numpy(m['log'][s + C.T_IN - 1].copy()), torch.from_numpy(m['mask'][s + C.T_IN:s + C.WIN].astype(np.float32)))


def scores_of(model, ds, name):
    """Score a model on a dataset: benchmark terms, MAE, RMSE, R2, and Delhi / hotspot cells."""
    pred, tgt, msk = val_arrays(model, ds)
    out = dict(name=name, n_windows=len(ds))
    out.update(terms_of(wh_terms(pred, tgt, msk)))
    out.update(reg(pred, tgt))
    return out, pred, tgt, msk


def reg(p, y):
    d = p.astype(np.float64) - y
    sst = ((y - y.mean()) ** 2).sum()
    return dict(mae=float(np.abs(d).mean()), rmse=float(np.sqrt((d * d).mean())), r2=float(1 - (d * d).sum() / sst), bias=float(d.mean()))


def persistence_of(ds):
    out = np.zeros((len(ds), C.T_OUT, C.H, C.W), np.float32)
    for i in range(len(ds)):
        k, s = ds.samples[i]
        out[i] = ds.months[k]['raw'][s + C.T_IN - 1][None]
    return out


def cell_report(pred, per, tgt, tlat, tlon):
    """MAE of the model and of persistence at Delhi and over the most polluted 2% of cells, at leads 6, 12 and 16."""
    r, c = np.unravel_index(np.argmin((tlat - 28.61) ** 2 + (tlon - 77.21) ** 2), tlat.shape)
    hot = tgt.mean((0, 1)) > np.percentile(tgt.mean((0, 1)), 98)
    rep = {}
    for L in (6, 12, 16):
        h = L - 1
        rep[f'lead{L}'] = dict(delhi_truth=float(tgt[:, h, r, c].mean()), delhi_model=float(pred[:, h, r, c].mean()),
                               delhi_mae_model=float(np.abs(pred[:, h, r, c] - tgt[:, h, r, c]).mean()),
                               delhi_mae_persistence=float(np.abs(per[:, h, r, c] - tgt[:, h, r, c]).mean()),
                               hot_mae_model=float(np.abs(pred[:, h][:, hot] - tgt[:, h][:, hot]).mean()),
                               hot_mae_persistence=float(np.abs(per[:, h][:, hot] - tgt[:, h][:, hot]).mean()))
    return rep


def real_run(variants=('finetune', 'scratch'), seed=42, epochs_ft=8, epochs_sc=16, init_ckpt=None, old_model_dir=None):
    t0 = time.time()
    if C.IS_KAGGLE:
        check_gpu()
    print('=' * 60, '\nSTEP 1: statistics, STL files, datasets\n', '=' * 60)
    stats = rt_stats()
    months, sig = rt_load(stats)
    static = build_static(stats, np.mean(sig, axis=0))
    train_ds, val_ds, test_ds = (RealWindows(months, static, stats, r) for r in ('train', 'val', 'test'))
    res = dict(seed=seed, roles=R['ROLES'], windows=dict(train=len(train_ds), val=len(val_ds), test=len(test_ds)), models={})
    tlat, tlon = stats['lat'], stats['lon']

    print('=' * 60, '\nSTEP 2: persistence\n', '=' * 60)
    base = {}
    for nm, ds in (('val', val_ds), ('test', test_ds)):
        per = persistence_of(ds)
        tgt = np.stack([ds.months[k]['raw'][s + C.T_IN:s + C.WIN] for k, s in ds.samples]).astype(np.float32)
        msk = np.stack([ds.months[k]['mask'][s + C.T_IN:s + C.WIN] for k, s in ds.samples]).astype(np.uint8)
        r = dict(terms_of(wh_terms(per, tgt, msk)), **reg(per, tgt))
        res['models'].setdefault('persistence', {})[nm] = r
        print(f'  persistence {nm}: {r}', flush=True)
        base[nm] = per
        del tgt, msk
        gc.collect()

    for variant in variants:
        print('=' * 60, f'\nSTEP 3: {variant}\n', '=' * 60)
        seed_all(seed)
        model = BACKBONES['resgru']().to(DEVICE)
        name = f'real_{variant}_s{seed}'
        if variant == 'finetune':
            ck = init_ckpt or find_dir('/kaggle/input', ['resgru_s42_phaseA_best.pt']) + '/resgru_s42_phaseA_best.pt'
            model.load_state_dict(torch.load(ck, map_location=DEVICE, weights_only=False)['model'])
            ep, lr = epochs_ft, 1e-4
        else:
            ep, lr = epochs_sc, C.A_LR
        micro = pick_micro(model, train_ds, C.A_BATCH)
        run_phase(model, name, train_ds, val_ds, C.LOSS_A, C.EP_WT_A, lr, ep, C.A_BATCH, ep, micro)
        ck = torch.load(os.path.join(C.WORK, f'{name}_best.pt'), map_location=DEVICE, weights_only=False)
        model.load_state_dict(ck['model'])
        out = {}
        preds = {}
        for nm, ds in (('val', val_ds), ('test', test_ds)):
            r, pred, tgt, msk = scores_of(model, ds, f'{variant} {nm}')
            r['best_epoch'] = ck.get('epoch')
            out[nm] = r
            preds[nm] = (pred, tgt, msk)
            print(f'  {variant} {nm}: {r}', flush=True)
        sc = fit_scales(*preds['val'])
        for nm in ('val', 'test'):
            p, t, m = preds[nm]
            pc = p * sc[None, :, None, None]
            out[nm + '_calibrated'] = dict(terms_of(wh_terms(pc, t, m)), **reg(pc, t))
        out['scales'] = [round(float(v), 3) for v in sc]
        p, t, m = preds['test']
        out['cells_test'] = cell_report(p, base['test'], t, tlat, tlon)
        res['models'][variant] = out
        del preds, model
        gc.collect(); torch.cuda.empty_cache()
        json.dump(res, open(os.path.join(C.WORK, 'real_results.json'), 'w'), indent=1)

    if old_model_dir:
        print('=' * 60, '\nSTEP 4: the study network without retraining (its own 2016 statistics and static maps)\n', '=' * 60)
        ost = {k: v for k, v in np.load(os.path.join(old_model_dir, 'stats.npz')).items()}
        osig = np.mean([np.load(os.path.join(old_model_dir, f'ep_mask_clean_{m}.npz'))['sigma_tr'] for m in ('APRIL_16', 'JULY_16', 'OCT_16', 'DEC_16')], axis=0)
        ostatic = build_static(ost, osig)
        om, _ = rt_load(ost, only=[m for m in RT if role_of(m) != 'train'])
        old = {}
        for nm, role in (('val', 'val'), ('test', 'test')):
            ds = RealWindows(om, ostatic, ost, role)
            model = BACKBONES['resgru']().to(DEVICE)
            model.load_state_dict(torch.load(os.path.join(old_model_dir, 'resgru_s42_phaseA_best.pt'), map_location=DEVICE, weights_only=False)['model'])
            r, pred, tgt, msk = scores_of(model, ds, f'study network {nm}')
            old[nm] = r
            print(f'  study network {nm}: {r}', flush=True)
            if nm == 'test':
                old['cells_test'] = cell_report(pred, base['test'], tgt, tlat, tlon)
        res['models']['study_network_no_retraining'] = old
    res['minutes'] = round((time.time() - t0) / 60, 1)
    json.dump(res, open(os.path.join(C.WORK, 'real_results.json'), 'w'), indent=1)
    print('finished', res['minutes'], 'minutes', flush=True)
    return res

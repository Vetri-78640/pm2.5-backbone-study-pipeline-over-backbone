# %% [markdown]
# ## 12. Leak check: STL without validation hours
#
# Two inputs of the study read validation hours: the static channel "STL residual spread"
# (channel 19) and the training episode masks, both from a robust STL of each full month.
# This section reruns STL on the training hours [:vb] and on the validation hours [vb:]
# separately, rebuilds channel 19 from the training part only, and rescores every trained
# model on the same validation windows. Nothing is retrained. The test set (2017) never
# entered training, so it is not affected.
#
# - A: STL per month on [:vb] and [vb:]; how much the spread channel and the masks change.
# - B: every model with the original static (must equal the logged score) and the clean one;
#   validation scored with the official full-month masks and with masks from [vb:] alone.
# - C: the ResGRU-UNet minus AFNO V4 gap with the block bootstrap, and the ranking.

# %%
def stl_part(series):
    """Robust STL (period 24) on a (T, H, W) slice. Returns mask (T, H, W) and sigma (H, W)."""
    T = series.shape[0]
    d2 = series.reshape(T, -1).astype(np.float32)
    P = d2.shape[1]
    jobs = [(lo, min(lo + 512, P), C.STL_ROBUST) for lo in range(0, P, 512)]
    mask = np.zeros((T, P), np.uint8)
    sig = np.zeros(P, np.float32)
    if C.STL_PROCS == 1:
        _stl_init(d2)
        done = map(_stl_chunk, jobs)
    else:
        pool = MP_CTX.Pool(C.STL_PROCS, initializer=_stl_init, initargs=(d2,))
        it = pool.imap_unordered(_stl_chunk, jobs)
        done = (it.next(timeout=600) for _ in jobs)
    for lo, hi, m, s in done:
        mask[:, lo:hi] = m
        sig[lo:hi] = s
    if C.STL_PROCS != 1:
        pool.close()
        pool.join()
    return mask.reshape(T, C.H, C.W), sig.reshape(C.H, C.W)


def clean_stl(months):
    out = {}
    for k in months:
        p = os.path.join(C.WORK, f'ep_mask_clean_{k}.npz')
        if os.path.exists(p):
            d = np.load(p)
            out[k] = {n: d[n] for n in d.files}
            continue
        t0 = time.time()
        raw = np.load(os.path.join(C.RAW, k, 'cpm25.npy')).astype(np.float32)
        vb = month_val_start(raw.shape[0])
        m_tr, s_tr = stl_part(raw[:vb])
        m_va, _ = stl_part(raw[vb:])
        out[k] = dict(mask_tr=m_tr, sigma_tr=s_tr, mask_va=m_va)
        np.savez_compressed(p, **out[k])
        print(f'  {k}: STL on {vb} train + {raw.shape[0] - vb} val hours  ({time.time() - t0:.0f} s)')
    return out


def mask_change(old, new):
    d = old.astype(bool) != new.astype(bool)
    return dict(cells_changed=round(float(d.mean()), 6), old_rate=round(float(old.mean()), 6),
                new_rate=round(float(new.mean()), 6))


def gap_boot(TE, keys, mon):
    rng = np.random.default_rng(0)
    blocks = []
    for mi in range(len(keys)):
        idx = np.nonzero(mon == mi)[0]
        blocks.append([idx[j:j + BLOCK] for j in range(0, len(idx), BLOCK)])
    be = []
    for _ in range(N_BOOT):
        ix = np.concatenate([np.concatenate([b[k] for k in rng.integers(0, len(b), len(b))]) for b in blocks])
        be.append(score_t(*(a[ix] for a in TE['resgru'])) - score_t(*(a[ix] for a in TE['afnov4'])))
    gap = score_t(*TE['resgru']) - score_t(*TE['afnov4'])
    return dict(gap=round(gap, 5), ci95=[round(float(np.percentile(be, 2.5)), 5), round(float(np.percentile(be, 97.5)), 5)],
                share_above_0=round(float(np.mean(np.array(be) > 0)), 4))


def leakcheck():
    t0 = time.time()
    need = runs_needed()
    miss = [(b, s) for b, s in need if not ckpt_of(b, s)]
    ref = find_ref('regression_metrics.json')
    if miss or not ref:
        raise RuntimeError(f'missing: checkpoints {miss}, regression_metrics.json {bool(ref)}')
    print('=' * 60, '\nSTEP A: STL on training and validation hours separately (before CUDA starts)\n', '=' * 60)
    cl = clean_stl(C.MONTHS)
    if C.IS_KAGGLE:
        check_gpu()
    stats = build_stats()
    months, static = load_months(stats)
    keys = list(months)
    res = dict(months=keys, stl={}, checks={})
    sigma_clean = np.mean([cl[k]['sigma_tr'] for k in keys], axis=0)
    static_clean = build_static(stats, sigma_clean)
    assert np.array_equal(static_clean[:3], static[:3])
    a, b = static[3].ravel(), static_clean[3].ravel()
    res['spread_channel'] = dict(corr=round(float(np.corrcoef(a, b)[0, 1]), 6), max_abs_diff=round(float(np.abs(a - b).max()), 5),
                                 mean_abs_diff=round(float(np.abs(a - b).mean()), 5))
    for k in keys:
        m = months[k]['mask']
        vb = month_val_start(months[k]['T'])
        mt = cl[k]['mask_tr']
        res['stl'][k] = dict(vb=int(vb), T=int(months[k]['T']),
                             train_all=mask_change(m[:vb], mt), train_last48h=mask_change(m[vb - 48:vb], mt[-48:]),
                             val=mask_change(m[vb:], cl[k]['mask_va']))
        print(f'  {k}: {res["stl"][k]}')
    print('  spread channel old vs clean:', res['spread_channel'])

    val_ds = PM25Windows(months, static, stats, 'val')
    mon = np.array([mi for mi, _ in val_ds.samples])
    msk_va = np.stack([cl[val_ds.keys[mi]]['mask_va'][s - month_val_start(months[val_ds.keys[mi]]['T']) + C.T_IN:
                                                    s - month_val_start(months[val_ds.keys[mi]]['T']) + C.WIN]
                       for mi, s in val_ds.samples]).astype(np.uint8)

    print('=' * 60, f'\nSTEP B: {len(need)} models, original vs clean static\n', '=' * 60)
    models, tgt, msk = {}, None, None
    ens = {f: {'old': None, 'new': None} for f in FAMS}
    for bb, s in need:
        ck = torch.load(ckpt_of(bb, s), map_location=DEVICE, weights_only=False)
        model = BACKBONES[bb]().to(DEVICE)
        model.load_state_dict(ck['model'])
        logged = float(ck.get('metrics', {}).get('score', float('nan')))
        r = dict(logged=round(logged, 5))
        for tag, st in (('old', static), ('new', static_clean)):
            val_ds.static = st
            vp, t, m = val_arrays(model, val_ds)
            if tgt is None:
                tgt, msk = t, m
            r[tag] = terms_of(wh_terms(vp, tgt, msk))['score']
            r[tag + '_valmask'] = terms_of(wh_terms(vp, tgt, msk_va))['score']
            if bb in FAMS:
                e = ens[bb][tag]
                ens[bb][tag] = vp / 5 if e is None else e + vp / 5
            del vp
        r['diff'] = round(r['new'] - r['old'], 5)
        r['diff_valmask'] = round(r['new_valmask'] - r['old_valmask'], 5)
        models[f'{bb}_s{s}'] = r
        res['checks'][f'{bb} s{s} original static equals logged'] = abs(r['old'] - logged) < 1e-4
        print(f'  {bb} s{s}: logged {logged:.5f}  old {r["old"]:.5f}  clean {r["new"]:.5f}  diff {r["diff"]:+.5f}  '
              f'(val-only masks: {r["old_valmask"]:.5f} -> {r["new_valmask"]:.5f})')
        del model
        gc.collect()
        if DEVICE.type == 'cuda':
            torch.cuda.empty_cache()
    val_ds.static = static
    res['models'] = models
    if not all(res['checks'].values()):
        json.dump(res, open(os.path.join(C.WORK, 'leakcheck.json'), 'w'), indent=1)
        raise RuntimeError('original static does not reproduce the logged scores: ' +
                           str([k for k, v in res['checks'].items() if not v]))

    print('=' * 60, '\nSTEP C: 5-seed means, calibration, gap\n', '=' * 60)
    res['ensembles'], TE = {}, {}
    for tag in ('old', 'new'):
        TE[tag] = {}
        for f in FAMS:
            e = ens[f][tag]
            TE[tag][f] = wh_terms(e, tgt, msk)
            _, lomo, _ = calibrated(e, tgt, msk, mon, len(keys))
            res['ensembles'][f'{f}_5seed_{tag}'] = dict(score=terms_of(TE[tag][f])['score'],
                                                        cal_lomo=terms_of(wh_terms(lomo, tgt, msk))['score'],
                                                        valmask=terms_of(wh_terms(e, tgt, msk_va))['score'])
            del lomo
        res[f'gap_{tag}'] = gap_boot(TE[tag], keys, mon)
        print(f'  {tag}: ', {k: v for k, v in res['ensembles'].items() if k.endswith(tag)}, res[f'gap_{tag}'])
    rank = lambda tag: [b for b, _ in sorted(((b, models[f'{b}_s42'][tag]) for b in ROUND1), key=lambda z: -z[1])]
    res['ranking_old'], res['ranking_new'] = rank('old'), rank('new')
    R = json.load(open(ref))['models']
    for f in FAMS:
        o = res['ensembles'][f'{f}_5seed_old']
        res['checks'][f'{f} 5-seed old equals regression run'] = (abs(o['score'] - R[f'{f}_5seed']['score']) < 1e-4
                                                                 and abs(o['cal_lomo'] - R[f'{f}_5seed_cal_lomo']['score']) < 1e-4)
    d = [abs(r['diff']) for r in models.values()]
    res['summary'] = dict(max_abs_diff_single=round(max(d), 5), mean_abs_diff_single=round(float(np.mean(d)), 5),
                          ranking_unchanged=res['ranking_old'] == res['ranking_new'])
    res['all_checks_pass'] = all(res['checks'].values())
    res['minutes'] = round((time.time() - t0) / 60, 1)
    json.dump(res, open(os.path.join(C.WORK, 'leakcheck.json'), 'w'), indent=1)
    print('  leakcheck.json written;', res['summary'], 'checks:', 'all pass' if res['all_checks_pass'] else res['checks'])


if __name__ == '__main__':
    leakcheck()

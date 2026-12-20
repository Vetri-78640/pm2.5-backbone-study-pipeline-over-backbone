# %% [markdown]
# ## 19. Where the error against stations comes from (data dump for the error breakdown)
#
# Saves, for the stations of section 18 (same quality control, blocklist and A/V/T split):
# - every hourly reading and CAMS at the station cells, Dec 2025 to Nov 2026, and the raw weather at those cells;
# - for the Sep-Oct (val) and November (test) windows at lag 3: the live network forecast and the live network +
#   station correction at every station and lead, with the window start hour.
# The breakdown itself (by region, hour, level, lead, and the within-cell floor) is done offline from this file.

# %%
def error_dump(sdirs, stations_json, init_ckpt, sc_json):
    t0 = time.time()
    if C.IS_KAGGLE:
        check_gpu()
    stats = rt_stats()
    months, sig = rt_load(stats)
    static = build_static(stats, np.mean(sig, axis=0))
    SD = st_load(sdirs, stations_json, stats, months)
    P_sc = json.load(open(sc_json))
    met = {f: np.concatenate([np.load(os.path.join(C.RAW, m, f'{f}.npy'), mmap_mode='r')[:, SD['ri'], SD['ci']] for m in RT], 0)
           .astype(np.float32) for f in C.FEATS if f != 'cpm25'}
    base = ResGRUUNet(C_BASE).to(DEVICE)
    base.load_state_dict(torch.load(init_ckpt, map_location='cpu', weights_only=False)['model'])
    out = dict(obs=SD['obs'], cams=SD['cams'], ri=SD['ri'], ci=SD['ci'], lat=SD['lat'], lon=SD['lon'], group=SD['group'],
               locations=SD['locations'], dist_A=SD['dist_A'], offs=np.array([SD['offs'][m] for m in RT]),
               **{f'met_{k}': v for k, v in met.items()})
    for role, score in (('val', 'V'), ('test', 'T')):
        ds = StationWindows(months, static, stats, role, SD, lag=3, score=score)
        P, _ = st_predict(base, ds, SD, base=True)
        _, _, _, gs = st_obs_targets(ds, SD)
        out[f'{role}_gs'] = gs
        out[f'{role}_net'] = P.astype(np.float32)
        out[f'{role}_corr'] = sc_correct(P, SD, gs, 3, P_sc).astype(np.float32)
        print(role, P.shape, round((time.time() - t0) / 60, 1), 'min', flush=True)
    np.savez_compressed(os.path.join(C.WORK, 'station_errors.npz'), **out)
    print('saved station_errors.npz', round((time.time() - t0) / 60, 1), 'min', flush=True)

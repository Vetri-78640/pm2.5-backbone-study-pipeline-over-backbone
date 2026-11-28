"""Dry run of the leak-check notebook (kaggle/leakcheck/leakcheck_source.py) on small synthetic
data (CPU), with fake checkpoints for all 17 trained models. Run 1 does the real STL split.
Run 2 feeds STL results equal to the original masks and sigma, so every clean score must equal
the original one; this checks the indexing of the validation-only masks. No competition data.

Usage: python build_leakcheck.py && python dry_run_leakcheck.py
"""
import os, sys, json, tempfile, importlib.util
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
T, H, W = 300, 140, 124
root = tempfile.mkdtemp()
os.chdir(root)
spec = importlib.util.spec_from_file_location('leakcheck', os.path.join(HERE, '..', 'notebooks', 'kaggle', 'leakcheck', 'leakcheck_source.py'))
S = importlib.util.module_from_spec(spec)
sys.modules['leakcheck'] = S
spec.loader.exec_module(S)
C = S.C
C.IS_KAGGLE = False
rng = np.random.default_rng(0)
FAIL = []


def check(ok, msg):
    print(('PASS ' if ok else 'FAIL ') + msg)
    if not ok:
        FAIL.append(msg)


def field(kind, n_t):
    d = np.clip(np.sin(2 * np.pi * (np.arange(n_t) % 24 - 6) / 24), 0, None)
    base = {'cpm25': lambda: rng.lognormal(3.5, 0.5, (n_t, H, W)),
            'q2': lambda: 0.01 + 0.002 * rng.random((n_t, H, W)),
            't2': lambda: 295 + 8 * d[:, None, None] + rng.normal(0, 1, (n_t, H, W)),
            'u10': lambda: rng.normal(0, 3, (n_t, H, W)),
            'v10': lambda: rng.normal(0, 3, (n_t, H, W)),
            'pblh': lambda: 200 + 1000 * d[:, None, None] + 50 * rng.random((n_t, H, W)),
            'psfc': lambda: 1e5 + 100 * rng.normal(0, 1, (n_t, H, W)),
            'swdown': lambda: 800 * d[:, None, None] * (0.9 + 0.1 * rng.random((n_t, H, W))),
            'rain': lambda: rng.exponential(0.1, (n_t, H, W))}[kind]
    return base().astype(np.float32)


data = os.path.join(root, 'data')
for m in C.MONTHS:
    os.makedirs(os.path.join(data, 'raw', m))
    for f in C.FEATS:
        np.save(os.path.join(data, 'raw', m, f'{f}.npy'), field(f, T))
ll = np.stack(np.meshgrid(np.linspace(8, 37, H), np.linspace(68, 97, W), indexing='ij'), -1)
np.save(os.path.join(data, 'raw', 'lat_long.npy'), ll.astype(np.float32))

inp = os.path.join(root, 'inputs')
dirs = {k: os.path.join(inp, k) for k in ('v4', 'ck', 'reg')}
for d in dirs.values():
    os.makedirs(d)
sig0 = (1 + rng.random((H, W))).astype(np.float32)
orig = {}
for m in C.MONTHS:
    orig[m] = (rng.random((T, H, W)) < 0.03).astype(np.uint8)
    np.savez_compressed(os.path.join(dirs['v4'], f'ep_mask_{m}.npz'), mask=orig[m], sigma=sig0)
C.DATA_ROOT, C.RAW = data, os.path.join(data, 'raw')
C.V4_DIR, C.WORKERS, C.STL_PROCS = dirs['v4'], 0, 1
C.WORK = os.path.join(root, 'build')
os.makedirs(C.WORK)
stats = S.build_stats()
os.replace(os.path.join(C.WORK, 'stats.npz'), os.path.join(dirs['v4'], 'stats.npz'))
months, static = S.load_months(stats)
val = S.PM25Windows(months, static, stats, 'val')

ens = {f: 0 for f in S.FAMS}
for bb, s in S.runs_needed():
    torch.manual_seed(s)
    model = S.BACKBONES[bb]()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.01 * torch.randn_like(p))
    score = S.evaluate(model, torch.utils.data.DataLoader(val, batch_size=4))['score']
    n = f's{s}_phaseA_best.pt' if bb == 'afnov4' and s in (42, 1337) else f'{bb}_s{s}_phaseA_best.pt'
    torch.save({'model': model.state_dict(), 'metrics': {'score': score}, 'epoch': 1}, os.path.join(dirs['ck'], n))
    if bb in S.FAMS:
        p, tg, mk = S.val_arrays(model, val)
        ens[bb] = ens[bb] + p / 5
mon = np.array([mi for mi, _ in val.samples])
ref = {}
for f in S.FAMS:
    _, lomo, _ = S.calibrated(ens[f], tg, mk, mon, len(C.MONTHS))
    ref[f'{f}_5seed'] = S.terms_of(S.wh_terms(ens[f], tg, mk))
    ref[f'{f}_5seed_cal_lomo'] = S.terms_of(S.wh_terms(lomo, tg, mk))
json.dump(dict(models=ref), open(os.path.join(dirs['reg'], 'regression_metrics.json'), 'w'))
del months, val

S.INPUT_ROOT = os.path.join(root, 'empty')
os.makedirs(S.INPUT_ROOT)
try:
    S.leakcheck()
    stopped = False
except RuntimeError:
    stopped = True
check(stopped, 'pre-check stops when inputs are missing')

S.INPUT_ROOT, S.N_BOOT = inp, 20
C.WORK = os.path.join(root, 'run1')
os.makedirs(C.WORK)
S.leakcheck()
r = json.load(open(os.path.join(C.WORK, 'leakcheck.json')))
check(r['all_checks_pass'], f'run 1: all built-in checks pass: {[k for k, v in r["checks"].items() if not v]}')
check(len(r['models']) == 17 and all(np.isfinite(m['new']) for m in r['models'].values()), 'run 1: 17 models, finite clean scores')
check(all(os.path.exists(os.path.join(C.WORK, f'ep_mask_clean_{m}.npz')) for m in C.MONTHS), 'run 1: clean STL saved per month')
vb = S.month_val_start(T)
d = np.load(os.path.join(C.WORK, f'ep_mask_clean_{C.MONTHS[0]}.npz'))
check(d['mask_tr'].shape == (vb, H, W) and d['mask_va'].shape == (T - vb, H, W) and d['sigma_tr'].shape == (H, W),
      'run 1: STL shapes are [:vb] and [vb:]')

C.WORK = os.path.join(root, 'run2')
os.makedirs(C.WORK)
for m in C.MONTHS:
    np.savez_compressed(os.path.join(C.WORK, f'ep_mask_clean_{m}.npz'), mask_tr=orig[m][:vb], sigma_tr=sig0, mask_va=orig[m][vb:])
S.leakcheck()
r = json.load(open(os.path.join(C.WORK, 'leakcheck.json')))
check(r['all_checks_pass'], 'run 2: all built-in checks pass')
check(all(m['diff'] == 0 and m['old_valmask'] == m['old'] and m['new_valmask'] == m['new'] for m in r['models'].values()),
      'run 2: identical STL gives zero change, and the val-only masks index the same pixels as the originals')
check(all(v['train_all']['cells_changed'] == 0 and v['val']['cells_changed'] == 0 for v in r['stl'].values())
      and r['spread_channel']['max_abs_diff'] == 0, 'run 2: zero mask and channel change')
check(r['gap_old'] == r['gap_new'] and r['summary']['ranking_unchanged'], 'run 2: gap and ranking unchanged')
print('=' * 70)
print('DRY RUN PASSED' if not FAIL else f'{len(FAIL)} CHECK(S) FAILED: {FAIL}')
sys.exit(1 if FAIL else 0)

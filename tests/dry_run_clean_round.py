"""Dry run of the leak-free re-analysis notebook (kaggle/clean_round/clean_round_source.py) on small
synthetic data (CPU), with fake checkpoints for the 17 models scored with clean STL inputs.
Checks that every stage runs, that each stage's checks pass against this run's own outputs,
and that the clean masks and spread channel are the ones used. No competition data.

Usage: python build_clean_round.py && python dry_run_clean_round.py
"""
import os, sys, json, tempfile, importlib.util
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', 'notebooks', 'kaggle', 'clean_round', 'clean_round_source.py')
T, NT, H, W = 160, 3, 140, 124
root = tempfile.mkdtemp()
os.chdir(root)
spec = importlib.util.spec_from_file_location('clean_round', SRC)
S = importlib.util.module_from_spec(spec)
sys.modules['clean_round'] = S
spec.loader.exec_module(S)
C = S.C
C.IS_KAGGLE = False
rng = np.random.default_rng(0)
FAIL = []


def check(ok, msg):
    print(('PASS ' if ok else 'FAIL ') + msg)
    if not ok:
        FAIL.append(msg)


def field(kind, n_t, h0=0):
    d = np.clip(np.sin(2 * np.pi * ((h0 + np.arange(n_t)) % 24 - 6) / 24), 0, None)[:, None, None]
    return {'cpm25': lambda: rng.lognormal(3.5, 0.5, (n_t, H, W)), 'q2': lambda: 0.01 + 0.002 * rng.random((n_t, H, W)),
            't2': lambda: 295 + 8 * d + rng.normal(0, 1, (n_t, H, W)), 'u10': lambda: rng.normal(0, 3, (n_t, H, W)),
            'v10': lambda: rng.normal(0, 3, (n_t, H, W)), 'pblh': lambda: 200 + 1000 * d + 50 * rng.random((n_t, H, W)),
            'psfc': lambda: 1e5 + 100 * rng.normal(0, 1, (n_t, H, W)),
            'swdown': lambda: 800 * d * (0.9 + 0.1 * rng.random((n_t, H, W))),
            'rain': lambda: rng.exponential(0.1, (n_t, H, W))}[kind]().astype(np.float32)


data = os.path.join(root, 'data')
for m in C.MONTHS:
    os.makedirs(os.path.join(data, 'raw', m))
    for f in C.FEATS:
        np.save(os.path.join(data, 'raw', m, f'{f}.npy'), field(f, T))
os.makedirs(os.path.join(data, 'test_in'))
for f in C.FEATS:
    np.save(os.path.join(data, 'test_in', f'{f}.npy'), np.stack([field(f, C.T_IN, h0=5 * i) for i in range(NT)]))
ll = np.stack(np.meshgrid(np.linspace(8, 37, H), np.linspace(68, 97, W), indexing='ij'), -1)
np.save(os.path.join(data, 'raw', 'lat_long.npy'), ll.astype(np.float32))

inp = os.path.join(root, 'inputs')
v4, lf = os.path.join(inp, 'v4'), os.path.join(inp, 'code4cleanair-leak-free')
os.makedirs(v4)
os.makedirs(lf)
vb = S.month_val_start(T)
C.DATA_ROOT, C.RAW, C.TEST = data, os.path.join(data, 'raw'), os.path.join(data, 'test_in')
C.V4_DIR, C.N_TEST, C.WORKERS = v4, NT, 0
C.WORK = os.path.join(root, 'work')
os.makedirs(C.WORK)
official = {}
for m in C.MONTHS:
    official[m] = (rng.random((T, H, W)) < 0.03).astype(np.uint8)
    np.savez_compressed(os.path.join(v4, f'ep_mask_{m}.npz'), mask=official[m], sigma=np.ones((H, W), np.float32))
    np.savez_compressed(os.path.join(C.WORK, f'ep_mask_clean_{m}.npz'), mask_tr=np.zeros((vb, H, W), np.uint8),
                        sigma_tr=(1 + rng.random((H, W))).astype(np.float32), mask_va=np.zeros((T - vb, H, W), np.uint8))
stats = S.build_stats()
os.replace(os.path.join(C.WORK, 'stats.npz'), os.path.join(v4, 'stats.npz'))
check(C.CLEAN_STL, 'the notebook sets CLEAN_STL')
months, static = S.load_months(stats)
check(all(months[k]['mask'][:vb].sum() == 0 and np.array_equal(months[k]['mask'][vb:], official[k][vb:]) for k in C.MONTHS),
      'training masks come from the clean file, validation keeps the official masks')
val = S.PM25Windows(months, static, stats, 'val')
for bb, s in S.runs_needed():
    torch.manual_seed(s)
    model = S.BACKBONES[bb]()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.01 * torch.randn_like(p))
    score = S.evaluate(model, torch.utils.data.DataLoader(val, batch_size=4))['score']
    torch.save({'model': model.state_dict(), 'metrics': {'score': score}, 'epoch': 1},
               os.path.join(lf, f'{bb}_s{s}_phaseA_best.pt'))
del months, val
S.INPUT_ROOT, S.N_BOOT, S.PERSIST_REF = inp, 20, None
S.clean_round()
r = json.load(open(os.path.join(C.WORK, 'clean_round.json')))
check(all(r['outputs_all_checks_pass'].values()), f'every stage passes its checks: {r["outputs_all_checks_pass"]}')
A = json.load(open(os.path.join(C.WORK, 'analysis.json')))
R = json.load(open(os.path.join(C.WORK, 'regression_metrics.json')))
check(abs(A['ensemble_val']['resgru']['score'] - R['models']['resgru_5seed']['score']) < 1e-4, 'analysis and regression agree')
check(not any('final round' in k for k in R['checks']), 'no comparison with the old final round in clean mode')
check(all(os.path.exists(os.path.join(C.WORK, f)) for f in ('preds_resgru_5seed.npy', 'preds_resgru_5seed_cal.npy',
                                                         'preds_afnov4_5seed.npy', 'maps.npz', 'preds_ridge.npy')),
      'test predictions and maps written')
print('=' * 70)
print('DRY RUN PASSED' if not FAIL else f'{len(FAIL)} CHECK(S) FAILED: {FAIL}')
sys.exit(1 if FAIL else 0)

"""Dry run of the real-data training stage (kaggle/realdata_train/realdata_train.py) on small synthetic data (CPU):
12 months of 64 hours, per-month STL replaced by synthetic masks, fake checkpoints for the fine-tune start and for
the study network, one epoch per variant. Checks every code path and the no-leak properties, not real numbers.

Usage: python build_real.py && python dry_run_realtrain.py [path to realdata_train.py]
"""
import os, sys, json, tempfile, importlib.util
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'notebooks', 'kaggle', 'realdata_train', 'realdata_train.py')
T, H, W = 64, 140, 124
root = tempfile.mkdtemp()
os.chdir(root)
spec = importlib.util.spec_from_file_location('realtrain', SRC)
S = importlib.util.module_from_spec(spec)
sys.modules['realtrain'] = S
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
    d = np.clip(np.sin(2 * np.pi * (np.arange(n_t) % 24 - 6) / 24), 0, None)[:, None, None]
    return {'cpm25': lambda: rng.lognormal(3.5, 0.5, (n_t, H, W)), 'q2': lambda: 0.01 + 0.002 * rng.random((n_t, H, W)),
            't2': lambda: 295 + 8 * d + rng.normal(0, 1, (n_t, H, W)), 'u10': lambda: rng.normal(0, 3, (n_t, H, W)),
            'v10': lambda: rng.normal(0, 3, (n_t, H, W)), 'pblh': lambda: 200 + 1000 * d + 50 * rng.random((n_t, H, W)),
            'psfc': lambda: 1e5 + 100 * rng.normal(0, 1, (n_t, H, W)),
            'swdown': lambda: 800 * d * (0.9 + 0.1 * rng.random((n_t, H, W))),
            'rain': lambda: rng.exponential(0.1, (n_t, H, W))}[kind]().astype(np.float32)


raw = os.path.join(root, 'in', 'raw')
masks = os.path.join(root, 'in', 'masks')
os.makedirs(masks)
for m in S.RT:
    os.makedirs(os.path.join(raw, m))
    for f in C.FEATS:
        np.save(os.path.join(raw, m, f'{f}.npy'), field(f, T))
    np.savez_compressed(os.path.join(masks, f'ep_mask_{m}.npz'), mask=(rng.random((T, H, W)) < 0.03).astype(np.uint8),
                        sigma=(1 + rng.random((H, W))).astype(np.float32))
ll = np.stack(np.meshgrid(np.linspace(8, 37, H), np.linspace(68, 97, W), indexing='ij'), -1)
np.save(os.path.join(raw, 'lat_long.npy'), ll.astype(np.float32))
C.RAW, C.MASKDIR, C.WORKERS = raw, masks, 0
C.WORK = os.path.join(root, 'work')
os.makedirs(C.WORK)

# fake starting checkpoint and a fake study-network folder (its own stats and static inputs)
torch.manual_seed(0)
init = os.path.join(root, 'init.pt')
torch.save({'model': S.BACKBONES['resgru']().state_dict()}, init)
old = os.path.join(root, 'old')
os.makedirs(old)
st = S.rt_stats()
os.replace(os.path.join(C.WORK, 'stats_real.npz'), os.path.join(old, 'stats.npz'))
for m in ('APRIL_16', 'JULY_16', 'OCT_16', 'DEC_16'):
    np.savez_compressed(os.path.join(old, f'ep_mask_clean_{m}.npz'), sigma_tr=(1 + rng.random((H, W))).astype(np.float32),
                        mask_tr=np.zeros((4, 1, 1), np.uint8))
torch.save({'model': S.BACKBONES['resgru']().state_dict()}, os.path.join(old, 'resgru_s42_phaseA_best.pt'))
C.MAX_HOURS = 3.0

# no-leak properties of the datasets
stats = S.rt_stats()
months, sig = S.rt_load(stats)
static = S.build_static(stats, np.mean(sig, axis=0))
tr, va, te = (S.RealWindows(months, static, stats, r) for r in ('train', 'val', 'test'))
check(len(sig) == 9, 'the spread channel uses the 9 training months only')
check(all(S.role_of(k) == 'train' for k, _ in tr.samples) and all(S.role_of(k) == 'val' for k, _ in va.samples)
      and all(S.role_of(k) == 'test' for k, _ in te.samples), 'every window comes from a month of its own role')
check(max(s + C.WIN for k, s in tr.samples if k == 'AUG_26') == T - C.GAP, 'the last training windows end 12 hours before validation')
check(max(s + C.WIN for k, s in va.samples if k == 'OCT_26') == T - C.GAP, 'the last validation windows end 12 hours before the test')
x = tr[0][0].numpy()
check(np.isfinite(x).all() and x.shape == (20, 10, H, W), 'input windows are finite with 20 channels')
check(np.array_equal(x[16:20], static[:, None].repeat(10, 1)), 'static channels are the training-month maps')
ang = lambda a: float(np.arctan2(a[13, 0, 0, 0], a[14, 0, 0, 0])) % (2 * np.pi)
check(all(abs(ang(d[i][0].numpy()) - 2 * np.pi * (d.samples[i][1] % 24) / 24) < 1e-3
          for d, i in ((tr, 0), (tr, 5), (va, 3), (te, 7))), 'hour channels equal the true hour of every split')
mean_train = np.mean([np.log1p(np.load(os.path.join(raw, m, 'cpm25.npy'))).mean() for m in S.RT[:9]])
check(abs(float(stats['mean'][0].mean()) - mean_train) < 1e-3, 'normalization means equal the training-month average')
del months, tr, va, te
S.R['TEST_STRIDE'] = 4
res = S.real_run(variants=('finetune', 'scratch'), seed=42, epochs_ft=1, epochs_sc=1, init_ckpt=init, old_model_dir=old)
M = res['models']
check(set(M) == {'persistence', 'finetune', 'scratch', 'study_network_no_retraining'}, f'all four models reported: {sorted(M)}')
for k in ('finetune', 'scratch'):
    check(all(np.isfinite(M[k][s]['score']) for s in ('val', 'test', 'val_calibrated', 'test_calibrated')) and len(M[k]['scales']) == 16
          and set(M[k]['cells_test']) == {'lead6', 'lead12', 'lead16'}, f'{k}: scores, 16 factors and the cell report are present')
check(M['persistence']['val']['score'] > 0 and np.isfinite(M['study_network_no_retraining']['test']['score']), 'persistence and the study network are scored')
check(os.path.exists(os.path.join(C.WORK, 'real_results.json')), 'real_results.json written')
print('=' * 70)
print('DRY RUN PASSED' if not FAIL else f'{len(FAIL)} CHECK(S) FAILED: {FAIL}')
sys.exit(1 if FAIL else 0)

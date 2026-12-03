"""Dry run of the station evaluation (notebooks/kaggle/station_eval/station_eval.py) on small synthetic data (CPU)."""
import os, sys, json, tempfile, importlib.util
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', 'notebooks', 'kaggle', 'station_eval', 'station_eval.py')
T, H, W = 64, 140, 124
root = tempfile.mkdtemp(); os.chdir(root)
spec = importlib.util.spec_from_file_location('station_eval', SRC)
S = importlib.util.module_from_spec(spec); sys.modules['station_eval'] = S; spec.loader.exec_module(S)
C = S.C; C.IS_KAGGLE = False
rng = np.random.default_rng(0)
d = np.clip(np.sin(2 * np.pi * (np.arange(T) % 24 - 6) / 24), 0, None)[:, None, None]
gen = {'cpm25': lambda: rng.lognormal(3.5, 0.5, (T, H, W)), 'q2': lambda: 0.01 + 0.002 * rng.random((T, H, W)), 't2': lambda: 295 + 8 * d + rng.normal(0, 1, (T, H, W)),
       'u10': lambda: rng.normal(0, 3, (T, H, W)), 'v10': lambda: rng.normal(0, 3, (T, H, W)), 'pblh': lambda: 200 + 1000 * d + 50 * rng.random((T, H, W)),
       'psfc': lambda: 1e5 + 100 * rng.normal(0, 1, (T, H, W)), 'swdown': lambda: 800 * d * (0.9 + 0.1 * rng.random((T, H, W))), 'rain': lambda: rng.exponential(0.1, (T, H, W))}
raw, masks = os.path.join(root, 'in', 'raw'), os.path.join(root, 'in', 'masks'); os.makedirs(masks)
for m in S.RT:
    os.makedirs(os.path.join(raw, m))
    for f in C.FEATS:
        np.save(os.path.join(raw, m, f'{f}.npy'), gen[f]().astype(np.float32))
    np.savez_compressed(os.path.join(masks, f'ep_mask_{m}.npz'), mask=(rng.random((T, H, W)) < 0.03).astype(np.uint8), sigma=(1 + rng.random((H, W))).astype(np.float32))
ll = np.stack(np.meshgrid(np.linspace(8, 37, H), np.linspace(68, 97, W), indexing='ij'), -1)
np.save(os.path.join(raw, 'lat_long.npy'), ll.astype(np.float32))
C.RAW, C.MASKDIR, C.WORKERS, C.WORK = raw, masks, 0, os.path.join(root, 'work'); os.makedirs(C.WORK, exist_ok=True)
torch.manual_seed(0)
ck = os.path.join(root, 'ck.pt'); torch.save({'model': S.BACKBONES['resgru']().state_dict()}, ck)
with open(os.path.join(root, 'st.jsonl'), 'w') as f:
    for i in range(6):
        h = [k for k in range(T) if rng.random() < 0.9]
        f.write(json.dumps(dict(location=i, sensor=i, name=f's{i}', lat=float(rng.uniform(10, 35)), lon=float(rng.uniform(70, 95)), monitor=True, provider='x',
                                hours=h, values=[float(rng.uniform(5, 200)) for _ in h])) + '\n')
    f.write(json.dumps(dict(location=99, sensor=99, name='sparse', lat=20.0, lon=80.0, monitor=True, provider='x', hours=[1, 2], values=[10.0, 11.0])) + '\n')
S.R['TEST_STRIDE'] = 4
res = S.station_eval(os.path.join(root, 'st.jsonl'), ck, os.path.join(root, 'out'))
ok = res['n_stations'] == 6 and 'all' in res['groups'] and all(np.isfinite(res['groups']['all']['pooled'][k]['rmse']) for k in ('model', 'cams_at_target', 'persistence'))
ok = ok and os.path.exists(os.path.join(root, 'out', 'station_table.csv')) and os.path.exists(os.path.join(root, 'out', 'station_pairs.npz'))
print('DRY RUN PASSED' if ok else 'DRY RUN FAILED', res['n_stations'], res['groups']['all']['pooled']['model'])
sys.exit(0 if ok else 1)

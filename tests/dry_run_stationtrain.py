"""Dry run of the station post-training kernel (notebooks/kaggle/station_train/station_train.py) on small synthetic
data (CPU): 12 months of 40 hours, synthetic station files for the 361 live stations (with stuck runs and spikes),
a fake live checkpoint, one epoch per lambda. Checks the code paths, the no-look-ahead and held-out properties,
and that the widened network starts from the live network's forecast. Not real numbers.

Usage: python scripts/build_station_train.py && python tests/dry_run_stationtrain.py
"""
import os, sys, json, shutil, tempfile, importlib.util
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, '..')
SRC = os.path.join(REPO, 'notebooks', 'kaggle', 'station_train', 'station_train.py')
T, H, W = 40, 140, 124
root = tempfile.mkdtemp()
os.chdir(root)
spec = importlib.util.spec_from_file_location('stationtrain', SRC)
S = importlib.util.module_from_spec(spec)
sys.modules['stationtrain'] = S
spec.loader.exec_module(S)
C = S.C
C.IS_KAGGLE = False
rng = np.random.default_rng(0)
FAIL = []


def check(ok, msg):
    print(('PASS ' if ok else 'FAIL ') + msg, flush=True)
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
sdir = os.path.join(root, 'in', 'stations')
os.makedirs(masks); os.makedirs(sdir)
lat = np.linspace(6.5, 38.5, H)
lon = np.linspace(66.5, 100.0, W)
ll = np.stack(np.meshgrid(lat, lon, indexing='ij'), -1).astype(np.float32)
stl = json.load(open(os.path.join(REPO, 'live', 'stations.json')))
json.dump(stl, open(os.path.join(sdir, 'stations.json'), 'w'))
shutil.copy(os.path.join(REPO, 'live', 'station_correction.json'), sdir)
for m in S.RT:
    os.makedirs(os.path.join(raw, m))
    for f in C.FEATS:
        np.save(os.path.join(raw, m, f'{f}.npy'), field(f, T))
    np.savez_compressed(os.path.join(masks, f'ep_mask_{m}.npz'), mask=(rng.random((T, H, W)) < 0.03).astype(np.uint8),
                        sigma=(1 + rng.random((H, W))).astype(np.float32))
    cp = np.load(os.path.join(raw, m, 'cpm25.npy'))
    with open(os.path.join(sdir, S.ST_FILES[m]), 'w') as fh:
        for j, s in enumerate(stl):
            i = np.unravel_index(np.argmin((ll[..., 0] - s['lat']) ** 2 + (ll[..., 1] - s['lon']) ** 2), (H, W))
            v = cp[:, i[0], i[1]] * np.exp(0.3 + 0.3 * rng.normal(size=T))
            if j == 0:
                v[5:12] = 77.0
            if j == 1:
                v[20] = 5000.0
            hrs = [h for h in range(-1, T) if rng.random() > 0.1]
            fh.write(json.dumps(dict(location=s['location'], sensor=s['sensor'], name=s['name'], lat=s['lat'], lon=s['lon'],
                                     provider=s['provider'], hours=hrs, values=[float(v[h]) if h >= 0 else 50.0 for h in hrs])) + '\n')
np.save(os.path.join(raw, 'lat_long.npy'), ll)
C.RAW, C.MASKDIR, C.WORKERS = raw, masks, 0
C.WORK = os.path.join(root, 'work')
os.makedirs(C.WORK, exist_ok=True)
torch.manual_seed(0)
init = os.path.join(root, 'init.pt')
base_sd = S.ResGRUUNet(20).state_dict()
for k in base_sd:
    if k.startswith('head.3'):
        base_sd[k] = 0.01 * torch.randn_like(base_sd[k])
torch.save({'model': base_sd}, init)

v = S.qc_series(np.array([10, 77, 77, 77, 77, 77, 77, 20, 30, 900, 25, 0.5, 40], np.float32))
check(np.isnan(v[1:7]).all() and np.isnan(v[9]) and np.isnan(v[11]) and np.isfinite(v[[0, 7, 8, 10, 12]]).all(),
      'QC drops a stuck run of 6, a spike and values below 1')

stats = S.rt_stats()
months, sig = S.rt_load(stats)
static = S.build_static(stats, np.mean(sig, axis=0))
SD = S.st_load([sdir], os.path.join(sdir, 'stations.json'), stats, months)
check(SD['A'].sum() > 0 and SD['V'].sum() > 0 and SD['T'].sum() > 0, 'three station groups')
cells = lambda g: {(a, b) for a, b in zip(SD['ri'][SD[g]], SD['ci'][SD[g]])}
check(not (cells('A') & cells('T')) and not (cells('A') & cells('V')) and not (cells('V') & cells('T')), 'no grid cell is in two groups')
va = S.StationWindows(months, static, stats, 'val', SD)
k, s = va.samples[3]
gs = SD['offs'][k] + s
x0 = va[3][0].numpy()
cut = gs + C.T_IN - 1 - S.ST['LAG']
keep = SD['err'].copy()
SD['err'][cut + 1:] = rng.normal(size=SD['err'][cut + 1:].shape)
check(np.array_equal(va[3][0].numpy(), x0), 'readings after the cut-off do not change the input')
SD['err'][:] = keep
SD['err'][:, SD['T'] | SD['V']] = 5.0
check(np.array_equal(va[3][0].numpy(), x0), 'V and T stations never enter the input')
SD['err'][:] = keep
check(np.abs(x0[20:22, C.T_IN - S.ST['LAG']:]).max() == 0 and np.abs(x0[20:22, :C.T_IN - S.ST['LAG']]).max() > 0,
      'hourly station channels are empty in the last lag input hours and filled before')
tr = S.StationWindows(months, static, stats, 'train', SD)
xb = tr[0]
check(xb[0].shape == (23, C.T_IN, H, W) and xb[5].shape == (C.T_OUT, len(SD['A'])), 'item shapes')
check(float(xb[6][:, ~SD['A']].abs().sum()) == 0, 'the training loss uses A stations only')
base = S.ResGRUUNet(20)
base.load_state_dict(base_sd)
wide = S.ResGRUUNet(23)
wide.load_state_dict(S.widen(base_sd))
base.eval(); wide.eval()
with torch.no_grad():
    a = base(xb[0][None, :20], xb[3][None])
    b = wide(xb[0][None], xb[3][None])
check(torch.allclose(a, b, atol=1e-5), 'the widened network starts with the live network forecast')

S.ST['EPOCHS'] = 1
res = S.station_run([sdir], os.path.join(sdir, 'stations.json'), init, os.path.join(sdir, 'station_correction.json'))
check('rule_passed' in res and set(res['test']) == {'lag3', 'lag6'}, 'the run writes the test results and the rule')
check(os.path.exists(os.path.join(C.WORK, res['chosen'] + '_best.pt')), 'the chosen checkpoint exists')
print(json.dumps(res['test']['lag3']['groups']['T'], indent=0)[:800])
print('FAILED:', FAIL if FAIL else 'none')
sys.exit(1 if FAIL else 0)

# %% [markdown]
# # Code4CleanAir - controlled backbone study: {{TITLE}}
#
# {{SUMMARY}}
#
# **Why this notebook exists.** The earlier model families (ConvLSTM, FMG-WACLU,
# ResGRU-UNet, patch AFNO, AFNO V4) were built at different times with
# different pipelines: split, episode masks, input channels, loss and
# post-processing all changed along the way. Their leaderboard scores therefore
# mix architecture with pipeline. This study trains each network inside one
# fixed pipeline (the AFNO V4 pipeline), so the only difference between
# notebooks is the network.
#
# **Protocol (identical in every notebook of the study)**
#
# | item | setting |
# |---|---|
# | inputs | V4's 20 channels: 9 met + wind speed + ventilation + advection + PM tendency + hour sin/cos + diurnal anomaly + 4 static |
# | split | tail 18% of each month is validation, 12 h gap before it |
# | episode masks | official robust STL masks, reused from the V4 run |
# | validation | the same 214 windows, exact competition metric, equal weights |
# | output | log1p(last frame) + predicted change, final layer zero-initialized |
# | training | V4 phase A: composite loss, horizon weights 0.7 -> 1.3, episode weight 6, AdamW 2.5e-4, one-cycle, 16 epochs, effective batch 4, EMA 0.999, AMP, grad clip 1.0 |
# | selection | best epoch by validation score |
# | seed | 42, one run |
# | post-processing | none (no calibration, ensemble, TTA or blend) |
#
# **Reference (not retrained):** AFNO V4 seed 42 phase A best, val 0.9110,
# private 0.8762 without calibration. Persistence: val 0.8515.
#
# **Decision rule (fixed before training):** AFNO V4 is called better than
# this network only if its val score is higher by more than 0.003 and its
# private score is also higher. A val gap of 0.003 or less is a tie.
#
# **Safety:** the run stops early if no usable GPU is present, if the data or
# the V4 output is missing, or if re-evaluating the V4 checkpoint does not
# reproduce its logged val score (0.9110 +/- 0.002). Checkpoints are saved
# every epoch, `train_log.csv` gets one row per epoch, and `preds.npy` plus
# `summary.json` are written at the end.
#
# {{MODEL_NOTES}}

# %%
import os, gc, math, time, json, shutil, traceback
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from collections import defaultdict
import multiprocessing as mp

try:
    MP_CTX = mp.get_context('fork')
except ValueError:
    MP_CTX = mp.get_context()

T0_GLOBAL = time.time()
BACKBONE = 'resgru'   # convlstm | fmgwaclu | resgru | patchafno
SEED = 42             # 42 in round one; 1337 in the final round


def find_dir(root, must, depth=6):
    """First directory under root that contains every relative path in must."""
    if not os.path.isdir(root):
        return None
    base = root.rstrip(os.sep).count(os.sep)
    for dp, dn, _ in os.walk(root):
        if all(os.path.exists(os.path.join(dp, m)) for m in must):
            return dp
        if dp.count(os.sep) - base >= depth:
            dn[:] = []
    return None


class C:
    IS_KAGGLE = os.path.exists('/kaggle/input')
    DATA_ROOT = ((find_dir('/kaggle/input', ['raw/APRIL_16/cpm25.npy', 'test_in/cpm25.npy']) or '')
                 if IS_KAGGLE else 'Dataset')
    # V4 run output, attached as a notebook source: masks, stats, seed-42 checkpoint
    V4_DIR = (find_dir('/kaggle/input', ['ep_mask_APRIL_16.npz', 'stats.npz', 's42_phaseA_best.pt'])
              if IS_KAGGLE else None)
    # this notebook's own earlier output, if attached, to resume an interrupted run
    RESUME_DIR = (find_dir('/kaggle/input', [f'{BACKBONE}_s{SEED}_phaseA_last.pt'])
                  if IS_KAGGLE else None)
    WORK = '/kaggle/working' if IS_KAGGLE else './work'

    RAW = os.path.join(DATA_ROOT, 'raw')
    TEST = os.path.join(DATA_ROOT, 'test_in')

    MONTHS = ['APRIL_16', 'JULY_16', 'OCT_16', 'DEC_16']
    FEATS = ['cpm25', 'q2', 't2', 'u10', 'v10', 'pblh', 'psfc', 'swdown', 'rain']
    LOG_FEATS = {'cpm25', 'rain'}
    N_PRE = 12
    H, W = 140, 124
    T_IN, T_OUT = 10, 16
    WIN = 26
    N_TEST = 218
    C_IN = 20
    U_IDX, V_IDX = 3, 4    # u10, v10 positions in the 20-channel input

    VAL_FRAC = 0.18
    GAP = 12
    VAL_STRIDE = 2
    STL_ROBUST = True
    STL_PROCS = 4
    # leak-free STL inputs (results/leakcheck): spread channel and training masks from training hours only
    CLEAN_STL = False
    CLEAN_DIR = (find_dir('/kaggle/input', ['ep_mask_clean_APRIL_16.npz']) if IS_KAGGLE else None)

    # AFNO V4 network (used for the pipeline check)
    ENC = [64, 128, 256]
    AFNO_BLOCKS = 6
    MID_AFNO_BLOCKS = 1
    POST_AFNO_BLOCKS = 2
    AFNO_HEADS = 8
    MLP_RATIO = 2.0
    DROP = 0.1
    TRANS_LAYERS = 4
    CLIP_IN = 10.0

    # V4 phase A recipe, unchanged
    A_EPOCHS, A_LR, A_BATCH, A_PATIENCE = 16, 2.5e-4, 4, 16
    EP_WT_A = 6.0
    LOSS_A = dict(huber=0.40, gsmape=0.25, esmape=0.15, ecorr=0.20)
    HW_MIN, HW_MAX = 0.7, 1.3
    EMA_DECAY = 0.999
    WD = 1e-4

    SEED = SEED
    WORKERS = 2
    MAX_HOURS = 10.5
    CHECK_TOL = 0.002
    V4_REF = dict(val=0.9110, private=0.8762, epoch=4)


def seed_all(seed=C.SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def art(name):
    for d in (C.WORK, C.RESUME_DIR, C.V4_DIR):
        if d:
            p = os.path.join(d, name)
            if os.path.exists(p):
                return p
    return None


os.makedirs(C.WORK, exist_ok=True)
seed_all()
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def check_gpu():
    """Fail fast instead of silently training on CPU (CAMS v2 lost 12 h that way)."""
    if not torch.cuda.is_available():
        raise RuntimeError('No CUDA GPU. Select the T4 accelerator; CPU training '
                           'cannot finish inside a Kaggle session.')
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    try:
        a = torch.randn(256, 256, device='cuda')
        (a @ a).sum().item()
        nn.Conv2d(4, 4, 3).cuda()(torch.randn(1, 4, 16, 16, device='cuda')).sum().item()
    except Exception as e:
        raise RuntimeError(f'GPU {name} (sm_{cap[0]}{cap[1]}) is not usable with '
                           f'torch {torch.__version__}: {e}')
    mem = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f'GPU: {name}  sm_{cap[0]}{cap[1]}  {mem:.1f} GB  torch {torch.__version__}')
    return name


print('device:', DEVICE, ' backbone:', BACKBONE)

# %% [markdown]
# ## 1. Official episode masks (robust STL, period 24) - reused from the V4 run
#
# The masks are loaded from the attached V4 output, so every model is scored
# on exactly the same episode pixels. The STL code below only runs if a mask
# file is missing.

# %%
_STL_DATA = None

def _stl_init(data_2d):
    global _STL_DATA
    _STL_DATA = data_2d

def _stl_chunk(args):
    from statsmodels.tsa.seasonal import STL
    lo, hi, robust = args
    T = _STL_DATA.shape[0]
    mask = np.zeros((T, hi - lo), dtype=np.uint8)
    sig = np.zeros(hi - lo, dtype=np.float32)
    for j, k in enumerate(range(lo, hi)):
        ts = _STL_DATA[:, k].astype(np.float64)
        res = STL(ts, period=24, robust=robust).fit()
        r = res.resid
        s = np.std(r) + 1e-8
        sig[j] = s
        mask[:, j] = ((r > 3 * s) & (ts > 1)).astype(np.uint8)
    return lo, hi, mask, sig


def episode_masks(month):
    cached = art(f'ep_mask_{month}.npz')
    if cached:
        d = np.load(cached)
        return d['mask'], d['sigma']
    print(f'  WARNING: no cached mask for {month}, computing STL (about 14 min)...')
    data = np.load(os.path.join(C.RAW, month, 'cpm25.npy')).astype(np.float32)
    T = data.shape[0]
    data_2d = data.reshape(T, -1)
    P = data_2d.shape[1]
    step = 512
    jobs = [(lo, min(lo + step, P), C.STL_ROBUST) for lo in range(0, P, step)]
    mask_2d = np.zeros((T, P), dtype=np.uint8)
    sigma = np.zeros(P, dtype=np.float32)
    t0 = time.time()
    with MP_CTX.Pool(C.STL_PROCS, initializer=_stl_init,
                     initargs=(data_2d,)) as pool:
        it = pool.imap_unordered(_stl_chunk, jobs)
        for i in range(len(jobs)):
            lo, hi, m, s = it.next(timeout=600)
            mask_2d[:, lo:hi] = m
            sigma[lo:hi] = s
            if i % 8 == 0:
                print(f'    {month}: {i+1}/{len(jobs)} chunks  {time.time()-t0:.0f}s')
    mask = mask_2d.reshape(T, C.H, C.W)
    sigma = sigma.reshape(C.H, C.W)
    np.savez_compressed(os.path.join(C.WORK, f'ep_mask_{month}.npz'),
                        mask=mask, sigma=sigma)
    print(f'  {month}: episode ratio={mask.mean():.4f}  ({time.time()-t0:.0f}s)')
    return mask, sigma


# %% [markdown]
# ## 2. Normalization stats and physics-derived channels (V4, unchanged)
#
# Per-pixel mean/std over the train region for 12 dynamic channels (9 met +
# wind speed + ventilation log1p(pblh x ws) + advection of log PM2.5), the
# per-pixel hour-of-day climatology, the PM tendency std, and the diurnal
# templates used to estimate the start hour of a window. Loaded from the V4
# output when present.

# %%
def month_val_start(T):
    return T - int(T * C.VAL_FRAC)


def _derived(arrs):
    """ws, vent, adv from raw arrays. Works for (T,H,W) with any T."""
    ws = np.sqrt(arrs['u10'] ** 2 + arrs['v10'] ** 2)
    vent = np.log1p(arrs['pblh'] * ws)
    logc = np.log1p(arrs['cpm25'])
    gy = np.gradient(logc, axis=1)
    gx = np.gradient(logc, axis=2)
    adv = -(arrs['u10'] * gx + arrs['v10'] * gy)
    return ws, vent, adv


def build_stats():
    cached = art('stats.npz')
    if cached:
        d = np.load(cached)
        return {k: d[k] for k in d.files}
    print('computing normalization stats (train region only)...')
    nf = C.N_PRE
    s = np.zeros((nf, C.H, C.W), np.float64)
    sq = np.zeros((nf, C.H, C.W), np.float64)
    n = 0
    clim24 = np.zeros((24, C.H, C.W), np.float64)
    clim_cnt = np.zeros(24)
    dpm_s = np.zeros((C.H, C.W), np.float64)
    dpm_sq = np.zeros((C.H, C.W), np.float64)
    dpm_n = 0
    sw_prof = np.zeros(24); t2_prof = np.zeros(24); cnt = np.zeros(24)
    for month in C.MONTHS:
        arrs = {}
        vb = None
        for f in C.FEATS:
            a = np.load(os.path.join(C.RAW, month, f'{f}.npy')).astype(np.float32)
            if vb is None:
                vb = month_val_start(a.shape[0])
            arrs[f] = a
            x = a[:vb]
            if f in C.LOG_FEATS:
                x = np.log1p(x)
            i = C.FEATS.index(f)
            s[i] += x.sum(0); sq[i] += (x.astype(np.float64) ** 2).sum(0)
        tr = {k: v[:vb] for k, v in arrs.items()}
        ws, vent, adv = _derived(tr)
        for i, x in zip(range(9, 12), (ws, vent, adv)):
            s[i] += x.sum(0); sq[i] += (x.astype(np.float64) ** 2).sum(0)
        n += vb
        logc = np.log1p(tr['cpm25'])
        for h in range(24):
            sel = logc[h::24]
            clim24[h] += sel.sum(0); clim_cnt[h] += sel.shape[0]
        d = np.diff(logc, axis=0)
        dpm_s += d.sum(0); dpm_sq += (d.astype(np.float64) ** 2).sum(0)
        dpm_n += d.shape[0]
        sm = tr['swdown'].mean(axis=(1, 2))
        tm = tr['t2'].mean(axis=(1, 2))
        for i in range(len(sm)):
            h = i % 24
            sw_prof[h] += sm[i]; t2_prof[h] += tm[i]; cnt[h] += 1
        del arrs, tr; gc.collect()
    mean = (s / n).astype(np.float32)
    std = np.sqrt(np.maximum(sq / n - (s / n) ** 2, 1e-12)).astype(np.float32)
    med = np.median(std.reshape(nf, -1), axis=1)
    std = np.maximum(std, 0.1 * med[:, None, None])
    dpm_std = np.sqrt(np.maximum(dpm_sq / dpm_n - (dpm_s / dpm_n) ** 2,
                                 1e-12)).astype(np.float32)
    dpm_std = np.maximum(dpm_std, 0.1 * np.median(dpm_std))
    out = dict(mean=mean, std=std,
               clim24=(clim24 / clim_cnt[:, None, None]).astype(np.float32),
               dpm_std=dpm_std,
               sw_prof=(sw_prof / cnt).astype(np.float32),
               t2_prof=(t2_prof / cnt).astype(np.float32))
    ll = np.load(os.path.join(C.RAW, 'lat_long.npy')).astype(np.float32)
    out['lat'] = ll[..., 0]; out['lon'] = ll[..., 1]
    np.savez(os.path.join(C.WORK, 'stats.npz'), **out)
    return out


def normalize_feats(arrs, stats):
    """arrs: dict feat -> (T,H,W) raw. Returns (T, 12, H, W) float16."""
    T = arrs['cpm25'].shape[0]
    cl = C.CLIP_IN
    out = np.empty((T, C.N_PRE, C.H, C.W), np.float16)
    for i, f in enumerate(C.FEATS):
        x = arrs[f]
        if f in C.LOG_FEATS:
            x = np.log1p(x)
        z = (x - stats['mean'][i]) / stats['std'][i]
        out[:, i] = np.clip(z, -cl, cl).astype(np.float16)
    for i, x in zip(range(9, 12), _derived(arrs)):
        z = (x - stats['mean'][i]) / stats['std'][i]
        out[:, i] = np.clip(z, -cl, cl).astype(np.float16)
    return out


def build_static(stats, sigma_mean):
    lat, lon = stats['lat'], stats['lon']
    latn = (lat - lat.min()) / (lat.max() - lat.min()) * 2 - 1
    lonn = (lon - lon.min()) / (lon.max() - lon.min()) * 2 - 1
    clim = stats['mean'][0]
    climn = (clim - clim.mean()) / (clim.std() + 1e-6)
    sig = np.log1p(sigma_mean)
    sign = (sig - sig.mean()) / (sig.std() + 1e-6)
    return np.stack([latn, lonn, climn, sign]).astype(np.float32)


def load_months(stats):
    months = {}
    sigmas = []
    for month in C.MONTHS:
        mask, sigma = episode_masks(month)
        if C.CLEAN_STL:
            cl = np.load(os.path.join(C.CLEAN_DIR or C.WORK, f'ep_mask_clean_{month}.npz'))
            vb = month_val_start(mask.shape[0])
            assert cl['mask_tr'].shape[0] == vb
            mask = np.concatenate([cl['mask_tr'], mask[vb:]])
            sigma = cl['sigma_tr']
        sigmas.append(sigma)
        arrs = {f: np.load(os.path.join(C.RAW, month, f'{f}.npy')).astype(np.float32)
                for f in C.FEATS}
        months[month] = dict(
            feats=normalize_feats(arrs, stats),
            raw=arrs['cpm25'],
            log=np.log1p(arrs['cpm25']),
            mask=mask,
            T=arrs['cpm25'].shape[0],
            sw_mean=arrs['swdown'].mean(axis=(1, 2)),
            t2_mean=arrs['t2'].mean(axis=(1, 2)),
        )
        del arrs; gc.collect()
        print(f'  {month}: T={months[month]["T"]}  ep_ratio={mask.mean():.4f}')
    static = build_static(stats, np.mean(sigmas, axis=0))
    return months, static


# %% [markdown]
# ## 3. Datasets - leak-free split, window-local channels (V4, unchanged)
#
# Train windows end 12 h before the validation block of each month.
# Validation windows use the estimated start hour, exactly as the test
# windows do, so validation sees the same hour-feature noise as the test.

# %%
def hour_channels(start_hour):
    h = (start_hour + np.arange(C.T_IN)) % 24
    hs = np.sin(2 * np.pi * h / 24).astype(np.float32)
    hc = np.cos(2 * np.pi * h / 24).astype(np.float32)
    return hs, hc


def window_channels(logw, h0, stats):
    """dpm + clim_anom for a (T_IN,H,W) log1p-cpm25 window starting at h0."""
    cl = C.CLIP_IN
    dpm = np.diff(logw, axis=0, prepend=logw[:1]) / stats['dpm_std']
    hrs = (h0 + np.arange(C.T_IN)) % 24
    anom = (logw - stats['clim24'][hrs]) / stats['std'][0]
    return (np.clip(dpm, -cl, cl).astype(np.float32),
            np.clip(anom, -cl, cl).astype(np.float32))


def estimate_start_hour(sw_seq, t2_seq, sw_prof, t2_prof):
    best, bh = 1e18, 0
    t2c = t2_seq - t2_seq.mean()
    for h0 in range(24):
        idx = (h0 + np.arange(C.T_IN)) % 24
        e_sw = ((sw_seq - sw_prof[idx]) ** 2).mean() / (sw_prof.max() ** 2)
        tpl = t2_prof[idx] - t2_prof[idx].mean()
        e_t2 = ((t2c - tpl) ** 2).mean() / max(t2_prof.std() ** 2, 1e-6)
        e = 24 * e_sw + e_t2
        if e < best:
            best, bh = e, h0
    return bh


class PM25Windows(Dataset):
    def __init__(self, months, static, stats, split):
        self.months = months
        self.static = static
        self.stats = stats
        self.split = split
        self.keys = list(months.keys())
        self.samples = []
        for mi, k in enumerate(self.keys):
            T = months[k]['T']
            vb = month_val_start(T)
            if split == 'train':
                starts = range(0, vb - C.WIN - C.GAP + 1)
            else:
                starts = range(vb, T - C.WIN + 1, C.VAL_STRIDE)
            self.samples += [(mi, s) for s in starts]
        dens = []
        for mi, s in self.samples:
            m = self.months[self.keys[mi]]['mask']
            dens.append(m[s + C.T_IN:s + C.WIN].mean())
        self.density = np.array(dens, np.float32)
        self.est_hours = None
        if split != 'train':
            self.est_hours = np.array([
                estimate_start_hour(
                    months[self.keys[mi]]['sw_mean'][s:s + C.T_IN],
                    months[self.keys[mi]]['t2_mean'][s:s + C.T_IN],
                    stats['sw_prof'], stats['t2_prof'])
                for mi, s in self.samples])
            true_h = np.array([s % 24 for _, s in self.samples])
            err = np.minimum((self.est_hours - true_h) % 24,
                             (true_h - self.est_hours) % 24)
            print(f'  val hour estimation: <=1h {np.mean(err <= 1):.3f}')
        print(f'  {split}: {len(self.samples)} windows  '
              f'ep_density mean={self.density.mean():.4f}')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        mi, s = self.samples[i]
        m = self.months[self.keys[mi]]
        h0 = int(self.est_hours[i]) if self.est_hours is not None else s % 24
        x = np.empty((C.C_IN, C.T_IN, C.H, C.W), np.float32)
        x[:C.N_PRE] = m['feats'][s:s + C.T_IN].astype(np.float32).transpose(1, 0, 2, 3)
        logw = m['log'][s:s + C.T_IN]
        dpm, anom = window_channels(logw, h0, self.stats)
        x[12] = dpm
        hs, hc = hour_channels(h0)
        x[13] = hs[:, None, None]
        x[14] = hc[:, None, None]
        x[15] = anom
        x[16:20] = self.static[:, None]
        t_log = m['log'][s + C.T_IN:s + C.WIN]
        t_raw = m['raw'][s + C.T_IN:s + C.WIN]
        last_log = m['log'][s + C.T_IN - 1]
        mask = m['mask'][s + C.T_IN:s + C.WIN].astype(np.float32)
        return (torch.from_numpy(x), torch.from_numpy(t_log.copy()),
                torch.from_numpy(t_raw.copy()), torch.from_numpy(last_log.copy()),
                torch.from_numpy(mask))


class PM25Test(Dataset):
    def __init__(self, stats, static):
        self.static = static
        self.stats = stats
        self.arrs = {f: np.load(os.path.join(C.TEST, f'{f}.npy'), mmap_mode='r')
                     for f in C.FEATS}
        sw = np.asarray(self.arrs['swdown'], np.float32).mean(axis=(2, 3))
        t2 = np.asarray(self.arrs['t2'], np.float32).mean(axis=(2, 3))
        self.hours = np.array([
            estimate_start_hour(sw[i], t2[i], stats['sw_prof'], stats['t2_prof'])
            for i in range(sw.shape[0])])
        print('  test start-hour histogram:',
              np.bincount(self.hours, minlength=24).tolist())

    def __len__(self):
        return self.arrs['cpm25'].shape[0]

    def __getitem__(self, i):
        raw = {f: np.asarray(self.arrs[f][i], np.float32) for f in C.FEATS}
        feats = normalize_feats(raw, self.stats).astype(np.float32)
        h0 = int(self.hours[i])
        x = np.empty((C.C_IN, C.T_IN, C.H, C.W), np.float32)
        x[:C.N_PRE] = feats.transpose(1, 0, 2, 3)
        logw = np.log1p(raw['cpm25'])
        dpm, anom = window_channels(logw, h0, self.stats)
        x[12] = dpm
        hs, hc = hour_channels(h0)
        x[13] = hs[:, None, None]
        x[14] = hc[:, None, None]
        x[15] = anom
        x[16:20] = self.static[:, None]
        last_log = logw[-1]
        return torch.from_numpy(x), torch.from_numpy(last_log.copy())


# %% [markdown]
# ## 4a. Reference network: AFNO V4 (verbatim from `afno_v4.py`)
#
# Not trained here. It is only used to re-evaluate the V4 seed-42 checkpoint
# on this notebook's validation set, which proves that the pipeline in this
# notebook is the one V4 was scored with.

# %%
BACKBONES = {}


class AFNO2D(nn.Module):
    def __init__(self, dim, num_blocks=8, sparsity=0.01):
        super().__init__()
        assert dim % num_blocks == 0
        self.nb = num_blocks
        self.bs = dim // num_blocks
        self.sparsity = sparsity
        sc = 0.02
        self.w1 = nn.Parameter(sc * torch.randn(2, self.nb, self.bs, self.bs))
        self.w2 = nn.Parameter(sc * torch.randn(2, self.nb, self.bs, self.bs))
        self.b1 = nn.Parameter(torch.zeros(2, self.nb, self.bs))
        self.b2 = nn.Parameter(torch.zeros(2, self.nb, self.bs))

    def forward(self, x):
        B, Ch, H, W = x.shape
        res = x
        x = x.permute(0, 2, 3, 1).float()
        xf = torch.fft.rfft2(x, dim=(1, 2), norm='ortho')
        _, fh, fw, _ = xf.shape
        xf = xf.reshape(B, fh, fw, self.nb, self.bs)
        o1r = F.relu(torch.einsum('bhwni,nio->bhwno', xf.real, self.w1[0])
                     - torch.einsum('bhwni,nio->bhwno', xf.imag, self.w1[1]) + self.b1[0])
        o1i = F.relu(torch.einsum('bhwni,nio->bhwno', xf.imag, self.w1[0])
                     + torch.einsum('bhwni,nio->bhwno', xf.real, self.w1[1]) + self.b1[1])
        o2r = (torch.einsum('bhwni,nio->bhwno', o1r, self.w2[0])
               - torch.einsum('bhwni,nio->bhwno', o1i, self.w2[1]) + self.b2[0])
        o2i = (torch.einsum('bhwni,nio->bhwno', o1i, self.w2[0])
               + torch.einsum('bhwni,nio->bhwno', o1r, self.w2[1]) + self.b2[1])
        o = torch.stack([o2r, o2i], dim=-1)
        o = F.softshrink(o, lambd=self.sparsity)
        o = torch.view_as_complex(o.contiguous()).reshape(B, fh, fw, Ch)
        x = torch.fft.irfft2(o, s=(H, W), dim=(1, 2), norm='ortho')
        return x.permute(0, 3, 1, 2).to(res.dtype) + res


class AFNOBlock(nn.Module):
    def __init__(self, dim, heads, mlp_ratio, drop):
        super().__init__()
        self.n1 = nn.GroupNorm(min(32, dim), dim)
        self.afno = AFNO2D(dim, heads)
        self.n2 = nn.GroupNorm(min(32, dim), dim)
        h = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Conv2d(dim, h, 1), nn.GELU(),
                                 nn.Dropout2d(drop), nn.Conv2d(h, dim, 1))

    def forward(self, x):
        x = x + self.afno(self.n1(x))
        return x + self.mlp(self.n2(x))


class ConvBlock(nn.Module):
    """Two 3x3 convs, GroupNorm, GELU, residual. Identical in V4, ResGRU and FMG-WACLU."""
    def __init__(self, ci, co, drop=0.0):
        super().__init__()
        self.c1 = nn.Conv2d(ci, co, 3, padding=1, bias=False)
        self.g1 = nn.GroupNorm(min(32, co), co)
        self.c2 = nn.Conv2d(co, co, 3, padding=1, bias=False)
        self.g2 = nn.GroupNorm(min(32, co), co)
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()
        self.skip = nn.Conv2d(ci, co, 1, bias=False) if ci != co else nn.Identity()

    def forward(self, x):
        r = self.skip(x)
        x = F.gelu(self.g1(self.c1(x)))
        x = self.drop(x)
        x = F.gelu(self.g2(self.c2(x)))
        return x + r


class Incep1D(nn.Module):
    def __init__(self, ch):
        super().__init__()
        q = ch // 4
        self.bs = nn.ModuleList([
            nn.Sequential(nn.Conv1d(ch, q, k, padding=k // 2), nn.GELU())
            for k in (1, 3, 5, 7)])
        self.fuse = nn.Conv1d(ch, ch, 1)
        self.norm = nn.GroupNorm(min(32, ch), ch)

    def forward(self, x):
        y = torch.cat([b(x) for b in self.bs], dim=1)
        return self.norm(self.fuse(y))


class Translator(nn.Module):
    def __init__(self, ch, t_in, t_out, n_layers):
        super().__init__()
        self.t_out = t_out
        self.enc = nn.ModuleList([Incep1D(ch) for _ in range(n_layers // 2)])
        self.up = nn.ConvTranspose1d(ch, ch, kernel_size=9, stride=1, padding=1)
        self.dec = nn.ModuleList([Incep1D(ch) for _ in range(n_layers // 2)])

    def forward(self, x):
        B, T, Ch, h, w = x.shape
        x = x.permute(0, 3, 4, 2, 1).reshape(B * h * w, Ch, T)
        for blk in self.enc:
            x = x + blk(x)
        x = self.up(x)
        for blk in self.dec:
            x = x + blk(x)
        return x.reshape(B, h, w, Ch, self.t_out).permute(0, 4, 3, 1, 2)


class AFNOv4(nn.Module):
    def __init__(self, cfg=C):
        super().__init__()
        e = cfg.ENC
        d = cfg.DROP
        self.cfg = cfg
        self.enc0 = ConvBlock(cfg.C_IN, e[0], d)
        self.enc1 = ConvBlock(e[0], e[1], d)
        self.enc2 = ConvBlock(e[1], e[2], d)
        self.pool = nn.MaxPool2d(2)
        self.pool_bn = nn.AvgPool2d(2, ceil_mode=True)
        self.mid_afno = nn.ModuleList([
            AFNOBlock(e[2], cfg.AFNO_HEADS, cfg.MLP_RATIO, d)
            for _ in range(cfg.MID_AFNO_BLOCKS)])
        self.afno = nn.ModuleList([
            AFNOBlock(e[2], cfg.AFNO_HEADS, cfg.MLP_RATIO, d)
            for _ in range(cfg.AFNO_BLOCKS)])
        self.trans = Translator(e[2], cfg.T_IN, cfg.T_OUT, cfg.TRANS_LAYERS)
        self.lead_emb = nn.Embedding(cfg.T_OUT, e[2])
        self.post_afno = nn.ModuleList([
            AFNOBlock(e[2], cfg.AFNO_HEADS, cfg.MLP_RATIO, d)
            for _ in range(cfg.POST_AFNO_BLOCKS)])
        self.fuse0 = nn.Conv2d(2 * e[0], e[0], 1, bias=False)
        self.fuse1 = nn.Conv2d(2 * e[1], e[1], 1, bias=False)
        self.fuse2 = nn.Conv2d(2 * e[2], e[2], 1, bias=False)
        dc = [128, 64, 32]
        self.up2 = nn.ConvTranspose2d(e[2], dc[0], 2, stride=2)
        self.dec2 = ConvBlock(dc[0] + e[2], dc[0], d)
        self.up1 = nn.ConvTranspose2d(dc[0], dc[1], 2, stride=2)
        self.dec1 = ConvBlock(dc[1] + e[1], dc[1], d)
        self.up0 = nn.ConvTranspose2d(dc[1], dc[2], 2, stride=2)
        self.dec0 = ConvBlock(dc[2] + e[0], dc[2], d)
        self.head = nn.Sequential(
            nn.Conv2d(dc[2], dc[2], 3, padding=1, bias=False),
            nn.GroupNorm(min(32, dc[2]), dc[2]), nn.GELU(),
            nn.Conv2d(dc[2], 1, 1))
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    @staticmethod
    def _pad(x, ref):
        dh, dw = ref.shape[2] - x.shape[2], ref.shape[3] - x.shape[3]
        if dh > 0 or dw > 0:
            return F.pad(x, [0, dw, 0, dh])
        if dh < 0 or dw < 0:
            return x[:, :, :ref.shape[2], :ref.shape[3]]
        return x

    def forward(self, x, last_log):
        B, Ch, T, H, W = x.shape
        xt = x.permute(0, 2, 1, 3, 4).reshape(B * T, Ch, H, W)
        e0 = self.enc0(xt)
        e1 = self.enc1(self.pool(e0))
        e2 = self.enc2(self.pool(e1))
        for blk in self.mid_afno:
            e2 = blk(e2)
        bn = self.pool_bn(e2)
        for blk in self.afno:
            bn = blk(bn)

        def fuse(e, conv):
            e = e.reshape(B, T, *e.shape[1:])
            return conv(torch.cat([e[:, -1], e.mean(1)], dim=1))

        s0, s1, s2 = fuse(e0, self.fuse0), fuse(e1, self.fuse1), fuse(e2, self.fuse2)

        bn = bn.reshape(B, T, *bn.shape[1:])
        bn_out = self.trans(bn)
        bn_out = bn_out + self.lead_emb.weight[None, :, :, None, None]

        To = self.cfg.T_OUT
        bo = bn_out.reshape(B * To, *bn_out.shape[2:])
        for blk in self.post_afno:
            bo = blk(bo)
        rep = lambda s: s.unsqueeze(1).expand(-1, To, -1, -1, -1).reshape(
            B * To, *s.shape[1:])
        d2 = self.dec2(torch.cat([self._pad(self.up2(bo), rep(s2)), rep(s2)], 1))
        d1 = self.dec1(torch.cat([self._pad(self.up1(d2), rep(s1)), rep(s1)], 1))
        d0 = self.dec0(torch.cat([self._pad(self.up0(d1), rep(s0)), rep(s0)], 1))
        delta = self.head(d0).reshape(B, To, H, W)
        return last_log.unsqueeze(1) + delta


BACKBONES['afnov4'] = lambda: AFNOv4()

# %% [markdown]
# ## 4b. Network under test: {{TITLE}}
#
# {{ARCH}}
#
# The class below is the original code with only the changes listed at the top.

# %%
# BACKBONE-CELL: resgru fmgwaclu
class ConvGRUCell(nn.Module):
    """Convolutional GRU cell (notebook 30 and notebook 13 use the same math)."""
    def __init__(self, input_dim, hidden_dim, kernel_size=3):
        super().__init__()
        self.hidden_dim = hidden_dim
        p = kernel_size // 2
        self.conv_gates = nn.Conv2d(input_dim + hidden_dim, 2 * hidden_dim, kernel_size, padding=p)
        self.conv_candidate = nn.Conv2d(input_dim + hidden_dim, hidden_dim, kernel_size, padding=p)
        self.gn_gates = nn.GroupNorm(min(32, 2 * hidden_dim), 2 * hidden_dim)
        self.gn_cand = nn.GroupNorm(min(32, hidden_dim), hidden_dim)

    def forward(self, x, h):
        gates = torch.sigmoid(self.gn_gates(self.conv_gates(torch.cat([x, h], 1))))
        r, u = gates.chunk(2, dim=1)
        cand = torch.tanh(self.gn_cand(self.conv_candidate(torch.cat([x, r * h], 1))))
        return (1 - u) * h + u * cand

# %%
# BACKBONE-CELL: resgru
class ResGRUUNet(nn.Module):
    """Notebook 30 ResGRUUNet. Only change: input width is c_in x T_in channels."""
    def __init__(self, c_in, t_in=10, t_out=16, enc=(64, 128, 256), gru_hidden=256,
                 dec=(128, 64, 32), drop=0.1):
        super().__init__()
        self.t_out = t_out
        self.enc0 = ConvBlock(c_in * t_in, enc[0], drop)
        self.pool0 = nn.MaxPool2d(2)
        self.enc1 = ConvBlock(enc[0], enc[1], drop)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(enc[1], enc[2], drop)
        self.pool2 = nn.AvgPool2d(2, ceil_mode=True)
        self.bottleneck = ConvBlock(enc[2], gru_hidden, drop)
        self.convgru = ConvGRUCell(gru_hidden, gru_hidden)
        self.gru_proj = nn.Conv2d(gru_hidden, enc[2], 1, bias=False)
        self.up2 = nn.ConvTranspose2d(enc[2], dec[0], 2, stride=2)
        self.dec2 = ConvBlock(dec[0] + enc[2], dec[0], drop)
        self.up1 = nn.ConvTranspose2d(dec[0], dec[1], 2, stride=2)
        self.dec1 = ConvBlock(dec[1] + enc[1], dec[1], drop)
        self.up0 = nn.ConvTranspose2d(dec[1], dec[2], 2, stride=2)
        self.dec0 = ConvBlock(dec[2] + enc[0], dec[2], drop)
        self.head = nn.Sequential(
            nn.Conv2d(dec[2], dec[2], 3, padding=1, bias=False),
            nn.GroupNorm(min(32, dec[2]), dec[2]), nn.GELU(),
            nn.Conv2d(dec[2], 1, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    @staticmethod
    def _crop(x, ref):
        return x[:, :, :ref.shape[2], :ref.shape[3]]

    def forward(self, x, last_log):
        B, Ch, T, H, W = x.shape
        x = x.reshape(B, Ch * T, H, W)
        e0 = self.enc0(x)
        e1 = self.enc1(self.pool0(e0))
        e2 = self.enc2(self.pool1(e1))
        bn = self.bottleneck(self.pool2(e2))
        h = bn
        outputs = []
        for _ in range(self.t_out):
            h = self.convgru(bn, h)
            d = self.gru_proj(h)
            d = self._crop(self.up2(d), e2)
            d = self.dec2(torch.cat([d, e2], 1))
            d = self._crop(self.up1(d), e1)
            d = self.dec1(torch.cat([d, e1], 1))
            d = self._crop(self.up0(d), e0)
            d = self.dec0(torch.cat([d, e0], 1))
            outputs.append(self.head(d).squeeze(1))
        return last_log.unsqueeze(1) + torch.stack(outputs, dim=1)


BACKBONES['resgru'] = lambda: ResGRUUNet(C.C_IN)

# %%
# BACKBONE-CELL: fmgwaclu
class ConvLSTMCellGN(nn.Module):
    """Notebook 13 ConvLSTM cell (GroupNorm on the gates)."""
    def __init__(self, in_dim, hid_dim, ks=3):
        super().__init__()
        self.hid = hid_dim
        self.conv = nn.Conv2d(in_dim + hid_dim, 4 * hid_dim, ks, padding=ks // 2, bias=True)
        self.gn = nn.GroupNorm(min(32, 4 * hid_dim), 4 * hid_dim)

    def forward(self, x, state=None):
        B, _, H, W = x.shape
        h = x.new_zeros(B, self.hid, H, W) if state is None else state[0]
        c = x.new_zeros(B, self.hid, H, W) if state is None else state[1]
        gates = self.gn(self.conv(torch.cat([x, h], 1)))
        i, f, g, o = gates.chunk(4, 1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, c


class WindPhysicsModule(nn.Module):
    """Adds wind speed, direction sin/cos and divergence channels: (B,C,H,W) -> (B,C+4,H,W)."""
    def __init__(self, u_idx, v_idx):
        super().__init__()
        self.u_idx = u_idx
        self.v_idx = v_idx

    def forward(self, x):
        u = x[:, self.u_idx:self.u_idx + 1]
        v = x[:, self.v_idx:self.v_idx + 1]
        mag = torch.sqrt(u ** 2 + v ** 2 + 1e-8)
        sd = u / (mag + 1e-8)
        cd = v / (mag + 1e-8)
        du = F.pad(u[:, :, :, 1:] - u[:, :, :, :-1], (0, 1))
        dv = F.pad(v[:, :, 1:, :] - v[:, :, :-1, :], (0, 0, 0, 1))
        return torch.cat([x, mag, sd, cd, du + dv], 1)


class MetForecaster(nn.Module):
    """ConvLSTM that rolls the input fields forward n_future steps from the 10 h history."""
    def __init__(self, in_ch, hid):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Conv2d(in_ch, hid, 3, padding=1, bias=False),
            nn.GroupNorm(min(32, hid), hid), nn.GELU())
        self.cell = ConvLSTMCellGN(hid, hid)
        self.head = nn.Conv2d(hid, in_ch, 1)

    def forward(self, met_seq, n_future):
        state = None
        for t in range(met_seq.shape[1]):
            state = self.cell(self.embed(met_seq[:, t]), state)
        preds = []
        curr = met_seq[:, -1]
        for _ in range(n_future):
            state = self.cell(self.embed(curr), state)
            curr = self.head(state[0])
            preds.append(curr)
        return torch.stack(preds, 1)


class FMGWACLUNet(nn.Module):
    """Notebook 13 FMG-WACLU (future-met gating + wind-augmented ConvLSTM U-Net).
    Only change: input width c_in."""
    def __init__(self, c_in, t_out=16, enc=(32, 64, 128), hid=128, dec=(64, 32, 16),
                 drop=0.1, u_idx=3, v_idx=4):
        super().__init__()
        self.t_out = t_out
        self.wind = WindPhysicsModule(u_idx, v_idx)
        self.f_embed = nn.Sequential(
            nn.Conv2d(c_in + 4, enc[0], 3, padding=1, bias=False),
            nn.GroupNorm(min(32, enc[0]), enc[0]), nn.GELU())
        self.hist_lstm = ConvLSTMCellGN(enc[0], hid)
        self.met_fc = MetForecaster(c_in, enc[0])
        self.fut_embed = nn.Sequential(
            nn.Conv2d(c_in, enc[0], 3, padding=1, bias=False),
            nn.GroupNorm(min(32, enc[0]), enc[0]), nn.GELU())
        self.fut_lstm = ConvLSTMCellGN(enc[0], hid)
        self.gate_net = nn.Sequential(
            nn.Conv2d(hid * 2, hid, 1, bias=False),
            nn.GroupNorm(min(32, hid), hid), nn.Sigmoid())
        self.fuse_net = nn.Sequential(
            nn.Conv2d(hid * 2, hid, 1, bias=False),
            nn.GroupNorm(min(32, hid), hid), nn.GELU())
        self.pool0 = nn.MaxPool2d(2)
        self.enc1 = ConvBlock(hid, enc[1], drop)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(enc[1], enc[2], drop)
        self.pool2 = nn.AvgPool2d(2, ceil_mode=True)
        self.bottleneck = ConvBlock(enc[2], hid, drop)
        self.dec_gru = ConvGRUCell(hid, hid)
        self.gru_proj = nn.Conv2d(hid, enc[2], 1, bias=False)
        self.up2 = nn.ConvTranspose2d(enc[2], dec[0], 2, stride=2)
        self.dec2 = ConvBlock(dec[0] + enc[2], dec[0], drop)
        self.up1 = nn.ConvTranspose2d(dec[0], dec[1], 2, stride=2)
        self.dec1 = ConvBlock(dec[1] + enc[1], dec[1], drop)
        self.up0 = nn.ConvTranspose2d(dec[1], dec[2], 2, stride=2)
        self.dec0 = ConvBlock(dec[2] + hid, dec[2], drop)
        self.head = nn.Sequential(
            nn.Conv2d(dec[2], dec[2], 3, padding=1, bias=False),
            nn.GroupNorm(min(32, dec[2]), dec[2]), nn.GELU(),
            nn.Conv2d(dec[2], 1, 1))
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.GroupNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    @staticmethod
    def _pad(x, tgt):
        dh = tgt.shape[2] - x.shape[2]
        dw = tgt.shape[3] - x.shape[3]
        if dh > 0 or dw > 0:
            return F.pad(x, [0, dw, 0, dh])
        if dh < 0 or dw < 0:
            return x[:, :, :tgt.shape[2], :tgt.shape[3]]
        return x

    def forward(self, x, last_log):
        B, Ch, T, H, W = x.shape
        hs = None
        for t in range(T):
            hs = self.hist_lstm(self.f_embed(self.wind(x[:, :, t])), hs)
        h_hist = hs[0]
        fut_met = self.met_fc(x.permute(0, 2, 1, 3, 4), self.t_out)
        h_fut = self.fut_lstm(self.fut_embed(fut_met.mean(1)), None)[0]
        cat = torch.cat([h_hist, h_fut], 1)
        gate = self.gate_net(cat)
        h = gate * h_hist + (1 - gate) * self.fuse_net(cat)
        e0 = h
        e1 = self.enc1(self.pool0(e0))
        e2 = self.enc2(self.pool1(e1))
        bn = self.bottleneck(self.pool2(e2))
        gh = bn
        outputs = []
        for _ in range(self.t_out):
            gh = self.dec_gru(bn, gh)
            d = self.gru_proj(gh)
            d2 = self.dec2(torch.cat([self._pad(self.up2(d), e2), e2], 1))
            d1 = self.dec1(torch.cat([self._pad(self.up1(d2), e1), e1], 1))
            d0 = self.dec0(torch.cat([self._pad(self.up0(d1), e0), e0], 1))
            outputs.append(self.head(d0).squeeze(1))
        return last_log.unsqueeze(1) + torch.stack(outputs, 1)


BACKBONES['fmgwaclu'] = lambda: FMGWACLUNet(C.C_IN, u_idx=C.U_IDX, v_idx=C.V_IDX)

# %%
# BACKBONE-CELL: convlstm
CL_DROP, CL_SD = 0.25, 0.15   # dropout and stochastic depth of convlstm-v2


class AdvectionFeature(nn.Module):
    """Parameter-free semi-Lagrangian shift of the PM2.5 frame by the wind."""
    def __init__(self, scale=0.03):
        super().__init__()
        self.scale = float(scale)

    def forward(self, pm25, u10, v10):
        B, T, Hg, Wg = pm25.shape
        gy = torch.linspace(-1.0, 1.0, Hg, dtype=torch.float32, device=pm25.device)
        gx = torch.linspace(-1.0, 1.0, Wg, dtype=torch.float32, device=pm25.device)
        gy, gx = torch.meshgrid(gy, gx, indexing='ij')
        gy, gx = gy.unsqueeze(0), gx.unsqueeze(0)
        out = []
        for t in range(T):
            pm_t = pm25[:, t:t + 1].float()
            ny = torch.clamp(gy - v10[:, t].float() * self.scale, min=-1.0, max=1.0)
            nx = torch.clamp(gx - u10[:, t].float() * self.scale, min=-1.0, max=1.0)
            grid = torch.stack([nx, ny], dim=-1)
            out.append(F.grid_sample(pm_t, grid, mode='bilinear',
                                     padding_mode='border', align_corners=True))
        return torch.cat(out, dim=1)


class StochasticDepth(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.p = drop_prob

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        keep = 1 - self.p
        mask = (torch.rand((x.shape[0],) + (1,) * (x.ndim - 1), device=x.device) < keep).float()
        return x * mask / keep


class ConvBnGelu(nn.Module):
    def __init__(self, ic, oc, k=3, p=1, dr=CL_DROP):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ic, oc, k, padding=p, bias=False),
            nn.BatchNorm2d(oc), nn.GELU(), nn.Dropout2d(dr))

    def forward(self, x):
        return self.net(x)


class DoubleConv(nn.Module):
    def __init__(self, ic, oc, dp=CL_SD):
        super().__init__()
        self.net = nn.Sequential(ConvBnGelu(ic, oc), ConvBnGelu(oc, oc))
        self.bypass = nn.Conv2d(ic, oc, 1) if ic != oc else nn.Identity()
        self.sd = StochasticDepth(dp)

    def forward(self, x):
        return self.net(x) + self.sd(self.bypass(x))


class SpectralBlock2D(nn.Module):
    """FNO-style spectral convolution keeping the lowest m1 x m2 modes."""
    def __init__(self, ch, m1=8, m2=8):
        super().__init__()
        self.m1, self.m2 = m1, m2
        sc = 1.0 / ch ** 2
        self.wr = nn.Parameter(sc * torch.rand(ch, ch, m1, m2))
        self.wi = nn.Parameter(sc * torch.rand(ch, ch, m1, m2))
        self.bypass = nn.Conv2d(ch, ch, 1)
        self.drop = nn.Dropout2d(CL_DROP * 0.5)

    def forward(self, x):
        x32 = x.float()
        B, Ch, Hg, Wg = x32.shape
        xft = torch.fft.rfft2(x32, norm='ortho')
        out = torch.zeros_like(xft)
        m1, m2 = min(self.m1, xft.shape[-2]), min(self.m2, xft.shape[-1])
        w = torch.complex(self.wr[:, :, :m1, :m2], self.wi[:, :, :m1, :m2])
        out[:, :, :m1, :m2] = torch.einsum('bixy,ioxy->boxy', xft[:, :, :m1, :m2], w)
        xsp = torch.fft.irfft2(out, s=(Hg, Wg), norm='ortho').to(x.dtype)
        return F.gelu(self.drop(xsp) + self.bypass(x))


class ConvLSTMCell(nn.Module):
    def __init__(self, input_dim, hidden_dim, ks=3):
        super().__init__()
        self.hd = hidden_dim
        self.conv = nn.Conv2d(input_dim + hidden_dim, 4 * hidden_dim, ks, padding=ks // 2)

    def forward(self, x, h, c):
        i, f, o, g = self.conv(torch.cat([x, h], 1)).chunk(4, dim=1)
        c2 = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h2 = torch.sigmoid(o) * torch.tanh(c2)
        return h2, c2

    def init_hidden(self, B, H, W, dev, dtype):
        z = lambda: torch.zeros(B, self.hd, H, W, device=dev, dtype=dtype)
        return z(), z()


class ConvLSTMEncoder(nn.Module):
    def __init__(self, f_in, f_out):
        super().__init__()
        self.cell = ConvLSTMCell(f_in, f_out)
        self.bn = nn.BatchNorm2d(f_out)
        self.drop = nn.Dropout2d(CL_DROP)

    def forward(self, x):
        B, Fc, T, Hg, Wg = x.shape
        h, c = self.cell.init_hidden(B, Hg, Wg, x.device, x.dtype)
        for t in range(T):
            h, c = self.cell(x[:, :, t, :, :], h, c)
        return self.drop(self.bn(h))


class PM25ForecastNet(nn.Module):
    """convlstm-v2 PM25ForecastNet: ConvLSTM over the 10 input hours at full
    resolution, U-Net with BatchNorm, FNO spectral bottleneck. Changes: season
    FiLM removed, head output used as the change from the last frame."""
    def __init__(self, c_in, t_out=16, base_ch=32, u_idx=3, v_idx=4):
        super().__init__()
        ch = base_ch
        self.u_idx, self.v_idx = u_idx, v_idx
        self.adv = AdvectionFeature(0.03)
        self.temp_enc = ConvLSTMEncoder(c_in + 1, ch)
        self.enc1 = DoubleConv(ch, ch)
        self.enc2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(ch, ch * 2))
        self.enc3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(ch * 2, ch * 4))
        self.bottleneck = nn.Sequential(
            nn.MaxPool2d(2), DoubleConv(ch * 4, ch * 8),
            SpectralBlock2D(ch * 8, 8, 8), SpectralBlock2D(ch * 8, 8, 8))
        self.up3 = nn.ConvTranspose2d(ch * 8, ch * 4, 2, stride=2)
        self.dec3 = DoubleConv(ch * 8, ch * 4)
        self.up2 = nn.ConvTranspose2d(ch * 4, ch * 2, 2, stride=2)
        self.dec2 = DoubleConv(ch * 4, ch * 2)
        self.up1 = nn.ConvTranspose2d(ch * 2, ch, 2, stride=2)
        self.dec1 = DoubleConv(ch * 2, ch)
        self.head = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1), nn.GELU(),
            nn.Dropout2d(CL_DROP * 0.5), nn.Conv2d(ch, t_out, 1))
        self._init_w()
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def _init_w(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Conv3d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm3d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    @staticmethod
    def _crop(skip, tgt):
        if skip.shape[2:] == tgt.shape[2:]:
            return skip
        dh = skip.shape[2] - tgt.shape[2]
        dw = skip.shape[3] - tgt.shape[3]
        return skip[:, :, dh // 2:dh // 2 + tgt.shape[2], dw // 2:dw // 2 + tgt.shape[3]]

    def forward(self, x, last_log):
        adv = self.adv(x[:, 0], x[:, self.u_idx], x[:, self.v_idx]).unsqueeze(1)
        h = self.temp_enc(torch.cat([x, adv.to(x.dtype)], dim=1))
        e1 = self.enc1(h)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        b = self.bottleneck(e3)
        u3 = self.up3(b)
        d3 = self.dec3(torch.cat([u3, self._crop(e3, u3)], 1))
        u2 = self.up2(d3)
        d2 = self.dec2(torch.cat([u2, self._crop(e2, u2)], 1))
        u1 = self.up1(d2)
        d1 = self.dec1(torch.cat([u1, self._crop(e1, u1)], 1))
        delta = F.interpolate(self.head(d1), size=x.shape[-2:], mode='bilinear',
                              align_corners=False)
        return last_log.unsqueeze(1) + delta


BACKBONES['convlstm'] = lambda: PM25ForecastNet(C.C_IN, u_idx=C.U_IDX, v_idx=C.V_IDX)

# %%
# BACKBONE-CELL: patchafno
class PatchEmbed(nn.Module):
    """Fold time into channels, then a 4x4 patch projection."""
    def __init__(self, in_channels, embed_dim, patch_size, input_hours):
        super().__init__()
        self.proj = nn.Conv2d(in_channels * input_hours, embed_dim,
                              kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        B, Ch, T, H, W = x.shape
        x = self.proj(x.reshape(B, Ch * T, H, W))
        B, D, Hp, Wp = x.shape
        x = x.flatten(2).transpose(1, 2)
        return self.norm(x), Hp, Wp


class AdaptiveFourierBlock(nn.Module):
    """Notebook 35 spectral block: FFT -> one complex weight per head -> IFFT -> MLP."""
    def __init__(self, dim, num_heads=4, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        head_dim = dim // num_heads
        self.num_heads = num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.scale = nn.Parameter(torch.ones(1, 1, dim) * 0.02)
        self.bias = nn.Parameter(torch.zeros(1, 1, dim))
        self.freq_w_re = nn.Parameter(torch.randn(num_heads, head_dim, head_dim) * 0.02)
        self.freq_w_im = nn.Parameter(torch.randn(num_heads, head_dim, head_dim) * 0.02)
        self.sparsity = 0.01
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hidden, dim), nn.Dropout(drop))

    def forward(self, x, Hp, Wp):
        # Notebook 35 called irfft2(xf.float()): .float() on a complex tensor
        # keeps only the real part (warning in its Kaggle log, cell line 60).
        # Here the complex spectrum goes to irfft2 intact, in float32.
        B, N, D = x.shape
        res = x
        x = self.norm1(x).reshape(B, Hp, Wp, D)
        with torch.autocast(x.device.type, enabled=False):
            xf = torch.fft.rfft2(x.float(), dim=(1, 2), norm='ortho')
            bx, hx, wx, dx = xf.shape
            hd = dx // self.num_heads
            xf = xf.reshape(bx, hx, wx, self.num_heads, hd)
            o_re = (torch.einsum('bhwnd,nde->bhwne', xf.real, self.freq_w_re)
                    - torch.einsum('bhwnd,nde->bhwne', xf.imag, self.freq_w_im))
            o_im = (torch.einsum('bhwnd,nde->bhwne', xf.real, self.freq_w_im)
                    + torch.einsum('bhwnd,nde->bhwne', xf.imag, self.freq_w_re))
            xf = torch.complex(F.softshrink(o_re, self.sparsity),
                               F.softshrink(o_im, self.sparsity)).reshape(bx, hx, wx, dx)
            x = torch.fft.irfft2(xf, s=(Hp, Wp), dim=(1, 2), norm='ortho')
        x = x.reshape(B, N, D).to(res.dtype) * self.scale + self.bias + res
        return x + self.mlp(self.norm2(x))


class TemporalProjectionHead(nn.Module):
    """Linear projection of each token to T_out x 4 x 4 values, then unpatchify."""
    def __init__(self, embed_dim, output_hours, patch_size, img_h, img_w):
        super().__init__()
        self.out_t = output_hours
        self.ph, self.pw = patch_size
        self.Hp = img_h // patch_size[0]
        self.Wp = img_w // patch_size[1]
        self.proj = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim), nn.GELU(),
            nn.Linear(embed_dim, output_hours * patch_size[0] * patch_size[1]))

    def forward(self, x):
        B = x.shape[0]
        x = self.proj(x).reshape(B, self.Hp, self.Wp, self.out_t, self.ph, self.pw)
        x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
        return x.reshape(B, self.out_t, self.Hp * self.ph, self.Wp * self.pw)


class PatchAFNO(nn.Module):
    """Notebook 35 AFNO_PM25. Changes: input width c_in, output used as the
    change from the last frame (last projection zero-initialized)."""
    def __init__(self, c_in, t_in=10, t_out=16, h=140, w=124, dim=256, depth=8,
                 heads=4, mlp_ratio=4.0, drop=0.1, patch=(4, 4)):
        super().__init__()
        self.patch_embed = PatchEmbed(c_in, dim, patch, t_in)
        self.pos_embed = nn.Parameter(torch.zeros(1, (h // patch[0]) * (w // patch[1]), dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList([
            AdaptiveFourierBlock(dim, heads, mlp_ratio, drop) for _ in range(depth)])
        self.head = TemporalProjectionHead(dim, t_out, patch, h, w)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.zeros_(self.head.proj[-1].weight)
        nn.init.zeros_(self.head.proj[-1].bias)

    def forward(self, x, last_log):
        x, Hp, Wp = self.patch_embed(x)
        x = x + self.pos_embed
        for blk in self.blocks:
            x = blk(x, Hp, Wp)
        return last_log.unsqueeze(1) + self.head(x)


BACKBONES['patchafno'] = lambda: PatchAFNO(C.C_IN)

# %% [markdown]
# ## 5. Loss and the exact competition metric (V4, unchanged)
#
# Training loss: Huber in log1p space + global SMAPE + episode SMAPE +
# (1 - episode Pearson), with horizon weights 0.7 -> 1.3. The validation
# metric is the competition score with equal weights; `evaluate` also reports
# each term per forecast hour.

# %%
EPS = 1e-8

def horizon_weights(device):
    w = torch.linspace(C.HW_MIN, C.HW_MAX, C.T_OUT, device=device)
    return w / w.mean()


def _masked_corr(pred, tgt, mask, min_pts=8):
    B, T = pred.shape[:2]
    p = pred.reshape(B, T, -1)
    y = tgt.reshape(B, T, -1)
    m = mask.reshape(B, T, -1)
    n = m.sum(-1)
    valid = n >= min_pts
    n = n.clamp(min=1)
    mp = (p * m).sum(-1) / n
    my = (y * m).sum(-1) / n
    pc = (p - mp[..., None]) * m
    yc = (y - my[..., None]) * m
    cov = (pc * yc).sum(-1)
    vp = (pc ** 2).sum(-1)
    vy = (yc ** 2).sum(-1)
    corr = cov / torch.sqrt(vp.clamp(min=1e-4) * vy.clamp(min=1e-4))
    return corr, valid


class CompositeLoss(nn.Module):
    def __init__(self, w, ep_wt):
        super().__init__()
        self.w = w
        self.ep_wt = ep_wt
        self.hw = None

    def forward(self, pred_log, t_log, t_raw, mask):
        if self.hw is None or self.hw.device != pred_log.device:
            self.hw = horizon_weights(pred_log.device)
        hw = self.hw[None, :, None, None]
        pred_raw = F.relu(torch.expm1(pred_log.clamp(max=13.0)))
        wpx = (1.0 + (self.ep_wt - 1.0) * mask) * hw
        hub = F.smooth_l1_loss(pred_log, t_log, beta=1.0, reduction='none')
        L_h = (hub * wpx).mean()
        sm = (pred_raw - t_raw).abs() / (0.5 * (pred_raw.abs() + t_raw.abs()) + 0.1)
        L_g = (sm * hw).mean()
        L_es = (sm * mask).sum() / (mask.sum() + EPS)
        corr, valid = _masked_corr(pred_raw, t_raw, mask)
        L_ec = 1.0 - (corr * valid).sum() / (valid.sum() + EPS)
        loss = (self.w['huber'] * L_h + self.w['gsmape'] * L_g
                + self.w['esmape'] * L_es + self.w['ecorr'] * L_ec)
        with torch.no_grad():
            mets = dict(gsmape=sm.mean().item(), esmape=L_es.item(),
                        ecorr=1.0 - L_ec.item())
        return loss, mets


@torch.no_grad()
def comp_metric_batch(pred_raw, t_raw, mask, acc):
    sm = (pred_raw - t_raw).abs() / (0.5 * (pred_raw.abs() + t_raw.abs()) + EPS)
    acc['gsmape'].append(sm.mean(dim=(2, 3)).reshape(-1).cpu())
    m = mask
    n = m.sum(dim=(2, 3))
    es = (sm * m).sum(dim=(2, 3)) / n.clamp(min=1)
    has = n > 0
    acc['esmape'].append(es[has].reshape(-1).cpu())
    corr, valid = _masked_corr(pred_raw, t_raw, m, min_pts=3)
    acc['ecorr'].append(corr[valid].reshape(-1).cpu())


def comp_metric_final(acc):
    g = torch.cat(acc['gsmape']).mean().item()
    e = torch.cat(acc['esmape']).mean().item() if acc['esmape'] else 2.0
    c = torch.cat(acc['ecorr']).mean().item() if acc['ecorr'] else 0.0
    ng, nc, ne = 1 - g / 2, (c + 1) / 2, 1 - e / 2
    return dict(gsmape=g, esmape=e, ecorr=c,
                norm_gsmape=ng, norm_ecorr=nc, norm_esmape=ne,
                score=(ng + nc + ne) / 3)


@torch.no_grad()
def evaluate(model, loader):
    """Same score as validate(), plus each metric term per forecast hour."""
    model.eval()
    acc = defaultdict(list)
    g_t, e_t, c_t = [], [], []
    for x, t_log, t_raw, last_log, mask in loader:
        x, last_log = x.to(DEVICE), last_log.to(DEVICE)
        t_raw, mask = t_raw.to(DEVICE), mask.to(DEVICE)
        with torch.autocast('cuda', enabled=DEVICE.type == 'cuda'):
            pred_log = model(x, last_log)
        pred_raw = F.relu(torch.expm1(pred_log.float().clamp(max=13.0)))
        comp_metric_batch(pred_raw, t_raw, mask, acc)
        sm = (pred_raw - t_raw).abs() / (0.5 * (pred_raw.abs() + t_raw.abs()) + EPS)
        n = mask.sum(dim=(2, 3))
        e = (sm * mask).sum(dim=(2, 3)) / n.clamp(min=1)
        corr, valid = _masked_corr(pred_raw, t_raw, mask, min_pts=3)
        nan = lambda a: torch.full_like(a, float('nan'))
        g_t.append(sm.mean(dim=(2, 3)).cpu())
        e_t.append(torch.where(n > 0, e, nan(e)).cpu())
        c_t.append(torch.where(valid, corr, nan(corr)).cpu())
    mets = comp_metric_final(acc)
    per = lambda a: [round(v, 5) for v in torch.nanmean(torch.cat(a), dim=0).tolist()]
    mets['per_hour'] = dict(gsmape=per(g_t), esmape=per(e_t), ecorr=per(c_t))
    return mets


# %% [markdown]
# ## 6. Training - V4 phase A loop with gradient accumulation
#
# The loop is V4's (AdamW, one-cycle, AMP, grad clip 1.0, EMA ramp, best
# epoch by val score, last checkpoint every epoch, resume). The one addition:
# if a batch of 4 does not fit in GPU memory, the batch is split into
# micro-batches and gradients are accumulated, so the optimizer still sees an
# effective batch of 4 and the same number of steps per epoch.

# %%
class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.n = 0
        self.shadow = {k: v.detach().clone().float()
                       for k, v in model.state_dict().items()
                       if v.dtype.is_floating_point}

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.float(), alpha=1 - d)

    def state_for_eval(self, model):
        sd = {k: v.clone() for k, v in model.state_dict().items()}
        for k in self.shadow:
            sd[k] = self.shadow[k].to(sd[k].dtype)
        return sd


@torch.no_grad()
def validate(model, loader, criterion):
    model.eval()
    acc = defaultdict(list)
    vloss, nb = 0.0, 0
    for x, t_log, t_raw, last_log, mask in loader:
        x, t_log = x.to(DEVICE), t_log.to(DEVICE)
        t_raw, last_log, mask = t_raw.to(DEVICE), last_log.to(DEVICE), mask.to(DEVICE)
        with torch.autocast('cuda', enabled=DEVICE.type == 'cuda'):
            pred_log = model(x, last_log)
        pred_log = pred_log.float()
        loss, _ = criterion(pred_log, t_log, t_raw, mask)
        vloss += loss.item(); nb += 1
        pred_raw = F.relu(torch.expm1(pred_log.clamp(max=13.0)))
        comp_metric_batch(pred_raw, t_raw, mask, acc)
    mets = comp_metric_final(acc)
    mets['loss'] = vloss / max(nb, 1)
    return mets


def time_left():
    return C.MAX_HOURS * 3600 - (time.time() - T0_GLOBAL)


def log_epoch(row):
    import csv
    path = os.path.join(C.WORK, 'train_log.csv')
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


def pick_micro(model, ds, batch):
    """Largest micro-batch (batch, batch/2, ..., 1) whose forward + backward
    peaks below 85% of GPU memory. Model weights are restored afterwards."""
    if DEVICE.type != 'cuda':
        return batch
    state = {k: v.clone() for k, v in model.state_dict().items()}
    total = torch.cuda.get_device_properties(0).total_memory
    crit = CompositeLoss(C.LOSS_A, C.EP_WT_A)
    micro, chosen = batch, None
    while micro >= 1 and chosen is None:
        try:
            items = [ds[i] for i in range(micro)]
            x, t_log, t_raw, last_log, mask = [torch.stack(z).to(DEVICE) for z in zip(*items)]
            torch.cuda.reset_peak_memory_stats()
            model.train()
            with torch.autocast('cuda'):
                pl = model(x, last_log)
            loss, _ = crit(pl.float(), t_log, t_raw, mask)
            loss.backward()
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated()
            ok = peak < 0.85 * total
            print(f'  micro-batch {micro}: peak {peak/1e9:.2f} GB of {total/1e9:.1f} GB'
                  f' -> {"ok" if ok else "too close to the limit"}')
            if ok:
                chosen = micro
        except torch.cuda.OutOfMemoryError:
            print(f'  micro-batch {micro}: out of memory')
        x = t_log = t_raw = last_log = mask = pl = loss = None
        model.zero_grad(set_to_none=True)
        gc.collect(); torch.cuda.empty_cache()
        if chosen is None:
            micro //= 2
    model.load_state_dict(state)
    if chosen is None:
        raise RuntimeError('even a micro-batch of 1 does not fit in GPU memory')
    return chosen


def run_phase(model, name, train_ds, val_ds, loss_w, ep_wt, lr, epochs,
              batch, patience, micro):
    accum = batch // micro
    crit = CompositeLoss(loss_w, ep_wt)
    nw = C.WORKERS
    pw = nw > 0
    tl = DataLoader(train_ds, batch_size=micro, shuffle=True,
                    num_workers=nw, pin_memory=True, drop_last=True,
                    persistent_workers=pw)
    vl = DataLoader(val_ds, batch_size=micro, shuffle=False,
                    num_workers=nw, pin_memory=True, persistent_workers=pw)
    steps_ep = len(tl) // accum

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=C.WD)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=steps_ep * epochs, pct_start=0.05,
        div_factor=20, final_div_factor=200)
    scaler = torch.amp.GradScaler('cuda', enabled=DEVICE.type == 'cuda')
    ema = EMA(model, C.EMA_DECAY)
    best_path = os.path.join(C.WORK, f'{name}_best.pt')
    last_path = os.path.join(C.WORK, f'{name}_last.pt')

    start_ep, best_score, best_ep, bad = 1, -1.0, 0, 0
    time_stop = False
    prev_last = art(f'{name}_last.pt')
    if prev_last:
        ck = torch.load(prev_last, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['sched'])
        ema.shadow = {k: v.to(DEVICE) for k, v in ck['ema'].items()}
        ema.n = ck.get('ema_n', 0)
        start_ep = ck['epoch'] + 1
        best_score = ck['best_score']
        best_ep = ck.get('best_ep', 0)
        bad = ck.get('bad', 0)
        print(f'[{name}] resumed at epoch {start_ep}, best={best_score:.4f}')

    print(f'[{name}] {steps_ep} optimizer steps per epoch, micro-batch {micro} x {accum}')
    epoch_secs = []
    for ep in range(start_ep, epochs + 1):
        if time_left() < 600:
            print(f'[{name}] time budget reached, stopping')
            time_stop = True
            break
        t0 = time.time()
        if DEVICE.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        model.train()
        tloss, nb = 0.0, 0
        tr_acc = defaultdict(float)
        opt.zero_grad(set_to_none=True)
        grads_in_group = 0
        for i, (x, t_log, t_raw, last_log, mask) in enumerate(tl):
            if i >= steps_ep * accum:
                break
            if i % 50 == 0 and i > 0 and time_left() < 600:
                print(f'[{name}] time budget reached mid-epoch, stopping')
                time_stop = True
                break
            x, t_log = x.to(DEVICE, non_blocking=True), t_log.to(DEVICE, non_blocking=True)
            t_raw = t_raw.to(DEVICE, non_blocking=True)
            last_log = last_log.to(DEVICE, non_blocking=True)
            mask = mask.to(DEVICE, non_blocking=True)
            with torch.autocast('cuda', enabled=DEVICE.type == 'cuda'):
                pred_log = model(x, last_log)
            loss, mets = crit(pred_log.float(), t_log, t_raw, mask)
            if torch.isfinite(loss):
                scaler.scale(loss / accum).backward()
                grads_in_group += 1
                tloss += loss.item(); nb += 1
                for k, v in mets.items():
                    tr_acc[k] += v
            else:
                print(f'  [{name} E{ep} {i}] non-finite loss, micro-batch skipped')
            if (i + 1) % accum:
                continue
            step = (i + 1) // accum
            if grads_in_group:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                ema.update(model)
            opt.zero_grad(set_to_none=True)
            grads_in_group = 0
            if (step - 1) % 100 == 0 and nb:
                print(f'  [{name} E{ep} {step - 1}/{steps_ep}] loss={loss.item():.4f} '
                      f'gsm={mets["gsmape"]:.4f} esm={mets["esmape"]:.4f} '
                      f'ec={mets["ecorr"]:.4f} '
                      f'lr={opt.param_groups[0]["lr"]:.2e}')

        if time_stop:
            break
        raw_sd = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema.state_for_eval(model))
        vm = validate(model, vl, crit)
        model.load_state_dict(raw_sd)

        improved = vm['score'] > best_score
        if improved:
            best_score, best_ep, bad = vm['score'], ep, 0
            torch.save({'model': ema.state_for_eval(model), 'metrics': vm,
                        'epoch': ep, 'backbone': BACKBONE}, best_path)
        else:
            bad += 1
        torch.save({'model': model.state_dict(), 'opt': opt.state_dict(),
                    'sched': sched.state_dict(), 'ema': ema.shadow,
                    'ema_n': ema.n, 'epoch': ep, 'best_score': best_score,
                    'best_ep': best_ep, 'bad': bad}, last_path)
        tr_m = {k: v / max(nb, 1) for k, v in tr_acc.items()}
        secs = time.time() - t0
        epoch_secs.append(secs)
        peak = torch.cuda.max_memory_allocated() / 1e9 if DEVICE.type == 'cuda' else 0.0
        eta = (epochs - ep) * float(np.mean(epoch_secs)) / 60
        print(f'[{name}] E{ep}/{epochs} ({secs:.0f}s, peak {peak:.1f} GB, '
              f'~{eta:.0f} min left)')
        print(f'  train | loss={tloss/max(nb,1):.4f} '
              f'gsmape={tr_m.get("gsmape",0):.4f} '
              f'esmape={tr_m.get("esmape",0):.4f} '
              f'ecorr={tr_m.get("ecorr",0):.4f}')
        print(f'  val   | score={vm["score"]:.4f}  '
              f'NormGlobalSMAPE={vm["norm_gsmape"]:.4f} '
              f'NormEpisodeCorr={vm["norm_ecorr"]:.4f} '
              f'NormEpisodeSMAPE={vm["norm_esmape"]:.4f}  '
              f'(raw: gsm={vm["gsmape"]:.4f} esm={vm["esmape"]:.4f} '
              f'ec={vm["ecorr"]:.4f})'
              + ('  *BEST -> saved*' if improved else f'  (best={best_score:.4f})'))
        log_epoch(dict(phase=name, epoch=ep, secs=round(secs), peak_gb=round(peak, 2),
                       lr=opt.param_groups[0]['lr'],
                       tr_loss=round(tloss / max(nb, 1), 5),
                       tr_gsmape=round(tr_m.get('gsmape', 0), 5),
                       tr_esmape=round(tr_m.get('esmape', 0), 5),
                       tr_ecorr=round(tr_m.get('ecorr', 0), 5),
                       val_loss=round(vm['loss'], 5),
                       val_gsmape=round(vm['gsmape'], 5),
                       val_esmape=round(vm['esmape'], 5),
                       val_ecorr=round(vm['ecorr'], 5),
                       norm_gsmape=round(vm['norm_gsmape'], 5),
                       norm_ecorr=round(vm['norm_ecorr'], 5),
                       norm_esmape=round(vm['norm_esmape'], 5),
                       val_score=round(vm['score'], 5),
                       best=int(improved)))
        if bad >= patience:
            print(f'[{name}] early stop (best={best_score:.4f})')
            break

    if not time_stop:
        with open(os.path.join(C.WORK, f'{name}_done.flag'), 'w') as fh:
            fh.write(f'best={best_score:.4f} epoch={best_ep}\n')
    secs_mean = float(np.mean(epoch_secs)) if epoch_secs else None
    return (best_path if os.path.exists(best_path) else art(f'{name}_best.pt')), secs_mean


# %% [markdown]
# ## 7. Run: GPU check -> data -> pipeline check -> train -> evaluate -> predict
#
# Outputs in `/kaggle/working`: `preds.npy` (submission, no post-processing),
# `<backbone>_s42_phaseA_best.pt` / `_last.pt`, `train_log.csv` and
# `summary.json` (scores, per-hour metrics, pipeline check, timing).

# %%
def predict(model, test_ds, bs):
    model.eval()
    dl = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=0, pin_memory=True)
    out = np.zeros((len(test_ds), C.H, C.W, C.T_OUT), np.float32)
    i = 0
    with torch.no_grad():
        for x, last_log in dl:
            x, last_log = x.to(DEVICE), last_log.to(DEVICE)
            with torch.autocast('cuda', enabled=DEVICE.type == 'cuda'):
                pl = model(x, last_log)
            pr = F.relu(torch.expm1(pl.float().clamp(max=13.0)))
            out[i:i + x.shape[0]] = pr.permute(0, 2, 3, 1).cpu().numpy()
            i += x.shape[0]
    return out


def save_preds(preds):
    preds = preds.astype(np.float32)
    assert preds.shape == (C.N_TEST, C.H, C.W, C.T_OUT), preds.shape
    assert np.isfinite(preds).all()
    np.save(os.path.join(C.WORK, 'preds.npy'), preds)
    print(f'  preds.npy written  range=[{preds.min():.2f},{preds.max():.2f}]  '
          f'mean={preds.mean():.3f}')


def pipeline_check(val_ds):
    """Re-evaluate V4's seed-42 checkpoint here; it must reproduce its logged score."""
    path = art('s42_phaseA_best.pt')
    if not path:
        raise RuntimeError('V4 checkpoint s42_phaseA_best.pt not found in the attached V4 output')
    ck = torch.load(path, map_location=DEVICE, weights_only=False)
    ref = float(ck['metrics']['score'])
    model = AFNOv4().to(DEVICE)
    model.load_state_dict(ck['model'])
    vl = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=C.WORKERS, pin_memory=True)
    vm = evaluate(model, vl)
    diff = vm['score'] - ref
    print(f'  V4 seed-42 checkpoint: logged val {ref:.4f}, re-evaluated here {vm["score"]:.4f} '
          f'(diff {diff:+.5f}, tolerance {C.CHECK_TOL})')
    del model
    gc.collect(); torch.cuda.empty_cache()
    if abs(diff) > C.CHECK_TOL:
        raise RuntimeError('pipeline check failed: this notebook does not reproduce the V4 '
                           'validation score, so its results would not be comparable')
    return dict(logged=round(ref, 5), reproduced=round(vm['score'], 5),
                diff=round(diff, 6), v4_per_hour=vm['per_hour'],
                v4_terms={k: round(vm[k], 5) for k in ('gsmape', 'esmape', 'ecorr')})


def main():
    summary = dict(backbone=BACKBONE, seed=C.SEED, status='started',
                   torch=torch.__version__, v4_reference=C.V4_REF)
    sp = os.path.join(C.WORK, 'summary.json')
    dump = lambda: json.dump(summary, open(sp, 'w'), indent=1)

    print('=' * 60, '\nSTEP 0: environment\n', '=' * 60)
    if C.IS_KAGGLE:
        summary['gpu'] = check_gpu()
        if not C.DATA_ROOT:
            raise RuntimeError('competition data not found under /kaggle/input')
        if not C.V4_DIR:
            raise RuntimeError('V4 output not found: attach notebook imvetri0/afno-v4 as input')
    print('  data   :', C.DATA_ROOT)
    print('  V4 out :', C.V4_DIR)
    print('  resume :', C.RESUME_DIR)
    name = f'{BACKBONE}_s{C.SEED}_phaseA'
    if C.RESUME_DIR:
        for f in (f'{name}_best.pt', 'train_log.csv'):
            src = os.path.join(C.RESUME_DIR, f)
            if os.path.exists(src) and not os.path.exists(os.path.join(C.WORK, f)):
                shutil.copy(src, C.WORK)
                print(f'  carried over from the earlier run: {f}')

    print('=' * 60, '\nSTEP 1: stats + episode masks (from the V4 output)\n', '=' * 60)
    print('  stats from:', art('stats.npz') or 'computing')
    stats = build_stats()
    months, static = load_months(stats)

    print('=' * 60, '\nSTEP 2: datasets\n', '=' * 60)
    train_ds = PM25Windows(months, static, stats, 'train')
    val_ds = PM25Windows(months, static, stats, 'val')
    test_ds = PM25Test(stats, static)

    print('=' * 60, '\nSTEP 3: pipeline check (V4 checkpoint on this validation set)\n', '=' * 60)
    summary['pipeline_check'] = pipeline_check(val_ds)
    dump()

    print('=' * 60, f'\nSTEP 4: build {BACKBONE}\n', '=' * 60)
    seed_all(C.SEED)
    model = BACKBONES[BACKBONE]().to(DEVICE)
    n_par = sum(p.numel() for p in model.parameters())
    print(f'  {BACKBONE} params: {n_par:,} ({n_par/1e6:.2f}M)')
    x, _, _, last_log, _ = val_ds[0]
    model.eval()
    with torch.no_grad():
        y = model(x[None].to(DEVICE), last_log[None].to(DEVICE))
    assert y.shape == (1, C.T_OUT, C.H, C.W), y.shape
    gap = (y - last_log[None, None].to(DEVICE)).abs().max().item()
    print(f'  output {tuple(y.shape)}; at init it equals persistence (max diff {gap:.2e})')
    assert gap < 1e-4, 'final layer is not zero-initialized'
    micro = pick_micro(model, train_ds, C.A_BATCH)
    summary.update(params=n_par, micro_batch=micro, accum=C.A_BATCH // micro)
    dump()

    print('=' * 60, f'\nSTEP 5: train {name}\n', '=' * 60)
    secs = None
    t_train = time.time()
    if art(f'{name}_done.flag') and art(f'{name}_best.pt'):
        print('  already trained in an earlier session, skipping')
    else:
        try:
            _, secs = run_phase(model, name, train_ds, val_ds, C.LOSS_A, C.EP_WT_A,
                                C.A_LR, C.A_EPOCHS, C.A_BATCH, C.A_PATIENCE, micro)
        except Exception as e:
            traceback.print_exc()
            summary['status'] = f'training interrupted: {type(e).__name__}: {e}'
            dump()
    summary.update(train_minutes=round((time.time() - t_train) / 60, 1),
                   secs_per_epoch=round(secs, 1) if secs else None)
    if summary['status'] == 'started' and not art(f'{name}_done.flag'):
        summary['status'] = ('incomplete: time budget reached; attach this output '
                             'as an input and run again to resume')

    print('=' * 60, '\nSTEP 6: evaluate the best epoch + test inference\n', '=' * 60)
    best = art(f'{name}_best.pt')
    if not best:
        summary['status'] = 'failed: no checkpoint'
        dump()
        raise RuntimeError('no best checkpoint was saved')
    ck = torch.load(best, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ck['model'])
    vl = DataLoader(val_ds, batch_size=micro, shuffle=False, num_workers=C.WORKERS, pin_memory=True)
    vm = evaluate(model, vl)
    print(f'  best epoch {ck.get("epoch")}: val score {vm["score"]:.4f} '
          f'(gsm {vm["gsmape"]:.4f}, esm {vm["esmape"]:.4f}, ec {vm["ecorr"]:.4f})')
    print(f'  AFNO V4 reference: val {C.V4_REF["val"]:.4f} -> difference '
          f'{vm["score"] - C.V4_REF["val"]:+.4f}')
    summary['best'] = dict(epoch=ck.get('epoch'),
                           **{k: round(v, 5) for k, v in vm.items() if k != 'per_hour'},
                           per_hour=vm['per_hour'])
    save_preds(predict(model, test_ds, micro))
    if summary['status'] == 'started':
        summary['status'] = 'complete'
    summary['total_minutes'] = round((time.time() - T0_GLOBAL) / 60, 1)
    dump()
    print('  summary.json written; status:', summary['status'])


# %% [markdown]
# ## 9. Five-seed analysis: ResGRU-UNet vs AFNO V4
#
# Loads 5 seeds per finalist (42, 1337, 1, 2, 3), all trained with the same phase A
# recipe, and scores them on the same 214 validation windows with the competition
# metric. The measures and the decision rule were fixed before the seed runs
# (`results/README.md`, 5-seed extension).
#
# - **Uncertainty:** 5-seed ensemble gap with a 95% block bootstrap (blocks of 13
#   consecutive windows = the 26 h a window spans, resampled within each month, 2,000
#   resamples); single-seed mean, standard deviation and the 25 pairwise comparisons.
# - **Where:** per lead hour, per month, per truth-concentration bin, episode vs other
#   pixels, per pixel (map) and one case study.
# - **Calibration:** V4's per-horizon scales, in sample and leave-one-month-out.
# - **Test set (no labels):** seed spread and agreement between the families.
# - **Cost:** parameters, s/epoch, inference time per window, peak GPU memory.
#
# Outputs: `analysis.json`, `fig_horizon.png`, `fig_bins.png`, `fig_maps.png`,
# `fig_case.png`, and for submission `preds_<family>_5seed.npy`,
# `preds_<family>_5seed_cal.npy`, `preds_resgru_s1337.npy`.

# %%
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm

SEEDS5 = [42, 1337, 1, 2, 3]
FAMS = ('afnov4', 'resgru')
NAMES = {'afnov4': 'AFNO V4', 'resgru': 'ResGRU-UNet'}
INPUT_ROOT = '/kaggle/input' if C.IS_KAGGLE else None
BLOCK, N_BOOT = 13, 2000
BINS = [0, 10, 25, 50, 100, 200, np.inf]
LEADS = [0, 5, 10, 15]
CAL_RANGE = (0.90, 1.10)
AB = 4


def ckpt_path(fam, seed):
    n = f's{seed}_phaseA_best.pt' if fam == 'afnov4' and seed in (42, 1337) else f'{fam}_s{seed}_phaseA_best.pt'
    d = find_dir(INPUT_ROOT, [n]) if INPUT_ROOT else None
    return os.path.join(d, n) if d else None


def make(fam):
    return AFNOv4() if fam == 'afnov4' else ResGRUUNet(C.C_IN)


def precheck():
    print('=' * 60, '\nPRE-CHECK: 10 checkpoints\n', '=' * 60)
    miss = []
    for f in FAMS:
        for s in SEEDS5:
            p = ckpt_path(f, s)
            ok = bool(p) and os.path.exists(p)
            print(f'  {"ok     " if ok else "MISSING"} {NAMES[f]} seed {s}: {p}')
            if not ok:
                miss.append((f, s))
    if miss:
        raise RuntimeError(f'missing checkpoints: {miss}')


def run_info(path, seed):
    d = os.path.dirname(path)
    for n in (f'summary_s{seed}.json', 'summary.json'):
        p = os.path.join(d, n)
        if os.path.exists(p):
            s = json.load(open(p))
            if s.get('seed') == seed:
                return s.get('secs_per_epoch'), os.path.join(d, f'preds_s{seed}.npy')
    return None, None


@torch.no_grad()
def val_arrays(model, val_ds):
    model.eval()
    vl = DataLoader(val_ds, batch_size=AB, shuffle=False, num_workers=C.WORKERS, pin_memory=True)
    N = len(val_ds)
    pred = np.zeros((N, C.T_OUT, C.H, C.W), np.float32)
    tgt = np.zeros_like(pred)
    msk = np.zeros((N, C.T_OUT, C.H, C.W), np.uint8)
    i = 0
    for x, t_log, t_raw, last_log, mask in vl:
        with torch.autocast('cuda', enabled=DEVICE.type == 'cuda'):
            pl = model(x.to(DEVICE), last_log.to(DEVICE))
        b = x.shape[0]
        pred[i:i + b] = F.relu(torch.expm1(pl.float().clamp(max=13.0))).cpu().numpy()
        tgt[i:i + b] = t_raw.numpy()
        msk[i:i + b] = mask.numpy().astype(np.uint8)
        i += b
    return pred, tgt, msk


@torch.no_grad()
def wh_terms(pred, tgt, msk):
    """Per window and lead hour: global SMAPE, episode SMAPE (nan: no episode), episode corr (nan: < 3 points)."""
    N = len(pred)
    g = np.zeros((N, C.T_OUT), np.float32)
    e = np.full_like(g, np.nan)
    c = np.full_like(g, np.nan)
    for i in range(0, N, AB):
        p = torch.from_numpy(pred[i:i + AB]).to(DEVICE)
        t = torch.from_numpy(tgt[i:i + AB]).to(DEVICE)
        m = torch.from_numpy(msk[i:i + AB].astype(np.float32)).to(DEVICE)
        sm = (p - t).abs() / (0.5 * (p.abs() + t.abs()) + EPS)
        n = m.sum(dim=(2, 3))
        g[i:i + AB] = sm.mean(dim=(2, 3)).cpu().numpy()
        es = (sm * m).sum(dim=(2, 3)) / n.clamp(min=1)
        e[i:i + AB] = torch.where(n > 0, es, torch.full_like(es, float('nan'))).cpu().numpy()
        corr, valid = _masked_corr(p, t, m, min_pts=3)
        c[i:i + AB] = torch.where(valid, corr, torch.full_like(corr, float('nan'))).cpu().numpy()
    return g, e, c


def score_t(g, e, c):
    return float((1 - np.nanmean(g) / 2 + (np.nanmean(c) + 1) / 2 + 1 - np.nanmean(e) / 2) / 3)


def terms_of(tr):
    g, e, c = tr
    return dict(score=round(score_t(g, e, c), 5), gsmape=round(float(np.nanmean(g)), 5),
                esmape=round(float(np.nanmean(e)), 5), ecorr=round(float(np.nanmean(c)), 5))


def fit_scales(pred, tgt, msk):
    """V4's per-horizon calibration (model/afno_v4.py fit_horizon_scales), without saving."""
    lo, hi = CAL_RANGE
    grid = np.linspace(lo, hi, 21)
    scales = np.ones(C.T_OUT, np.float32)
    for t in range(C.T_OUT):
        p, y, m = pred[:, t], tgt[:, t], msk[:, t].astype(bool)
        best, bs = -1e9, 1.0
        for s in grid:
            ps = p * s
            sm = np.abs(ps - y) / (0.5 * (np.abs(ps) + np.abs(y)) + EPS)
            g = sm.mean()
            e = sm[m].mean() if m.any() else 2.0
            obj = (1 - g / 2 + 1 - e / 2) / 2
            if obj > best:
                best, bs = obj, s
        scales[t] = bs
    return scales


@torch.no_grad()
def timing(model, val_ds, reps=20):
    xs = [val_ds[i] for i in range(AB)]
    x = torch.stack([a[0] for a in xs]).to(DEVICE)
    ll = torch.stack([a[3] for a in xs]).to(DEVICE)
    model.eval()
    if DEVICE.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    for _ in range(3):
        with torch.autocast('cuda', enabled=DEVICE.type == 'cuda'):
            model(x, ll)
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(reps):
        with torch.autocast('cuda', enabled=DEVICE.type == 'cuda'):
            model(x, ll)
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    ms = (time.time() - t0) / reps / AB * 1000
    mem = torch.cuda.max_memory_allocated() / 2 ** 30 if DEVICE.type == 'cuda' else None
    return dict(ms_per_window=round(ms, 2), peak_gb_batch4=round(mem, 2) if mem else None,
                params=sum(p.numel() for p in model.parameters()))


def figures(res, tgt, ens, msk, w):
    col = {'afnov4': 'tab:blue', 'resgru': 'tab:orange'}
    hrs = np.arange(1, C.T_OUT + 1)
    fig, ax = plt.subplots(1, 4, figsize=(18, 3.6))
    for f in FAMS:
        for k, key in enumerate(('gsmape', 'esmape', 'ecorr', 'score')):
            for s in SEEDS5:
                ax[k].plot(hrs, res['per_hour'][f]['seeds'][str(s)][key], color=col[f], lw=0.6, alpha=0.4)
            ax[k].plot(hrs, res['per_hour'][f]['ensemble'][key], color=col[f], lw=2, label=NAMES[f])
            ax[k].set_title(key); ax[k].set_xlabel('lead hour')
    ax[0].legend()
    fig.tight_layout(); fig.savefig(os.path.join(C.WORK, 'fig_horizon.png'), dpi=120); plt.close(fig)

    lab = [f'{lo:g}-{hi:g}' for lo, hi in zip(BINS[:-1], BINS[1:])]
    xb = np.arange(len(lab))
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
    for j, f in enumerate(FAMS):
        b = res['bins'][f]
        ax[0].bar(xb + 0.4 * j - 0.2, [r['smape'] for r in b], 0.4, color=col[f], label=NAMES[f])
        ax[1].bar(xb + 0.4 * j - 0.2, [r['log_bias'] for r in b], 0.4, color=col[f], label=NAMES[f])
    for a, t in zip(ax, ('mean SMAPE by truth bin (ug/m3)', 'mean log1p bias by truth bin')):
        a.set_xticks(xb); a.set_xticklabels(lab); a.set_title(t)
    ax[1].axhline(0, color='k', lw=0.5); ax[0].legend()
    fig.tight_layout(); fig.savefig(os.path.join(C.WORK, 'fig_bins.png'), dpi=120); plt.close(fig)

    maps = {f: res['_maps'][f] for f in FAMS}
    d = maps['resgru'] - maps['afnov4']
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    vmax = max(m.max() for m in maps.values())
    for a, f in zip(ax, FAMS):
        im = a.imshow(maps[f], origin='lower', vmin=0, vmax=vmax); a.set_title(f'{NAMES[f]}: mean SMAPE')
        fig.colorbar(im, ax=a, shrink=0.8)
    lim = float(np.abs(d).max()) or 1e-6
    im = ax[2].imshow(d, origin='lower', cmap='RdBu_r', norm=TwoSlopeNorm(0, -lim, lim))
    ax[2].set_title('ResGRU-UNet minus AFNO V4 (blue: ResGRU-UNet lower)'); fig.colorbar(im, ax=ax[2], shrink=0.8)
    fig.tight_layout(); fig.savefig(os.path.join(C.WORK, 'fig_maps.png'), dpi=120); plt.close(fig)

    rows = [('truth', tgt[w])] + [(NAMES[f], ens[f][w]) for f in FAMS]
    vmin = max(0.5, min(float(np.percentile(r[1][LEADS], 1)) for r in rows))
    vmx = max(float(r[1][LEADS].max()) for r in rows)
    fig, ax = plt.subplots(3, len(LEADS), figsize=(4 * len(LEADS), 10))
    for i, (name, arr) in enumerate(rows):
        for j, t in enumerate(LEADS):
            im = ax[i, j].imshow(np.clip(arr[t], vmin, None), origin='lower', norm=LogNorm(vmin, vmx))
            ax[i, j].set_title(f'{name}, lead {t + 1} h'); ax[i, j].axis('off')
            if i == 0:
                ax[i, j].contour(msk[w, t], levels=[0.5], colors='w', linewidths=0.5)
    fig.colorbar(im, ax=ax, shrink=0.6, label='PM2.5 (ug/m3), white: episode pixels')
    fig.savefig(os.path.join(C.WORK, 'fig_case.png'), dpi=110); plt.close(fig)


def analyze():
    t_start = time.time()
    if C.IS_KAGGLE:
        check_gpu()
    precheck()
    stats = build_stats()
    months, static = load_months(stats)
    val_ds = PM25Windows(months, static, stats, 'val')
    test_ds = PM25Test(stats, static)
    mon = np.array([mi for mi, _ in val_ds.samples])
    keys = val_ds.keys
    res = dict(seeds=SEEDS5, n_val_windows=len(val_ds), months=keys)
    tgt = msk = None
    T, ens, tests, seeds, cost, checks = {}, {}, {f: [] for f in FAMS}, {f: {} for f in FAMS}, {}, {}

    print('=' * 60, '\nSTEP A: 10 models on val and test\n', '=' * 60)
    for f in FAMS:
        for s in SEEDS5:
            path = ckpt_path(f, s)
            ck = torch.load(path, map_location=DEVICE, weights_only=False)
            model = make(f).to(DEVICE)
            model.load_state_dict(ck['model'])
            vp, t, m = val_arrays(model, val_ds)
            if tgt is None:
                tgt, msk = t, m
            T[f, s] = wh_terms(vp, tgt, msk)
            ens[f] = vp / len(SEEDS5) if f not in ens else ens[f] + vp / len(SEEDS5)
            tp = predict(model, test_ds, AB)
            assert tp.shape == (C.N_TEST, C.H, C.W, C.T_OUT) and np.isfinite(tp).all()
            tests[f].append(tp)
            spe, own = run_info(path, s)
            if own and os.path.exists(own):
                ref = np.load(own)
                rel = float(np.abs(tp - ref).mean() / np.abs(ref).mean())
                checks[f'{f} s{s} test preds equal the training run output (rel < 1e-3)'] = rel < 1e-3
            logged = float(ck.get('metrics', {}).get('score', float('nan')))
            seeds[f][s] = dict(**terms_of(T[f, s]), logged=round(logged, 5), epoch=ck.get('epoch'),
                               secs_per_epoch=spe)
            checks[f'{f} s{s} val equals logged'] = abs(seeds[f][s]['score'] - logged) < 1e-4
            if s == SEEDS5[0]:
                cost[f] = timing(model, val_ds)
            print(f'  {NAMES[f]} seed {s}: val {seeds[f][s]["score"]:.5f} (logged {logged:.5f})')
            del model, vp
            gc.collect(); torch.cuda.empty_cache()
    del months
    gc.collect()

    print('=' * 60, '\nSTEP B: ensembles, uncertainty, pairwise\n', '=' * 60)
    TE = {f: wh_terms(ens[f], tgt, msk) for f in FAMS}
    res['seeds_val'] = seeds
    res['ensemble_val'] = {f: terms_of(TE[f]) for f in FAMS}
    sc = {f: np.array([seeds[f][s]['score'] for s in SEEDS5]) for f in FAMS}
    res['single_seed_val'] = {f: dict(mean=round(float(sc[f].mean()), 5), sd=round(float(sc[f].std(ddof=1)), 5),
                                      min=round(float(sc[f].min()), 5), max=round(float(sc[f].max()), 5)) for f in FAMS}
    res['pairs_resgru_wins'] = int(sum(a > b for a in sc['resgru'] for b in sc['afnov4']))
    rng = np.random.default_rng(0)
    blocks = []
    for mi in range(len(keys)):
        idx = np.nonzero(mon == mi)[0]
        blocks.append([idx[j:j + BLOCK] for j in range(0, len(idx), BLOCK)])
    be, bm = [], []
    for _ in range(N_BOOT):
        ix = np.concatenate([np.concatenate([b[k] for k in rng.integers(0, len(b), len(b))]) for b in blocks])
        sel = lambda tr: tuple(a[ix] for a in tr)
        be.append(score_t(*sel(TE['resgru'])) - score_t(*sel(TE['afnov4'])))
        bm.append(np.mean([score_t(*sel(T['resgru', s])) for s in SEEDS5])
                  - np.mean([score_t(*sel(T['afnov4', s])) for s in SEEDS5]))
    gap_e = res['ensemble_val']['resgru']['score'] - res['ensemble_val']['afnov4']['score']
    gap_m = res['single_seed_val']['resgru']['mean'] - res['single_seed_val']['afnov4']['mean']
    ci = lambda v: [round(float(np.percentile(v, 2.5)), 5), round(float(np.percentile(v, 97.5)), 5)]
    res['gap'] = dict(ensemble=round(gap_e, 5), ensemble_ci95=ci(be), ensemble_boot_share_above_0=round(float(np.mean(np.array(be) > 0)), 4),
                      single_seed_mean=round(gap_m, 5), single_seed_mean_ci95=ci(bm),
                      block=BLOCK, n_boot=N_BOOT, blocks_per_month=[len(b) for b in blocks])
    print('  gap:', res['gap'])

    print('=' * 60, '\nSTEP C: where the difference is\n', '=' * 60)
    hour = lambda tr: dict(gsmape=np.nanmean(tr[0], 0), esmape=np.nanmean(tr[1], 0), ecorr=np.nanmean(tr[2], 0))
    def ph(tr):
        h = hour(tr)
        h['score'] = (1 - h['gsmape'] / 2 + (h['ecorr'] + 1) / 2 + 1 - h['esmape'] / 2) / 3
        return {k: [round(float(v), 5) for v in a] for k, a in h.items()}
    res['per_hour'] = {f: dict(ensemble=ph(TE[f]), seeds={str(s): ph(T[f, s]) for s in SEEDS5}) for f in FAMS}
    res['per_month'] = {f: {keys[mi]: round(score_t(*(a[mon == mi] for a in TE[f])), 5) for mi in range(len(keys))} for f in FAMS}
    res['bins'], res['episode_split'], res['_maps'] = {}, {}, {}
    ep = msk.astype(bool)
    for f in FAMS:
        sm = np.abs(ens[f] - tgt) / (0.5 * (np.abs(ens[f]) + np.abs(tgt)) + EPS)
        lb = np.log1p(ens[f]) - np.log1p(tgt)
        rows = []
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            s_ = (tgt >= lo) & (tgt < hi)
            rows.append(dict(lo=lo, hi=None if np.isinf(hi) else hi, share=round(float(s_.mean()), 5),
                             smape=round(float(sm[s_].mean()), 5) if s_.any() else None,
                             log_bias=round(float(lb[s_].mean()), 5) if s_.any() else None))
        res['bins'][f] = rows
        res['episode_split'][f] = {k: dict(smape=round(float(sm[s_].mean()), 5), log_bias=round(float(lb[s_].mean()), 5))
                                   for k, s_ in (('episode', ep), ('other', ~ep))}
        res['_maps'][f] = sm.mean(axis=(0, 1))
        del sm, lb
    cell = tgt.mean(axis=(0, 1))
    q = np.quantile(cell, np.linspace(0, 1, 11))
    dec = np.clip(np.searchsorted(q, cell, side='right') - 1, 0, 9)
    res['cell_deciles'] = [dict(decile=k + 1, cell_mean_lo=round(float(q[k]), 3), cell_mean_hi=round(float(q[k + 1]), 3),
                                **{f: round(float(res['_maps'][f][dec == k].mean()), 5) for f in FAMS}) for k in range(10)]
    dmap = res['_maps']['resgru'] - res['_maps']['afnov4']
    res['cells_resgru_lower_smape'] = round(float((dmap < 0).mean()), 4)
    w = int(msk.reshape(len(msk), -1).sum(1).argmax())
    mi, s0 = val_ds.samples[w]
    res['case'] = dict(window=w, month=keys[mi], start=int(s0), episode_pixels=int(msk[w].sum()),
                       **{f: terms_of(tuple(a[w:w + 1] for a in TE[f])) for f in FAMS})

    print('=' * 60, '\nSTEP D: calibration (in sample, leave one month out)\n', '=' * 60)
    res['calibration'], scales_in = {}, {}
    for f in FAMS:
        s_in = fit_scales(ens[f], tgt, msk)
        scales_in[f] = s_in
        cal = np.empty_like(ens[f])
        lomo = {}
        for mi in range(len(keys)):
            tr, te = mon != mi, mon == mi
            s_m = fit_scales(ens[f][tr], tgt[tr], msk[tr])
            cal[te] = ens[f][te] * s_m[None, :, None, None]
            lomo[keys[mi]] = [round(float(v), 3) for v in s_m]
        res['calibration'][f] = dict(
            scales_in_sample=[round(float(v), 3) for v in s_in],
            score_in_sample=terms_of(wh_terms(ens[f] * s_in[None, :, None, None], tgt, msk)),
            score_lomo=terms_of(wh_terms(cal, tgt, msk)), scales_lomo=lomo)
        del cal
        print(f'  {NAMES[f]}: uncalibrated {res["ensemble_val"][f]["score"]:.5f}, in sample '
              f'{res["calibration"][f]["score_in_sample"]["score"]:.5f}, leave-one-month-out '
              f'{res["calibration"][f]["score_lomo"]["score"]:.5f}')

    print('=' * 60, '\nSTEP E: test predictions, seed spread, agreement\n', '=' * 60)
    et = {}
    for f in FAMS:
        st = np.stack(tests[f])
        et[f] = st.mean(0)
        res.setdefault('test', {})[f] = dict(seed_cv=round(float(st.std(0).mean() / st.mean()), 5))
        for tag, arr in ((f'preds_{f}_5seed.npy', et[f]), (f'preds_{f}_5seed_cal.npy', et[f] * scales_in[f][None, None, None, :])):
            arr = arr.astype(np.float32)
            assert arr.shape == (C.N_TEST, C.H, C.W, C.T_OUT) and np.isfinite(arr).all()
            np.save(os.path.join(C.WORK, tag), arr)
        del st
    np.save(os.path.join(C.WORK, 'preds_resgru_s1337.npy'), tests['resgru'][SEEDS5.index(1337)].astype(np.float32))
    la, lr = np.log1p(et['afnov4']).ravel(), np.log1p(et['resgru']).ravel()
    res['test']['agreement'] = dict(corr_log1p=round(float(np.corrcoef(la, lr)[0, 1]), 5),
                                    mean_abs_log_ratio=round(float(np.abs(lr - la).mean()), 5))

    res['cost'] = cost
    res['checks'] = checks
    res['all_checks_pass'] = all(checks.values())
    figures(res, tgt, ens, msk, w)
    res.pop('_maps')
    res['minutes'] = round((time.time() - t_start) / 60, 1)
    json.dump(res, open(os.path.join(C.WORK, 'analysis.json'), 'w'), indent=1)
    print('  analysis.json and 4 figures written; checks:', 'all pass' if res['all_checks_pass'] else checks)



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


def net_dump(sdirs, stations_json, init_ckpt, stride=3):
    """Live network forecasts at the station cells for every `stride`-th training window (Dec to Aug), for the MOS."""
    t0 = time.time()
    if C.IS_KAGGLE:
        check_gpu()
    stats = rt_stats()
    months, sig = rt_load(stats)
    static = build_static(stats, np.mean(sig, axis=0))
    SD = st_load(sdirs, stations_json, stats, months)
    base = ResGRUUNet(C_BASE).to(DEVICE)
    base.load_state_dict(torch.load(init_ckpt, map_location='cpu', weights_only=False)['model'])
    ds = StationWindows(months, static, stats, 'val', SD, lag=3)
    ds.keys = [k for k in months if role_of(k) == 'train']
    ds.samples = []
    for k in ds.keys:
        gap = C.GAP if next_role(k) not in (None, 'train') else 0
        ds.samples += [(k, s) for s in range(0, months[k]['T'] - C.WIN - gap + 1, stride)]
    P, _ = st_predict(base, ds, SD, base=True)
    _, _, _, gs = st_obs_targets(ds, SD)
    np.savez_compressed(os.path.join(C.WORK, 'station_net_train.npz'), train_gs=gs, train_net=P.astype(np.float32),
                        locations=SD['locations'])
    print('saved station_net_train.npz', P.shape, round((time.time() - t0) / 60, 1), 'min', flush=True)


# %%
if __name__ == '__main__':
    import shutil
    C.RAW = os.path.join(find_dir('/kaggle/input', ['raw/DEC_25/cpm25.npy']), 'raw')
    C.MASKDIR = find_dir('/kaggle/input', ['ep_mask_DEC_25.npz'])
    C.WORKERS = 3
    tdir = find_dir('/kaggle/input', ['real_finetune_s42_best.pt', 'stats_real.npz'])
    shutil.copy(os.path.join(tdir, 'stats_real.npz'), os.path.join(C.WORK, 'stats_real.npz'))
    yr = find_dir('/kaggle/input', ['openaq_2025-12.jsonl', 'stations.json'])
    nov = find_dir('/kaggle/input', ['nov2026.jsonl'])
    net_dump([yr, nov], os.path.join(yr, 'stations.json'), os.path.join(tdir, 'real_finetune_s42_best.pt'))

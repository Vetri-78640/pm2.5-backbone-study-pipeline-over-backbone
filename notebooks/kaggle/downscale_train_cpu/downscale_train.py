"""Learned sharpening of coarse PM2.5 maps (statistical downscaling), trained on the WRF-Chem fields of the challenge.

The live forecast is built on CAMS PM2.5 (about 40 to 50 km, sampled on a 0.5 degree lattice and interpolated to the
140 x 124 grid), so it is smoother than the 25 km WRF-Chem fields the study network was trained on. This module learns,
from WRF-Chem, how coarse maps relate to the fine ones: the coarse input is made from a WRF-Chem frame with the same
operator the live pipeline applies to CAMS (blur, sample on the 0.5 degree lattice, interpolate back). The network adds a
log-space correction to the coarse map; a final step rescales the result so that it averages back to the input map.
The extra structure is learned from the 2016 simulation, not observed.

Everything that is fitted (normalization, climatology) comes from training hours only; validation hours are the tail
of each month, after a gap, as in the study.
"""
import os, sys, json, math, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import map_coordinates

H, W = 140, 124
LAT0, LON0, STEP = 6.5, 67.5, 0.5
NLAT, NLON = 65, 63
MONTHS = ['APRIL_16', 'JULY_16', 'OCT_16', 'DEC_16']
VAL_FRAC, GAP = 0.18, 12
CLIP = 6.0
SEASON = {12: 'DEC_16', 1: 'DEC_16', 2: 'DEC_16', 3: 'APRIL_16', 4: 'APRIL_16', 5: 'APRIL_16', 6: 'JULY_16', 7: 'JULY_16',
          8: 'JULY_16', 9: 'JULY_16', 10: 'OCT_16', 11: 'OCT_16'}
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def find_dir(root, must, depth=6):
    if not os.path.isdir(root):
        return None
    base = root.rstrip(os.sep).count(os.sep)
    for dp, dn, _ in os.walk(root):
        if all(os.path.exists(os.path.join(dp, m)) for m in must):
            return dp
        if dp.count(os.sep) - base >= depth:
            dn[:] = []
    return None


# ---------- geometry of the live operator
def lattice_to_grid_coords(lat2d, lon2d):
    """Fractional (row, col) of every lattice point in the model grid (Newton iterations on the 2-D coordinates)."""
    la = LAT0 + STEP * np.arange(NLAT)
    lo = LON0 + STEP * np.arange(NLON)
    tla, tlo = np.meshgrid(la, lo, indexing='ij')
    r = np.clip((tla - lat2d.min()) / (lat2d.max() - lat2d.min()) * (H - 1), 0, H - 1)
    c = np.clip((tlo - lon2d.min()) / (lon2d.max() - lon2d.min()) * (W - 1), 0, W - 1)
    samp = lambda A, rr, cc: map_coordinates(A, [rr, cc], order=1, mode='nearest')
    for _ in range(6):
        a, b = samp(lat2d, r, c), samp(lon2d, r, c)
        dlr = samp(lat2d, r + .5, c) - samp(lat2d, r - .5, c); dlc = samp(lat2d, r, c + .5) - samp(lat2d, r, c - .5)
        dor = samp(lon2d, r + .5, c) - samp(lon2d, r - .5, c); doc = samp(lon2d, r, c + .5) - samp(lon2d, r, c - .5)
        det = dlr * doc - dlc * dor
        el, eo = tla - a, tlo - b
        r = np.clip(r + (el * doc - dlc * eo) / det, 0, H - 1)
        c = np.clip(c + (dlr * eo - dor * el) / det, 0, W - 1)
    return r.astype(np.float32), c.astype(np.float32)


def norm_coords(r, c, hs, ws):
    return np.stack([c / (ws - 1) * 2 - 1, r / (hs - 1) * 2 - 1], -1).astype(np.float32)


class Degrade(nn.Module):
    """The live operator: Gaussian blur (the native CAMS cell), sample on the 0.5 degree lattice, interpolate back."""

    def __init__(self, lat2d, lon2d):
        super().__init__()
        r, c = lattice_to_grid_coords(lat2d, lon2d)
        self.register_buffer('to_lat', torch.from_numpy(norm_coords(r, c, H, W))[None])           # (1, 65, 63, 2)
        back_r = (lat2d - LAT0) / STEP
        back_c = (lon2d - LON0) / STEP
        self.register_buffer('to_grid', torch.from_numpy(norm_coords(np.clip(back_r, 0, NLAT - 1), np.clip(back_c, 0, NLON - 1), NLAT, NLON))[None])

    @staticmethod
    def blur(x, sigma):
        if sigma <= 0:
            return x
        k = int(math.ceil(3 * sigma))
        t = torch.arange(-k, k + 1, dtype=x.dtype, device=x.device)
        g = torch.exp(-t ** 2 / (2 * sigma ** 2)); g = g / g.sum()
        x = F.pad(x, (k, k, k, k), mode='replicate')
        x = F.conv2d(x, g.view(1, 1, 1, -1))
        return F.conv2d(x, g.view(1, 1, -1, 1))

    def forward(self, x, sigma):
        """x: (B, 1, H, W) raw PM2.5 -> (B, 1, H, W) coarse."""
        b = x.shape[0]
        y = self.blur(x, sigma)
        lat = F.grid_sample(y, self.to_lat.expand(b, -1, -1, -1), mode='bilinear', padding_mode='border', align_corners=True)
        return F.grid_sample(lat, self.to_grid.expand(b, -1, -1, -1), mode='bilinear', padding_mode='border', align_corners=True)


# ---------- network
class Block(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.a = nn.Conv2d(ci, co, 3, padding=1, bias=False); self.na = nn.GroupNorm(min(8, co), co)
        self.b = nn.Conv2d(co, co, 3, padding=1, bias=False); self.nb = nn.GroupNorm(min(8, co), co)
        self.skip = nn.Conv2d(ci, co, 1, bias=False) if ci != co else nn.Identity()

    def forward(self, x):
        return F.gelu(self.nb(self.b(F.gelu(self.na(self.a(x)))))) + self.skip(x)


class Sharpener(nn.Module):
    """Input (B, 5, H, W): coarse log map, fine climatology, coarse minus degraded climatology, latitude, longitude.
    Output: the log-space correction added to the coarse map."""

    def __init__(self, ci=5, ch=(32, 64, 128, 192)):
        super().__init__()
        self.e0 = Block(ci, ch[0]); self.e1 = Block(ch[0], ch[1]); self.e2 = Block(ch[1], ch[2]); self.e3 = Block(ch[2], ch[3])
        self.u2 = nn.ConvTranspose2d(ch[3], ch[2], 2, stride=2); self.d2 = Block(ch[2] * 2, ch[2])
        self.u1 = nn.ConvTranspose2d(ch[2], ch[1], 2, stride=2); self.d1 = Block(ch[1] * 2, ch[1])
        self.u0 = nn.ConvTranspose2d(ch[1], ch[0], 2, stride=2); self.d0 = Block(ch[0] * 2, ch[0])
        self.out = nn.Conv2d(ch[0], 1, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x):
        h, w = x.shape[-2:]
        ph, pw = (-h) % 8, (-w) % 8
        x = F.pad(x, (0, pw, 0, ph), mode='reflect')
        e0 = self.e0(x); e1 = self.e1(F.max_pool2d(e0, 2)); e2 = self.e2(F.max_pool2d(e1, 2)); e3 = self.e3(F.max_pool2d(e2, 2))
        d = self.d2(torch.cat([self.u2(e3), e2], 1)); d = self.d1(torch.cat([self.u1(d), e1], 1)); d = self.d0(torch.cat([self.u0(d), e0], 1))
        return self.out(d)[..., :h, :w]


def make_input(coarse_raw, clim_log, deg, sigma, lat_n, lon_n, mu, sd):
    """coarse_raw (B,1,H,W) raw PM2.5; clim_log (B,1,H,W) log1p fine climatology."""
    cl = (torch.log1p(coarse_raw) - mu) / sd
    cc = (clim_log - mu) / sd
    cdeg = (torch.log1p(deg(torch.expm1(clim_log), sigma)) - mu) / sd
    b = coarse_raw.shape[0]
    return torch.cat([cl, cc, torch.clamp(cl - cdeg, -CLIP, CLIP), lat_n.expand(b, -1, -1, -1), lon_n.expand(b, -1, -1, -1)], 1)


def sharpen(coarse_raw, clim_log, net, deg, sigma, lat_n, lon_n, mu, sd, consistent=True):
    """Sharpened raw PM2.5 for a batch of coarse maps. With consistent=True the result is rescaled so that, seen through the
    degradation operator, it equals the input map."""
    with torch.no_grad():
        x = make_input(coarse_raw, clim_log, deg, sigma, lat_n, lon_n, mu, sd)
        out = torch.expm1(torch.log1p(coarse_raw) + net(x).clamp(-3, 3)).clamp(min=0)
        if consistent:
            for _ in range(3):
                ratio = (deg(coarse_raw, sigma) + 1e-3) / (deg(out, sigma) + 1e-3)
                out = out * ratio.clamp(0.5, 2.0)
    return out


# ---------- data
def load_months(raw_dir):
    d = {}
    for m in MONTHS:
        d[m] = np.load(os.path.join(raw_dir, m, 'cpm25.npy')).astype(np.float32)
    ll = np.load(os.path.join(raw_dir, 'lat_long.npy')).astype(np.float32)
    return d, ll[..., 0], ll[..., 1]


def split_hours(T):
    v0 = T - int(T * VAL_FRAC)
    return np.arange(0, v0 - GAP), np.arange(v0, T)


def fit_stats(data):
    """Normalization and the per-month fine climatology, from training hours only."""
    logs, clim = [], {}
    for m, x in data.items():
        tr, _ = split_hours(x.shape[0])
        lx = np.log1p(x[tr])
        clim[m] = lx.mean(0).astype(np.float32)
        logs.append(lx.reshape(-1))
    allv = np.concatenate(logs)
    return float(allv.mean()), float(allv.std()), clim


def smooth_field(b, scale, rng, dev):
    """Random smooth (B,1,H,W) field with unit-ish amplitude, for level and bias augmentation."""
    g = torch.from_numpy(rng.normal(0, 1, (b, 1, H // scale + 2, W // scale + 2)).astype(np.float32)).to(dev)
    return F.interpolate(g, size=(H, W), mode='bilinear', align_corners=False)


def grad_mag(x):
    gy = x[..., 1:, :-1] - x[..., :-1, :-1]; gx = x[..., :-1, 1:] - x[..., :-1, :-1]
    return torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)


def power_ratio(a, b):
    """Mean power of a over mean power of b in the upper third of the wavenumbers (a, b: (N, H, W))."""
    fa = torch.fft.rfft2(a - a.mean((-2, -1), keepdim=True)).abs() ** 2
    fb = torch.fft.rfft2(b - b.mean((-2, -1), keepdim=True)).abs() ** 2
    ky = torch.fft.fftfreq(a.shape[-2], device=a.device)[:, None]; kx = torch.fft.rfftfreq(a.shape[-1], device=a.device)[None]
    k = torch.sqrt(ky ** 2 + kx ** 2)
    m = k > 0.17
    return float(fa[:, m].mean() / fb[:, m].mean())


def run(raw_dir, work, epochs=30, per_epoch=1500, batch=16, seed=42, sigmas=(0.6, 2.2)):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    os.makedirs(work, exist_ok=True)
    data, lat2d, lon2d = load_months(raw_dir)
    mu, sd, clim = fit_stats(data)
    deg = Degrade(lat2d, lon2d).to(DEVICE)
    lat_n = torch.from_numpy(((lat2d - lat2d.min()) / (lat2d.max() - lat2d.min()) * 2 - 1)[None, None].astype(np.float32)).to(DEVICE)
    lon_n = torch.from_numpy(((lon2d - lon2d.min()) / (lon2d.max() - lon2d.min()) * 2 - 1)[None, None].astype(np.float32)).to(DEVICE)
    net = Sharpener().to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = epochs * (per_epoch // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.15)
    tr_pool = [(m, int(t)) for m, x in data.items() for t in split_hours(x.shape[0])[0]]
    va_pool = [(m, int(t)) for m, x in data.items() for t in split_hours(x.shape[0])[1][::3]]
    clim_t = {m: torch.from_numpy(c)[None, None].to(DEVICE) for m, c in clim.items()}

    def batch_of(pool, idx):
        fine = torch.from_numpy(np.stack([data[pool[i][0]][pool[i][1]] for i in idx])[:, None]).to(DEVICE)
        cl = torch.cat([clim_t[pool[i][0]] for i in idx], 0)
        return fine, cl

    def loss_of(fine, cl, sigma, aug):
        if aug:
            b = fine.shape[0]
            lvl = torch.exp(0.25 * smooth_field(b, 40, rng, DEVICE) + 0.2 * torch.from_numpy(rng.normal(0, 1, (b, 1, 1, 1)).astype(np.float32)).to(DEVICE))
            fine = fine * lvl; cl = cl + torch.log(lvl)  # a level change moves the fine map and the climatology prior together
            cl = cl.clamp(min=0)
        coarse = deg(fine, sigma)
        x = make_input(coarse, cl, deg, sigma, lat_n, lon_n, mu, sd)
        pred_log = torch.log1p(coarse) + net(x).clamp(-3, 3)
        tgt = torch.log1p(fine)
        l1 = (pred_log - tgt).abs().mean()
        lg = (grad_mag(pred_log) - grad_mag(tgt)).abs().mean()
        pr = torch.expm1(pred_log).clamp(min=0)
        lc = (torch.log1p(deg(pr, sigma)) - torch.log1p(coarse)).abs().mean()
        return l1 + 0.5 * lg + 0.5 * lc, l1.detach(), lg.detach()

    log = []
    t0 = time.time(); best = 1e9
    for ep in range(epochs):
        net.train(); acc = []
        order = rng.permutation(len(tr_pool))[:per_epoch]
        for k in range(0, len(order) - batch + 1, batch):
            fine, cl = batch_of(tr_pool, order[k:k + batch])
            sigma = float(rng.uniform(*sigmas))
            loss, l1, lg = loss_of(fine, cl, sigma, True)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
            acc.append((float(loss.detach()), float(l1), float(lg)))
        net.eval(); vals = []
        with torch.no_grad():
            for k in range(0, len(va_pool), 32):
                fine, cl = batch_of(va_pool, list(range(k, min(k + 32, len(va_pool)))))
                vals.append(float(loss_of(fine, cl, 1.2, False)[1]))
        v = float(np.mean(vals))
        a = np.mean(acc, 0)
        log.append(dict(epoch=ep + 1, train_loss=float(a[0]), train_l1=float(a[1]), val_l1_log=v, minutes=round((time.time() - t0) / 60, 1)))
        print(log[-1], flush=True)
        if v < best:
            best = v
            torch.save({'model': net.state_dict(), 'mu': mu, 'sd': sd, 'epoch': ep + 1}, os.path.join(work, 'sharpener.pt'))
    ck = torch.load(os.path.join(work, 'sharpener.pt'), map_location=DEVICE, weights_only=False)
    net.load_state_dict(ck['model']); net.eval()
    np.savez(os.path.join(work, 'sharpener_clim.npz'), lat=lat2d, lon=lon2d, mu=mu, sd=sd, **clim)

    # validation: coarse input vs sharpened, against the true fine field, at three blur levels
    res = {}
    for sigma in (0.7, 1.2, 2.0):
        rows = []
        for k in range(0, len(va_pool), 32):
            fine, cl = batch_of(va_pool, list(range(k, min(k + 32, len(va_pool)))))
            coarse = deg(fine, sigma)
            sh = sharpen(coarse, cl, net, deg, sigma, lat_n, lon_n, mu, sd, consistent=True)
            sh_nc = sharpen(coarse, cl, net, deg, sigma, lat_n, lon_n, mu, sd, consistent=False)
            rows.append((fine.cpu(), coarse.cpu(), sh.cpu(), sh_nc.cpu(), deg(sh, sigma).cpu(), cl.cpu()))
        fine, coarse, sh, sh_nc, shdeg = (torch.cat([r[i] for r in rows]) for i in range(5))
        lf, lc, ls = torch.log1p(fine), torch.log1p(coarse), torch.log1p(sh)
        mae = lambda p: float((p - fine).abs().mean()); rmse = lambda p: float(((p - fine) ** 2).mean().sqrt())
        res[f'sigma_{sigma}'] = dict(
            log_mae=dict(coarse=float((lc - lf).abs().mean()), sharpened=float((ls - lf).abs().mean())),
            mae=dict(coarse=mae(coarse), sharpened=mae(sh)), rmse=dict(coarse=rmse(coarse), sharpened=rmse(sh)),
            gradient_ratio_to_truth=dict(coarse=float(grad_mag(lc).mean() / grad_mag(lf).mean()), sharpened=float(grad_mag(ls).mean() / grad_mag(lf).mean())),
            high_wavenumber_power_ratio_to_truth=dict(coarse=power_ratio(lc[:, 0], lf[:, 0]), sharpened=power_ratio(ls[:, 0], lf[:, 0])),
            consistency_mean_rel_error=float(((shdeg - coarse).abs() / (coarse + 1)).mean()),
            consistency_p99_rel_error=float(torch.quantile(((shdeg - coarse).abs() / (coarse + 1)).flatten()[::7], 0.99)),
            mean_ratio_sharpened_to_coarse=float(sh.mean() / coarse.mean()),
            max_ratio_sharpened_to_truth=float(sh.amax((-2, -1)).mean() / fine.amax((-2, -1)).mean()))
        print(sigma, json.dumps(res[f'sigma_{sigma}']), flush=True)
    json.dump(dict(epochs=epochs, per_epoch=per_epoch, best_val_l1_log=best, train_months=MONTHS, results=res, log=log, mu=mu, sd=sd),
              open(os.path.join(work, 'sharpener_results.json'), 'w'), indent=1)
    return res


if __name__ == '__main__' and False:
    raw = sys.argv[1] if len(sys.argv) > 1 else os.path.join(find_dir('/kaggle/input', ['raw/APRIL_16/cpm25.npy']) or '.', 'raw')
    run(raw, sys.argv[2] if len(sys.argv) > 2 else '/kaggle/working')


if __name__ == '__main__':
    raw = os.path.join(find_dir('/kaggle/input', ['raw/APRIL_16/cpm25.npy']), 'raw')
    torch.set_num_threads(4)
    run(raw, '/kaggle/working', epochs=25, per_epoch=1200)

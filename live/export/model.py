"""ResGRU-UNet PM2.5 forecaster retrained on real GFS and CAMS data: network, input features and forecast.

The network and the feature code are taken unchanged from the study pipeline
(src/study.py in https://github.com/Vetri-78640/pm2.5-backbone-study-pipeline-over-backbone).
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

FEATS = ['cpm25', 'q2', 't2', 'u10', 'v10', 'pblh', 'psfc', 'swdown', 'rain']
LOG_FEATS = {'cpm25', 'rain'}
H, W, T_IN, T_OUT, C_IN, N_PRE, CLIP = 140, 124, 10, 16, 20, 12, 10.0


class ConvBlock(nn.Module):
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


class ConvGRUCell(nn.Module):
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


class ResGRUUNet(nn.Module):
    def __init__(self, c_in=C_IN, t_in=T_IN, t_out=T_OUT, enc=(64, 128, 256), gru_hidden=256,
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

    @staticmethod
    def _crop(x, ref):
        return x[:, :, :ref.shape[2], :ref.shape[3]]

    def forward(self, x, last_log):
        B, Ch, T, Hh, Ww = x.shape
        x = x.reshape(B, Ch * T, Hh, Ww)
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


def _derived(a):
    ws = np.sqrt(a['u10'] ** 2 + a['v10'] ** 2)
    vent = np.log1p(a['pblh'] * ws)
    logc = np.log1p(a['cpm25'])
    adv = -(a['u10'] * np.gradient(logc, axis=2) + a['v10'] * np.gradient(logc, axis=1))
    return ws, vent, adv


def estimate_start_hour(sw_seq, t2_seq, sw_prof, t2_prof):
    best, bh = 1e18, 0
    t2c = t2_seq - t2_seq.mean()
    for h0 in range(24):
        idx = (h0 + np.arange(T_IN)) % 24
        e_sw = ((sw_seq - sw_prof[idx]) ** 2).mean() / (sw_prof.max() ** 2)
        tpl = t2_prof[idx] - t2_prof[idx].mean()
        e_t2 = ((t2c - tpl) ** 2).mean() / max(t2_prof.std() ** 2, 1e-6)
        e = 24 * e_sw + e_t2
        if e < best:
            best, bh = e, h0
    return bh


def build_input(raw, stats, static, start_hour=None):
    """raw: dict of the 9 fields, each (10, 140, 124) in the units of the challenge data.
    Returns the (20, 10, 140, 124) input, the last log1p(PM2.5) map and the start hour used."""
    raw = {f: np.asarray(raw[f], np.float32) for f in FEATS}
    feats = np.empty((T_IN, N_PRE, H, W), np.float16)
    for i, f in enumerate(FEATS):
        x = np.log1p(raw[f]) if f in LOG_FEATS else raw[f]
        feats[:, i] = np.clip((x - stats['mean'][i]) / stats['std'][i], -CLIP, CLIP).astype(np.float16)
    for i, x in zip(range(9, 12), _derived(raw)):
        feats[:, i] = np.clip((x - stats['mean'][i]) / stats['std'][i], -CLIP, CLIP).astype(np.float16)
    if start_hour is None:
        start_hour = estimate_start_hour(raw['swdown'].mean(axis=(1, 2)), raw['t2'].mean(axis=(1, 2)),
                                         stats['sw_prof'], stats['t2_prof'])
    h0 = int(start_hour)
    logw = np.log1p(raw['cpm25'])
    hrs = (h0 + np.arange(T_IN)) % 24
    x = np.empty((C_IN, T_IN, H, W), np.float32)
    x[:N_PRE] = feats.astype(np.float32).transpose(1, 0, 2, 3)
    x[12] = np.clip(np.diff(logw, axis=0, prepend=logw[:1]) / stats['dpm_std'], -CLIP, CLIP)
    x[13] = np.sin(2 * np.pi * hrs / 24)[:, None, None]
    x[14] = np.cos(2 * np.pi * hrs / 24)[:, None, None]
    x[15] = np.clip((logw - stats['clim24'][hrs]) / stats['std'][0], -CLIP, CLIP)
    x[16:20] = static[:, None]
    return x, logw[-1], h0


class Forecaster:
    """Loads the network and forecasts 16 hours of PM2.5 (ug/m3) from 10 input hours."""

    def __init__(self, folder, device='cpu'):
        self.device = torch.device(device)
        z = np.load(os.path.join(folder, 'stats.npz'))
        self.stats = {k: z[k] for k in z.files}
        self.static = np.load(os.path.join(folder, 'static.npy'))
        self.scales = np.load(os.path.join(folder, 'horizon_scales.npy'))
        m = ResGRUUNet().to(self.device).eval()
        m.load_state_dict(load_file(os.path.join(folder, 'resgru_real.safetensors')))
        self.nets = [m]

    @torch.no_grad()
    def __call__(self, raw, calibrate=False, start_hour=None):
        """start_hour is the UTC hour of the first input hour. Returns (16, 140, 124) forecast in ug/m3 and the start hour used."""
        x, last_log, h0 = build_input(raw, self.stats, self.static, start_hour)
        x = torch.from_numpy(x)[None].to(self.device)
        ll = torch.from_numpy(np.ascontiguousarray(last_log))[None].to(self.device)
        p = np.zeros((T_OUT, H, W), np.float32)
        for m in self.nets:
            p += F.relu(torch.expm1(m(x, ll).float().clamp(max=13.0)))[0].cpu().numpy() / len(self.nets)
        if calibrate:
            p = p * self.scales[:, None, None]
        return p.astype(np.float32), h0

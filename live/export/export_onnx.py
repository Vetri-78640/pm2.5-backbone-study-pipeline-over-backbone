"""Export the feature pipeline and the five networks to ONNX and check them against model.py."""
import os, sys
import numpy as np
import torch
import torch.nn as nn
import onnxruntime as ort

H_ = sys.argv[1]
R = H_ + '/repo'
OUT = R + '/onnx'
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, R)
import model as M

fc = M.Forecaster(R)
st = fc.stats


def grad(x, dim):
    """np.gradient along dim (central inside, one-sided at the edges)."""
    n = x.shape[dim]
    a = x.narrow(dim, 0, 1); b = x.narrow(dim, 1, 1)
    y = x.narrow(dim, n - 2, 1); z = x.narrow(dim, n - 1, 1)
    mid = (x.narrow(dim, 2, n - 2) - x.narrow(dim, 0, n - 2)) / 2
    return torch.cat([b - a, mid, z - y], dim)


class Features(nn.Module):
    """raw (9, 10, 140, 124) and start_hour (int64 scalar, or -1 to estimate) -> x (1, 20, 10, 140, 124),
    last_log (1, 140, 124), hour (int64)."""

    def __init__(self):
        super().__init__()
        f = lambda a: torch.tensor(np.asarray(a, np.float32))
        self.register_buffer('mean', f(st['mean']))
        self.register_buffer('std', f(st['std']))
        self.register_buffer('clim24', f(st['clim24']))
        self.register_buffer('dpm_std', f(st['dpm_std']))
        self.register_buffer('sw_prof', f(st['sw_prof']))
        self.register_buffer('t2_prof', f(st['t2_prof']))
        self.register_buffer('static', f(fc.static))
        idx = (torch.arange(24)[:, None] + torch.arange(M.T_IN)[None]) % 24
        self.register_buffer('idx', idx)

    def forward(self, raw, start_hour):
        cl = M.CLIP
        cpm, q2, t2, u, v, pblh, psfc, sw, rain = [raw[i] for i in range(9)]
        logc = torch.log1p(cpm)
        base = [logc, q2, t2, u, v, pblh, psfc, sw, torch.log1p(rain)]
        ws = torch.sqrt(u * u + v * v)
        vent = torch.log1p(pblh * ws)
        adv = -(u * grad(logc, 2) + v * grad(logc, 1))
        chans = base + [ws, vent, adv]
        feats = torch.stack([torch.clamp((c - self.mean[i]) / self.std[i], -cl, cl) for i, c in enumerate(chans)], 0)
        feats = feats.half().float()
        # start hour: same objective as estimate_start_hour, argmin over 24 candidates
        sws = sw.mean(dim=(1, 2)); t2s = t2.mean(dim=(1, 2))
        t2c = t2s - t2s.mean()
        swp = self.sw_prof[self.idx]
        tp = self.t2_prof[self.idx]
        tpl = tp - tp.mean(dim=1, keepdim=True)
        e_sw = ((sws[None] - swp) ** 2).mean(1) / (self.sw_prof.max() ** 2)
        e_t2 = ((t2c[None] - tpl) ** 2).mean(1) / torch.clamp(self.t2_prof.var(unbiased=False), min=1e-6)
        est = torch.argmin(24 * e_sw + e_t2)
        h0 = torch.where(start_hour >= 0, start_hour, est)
        hrs = self.idx[h0]
        dpm = torch.clamp(torch.cat([torch.zeros_like(logc[:1]), logc[1:] - logc[:-1]], 0) / self.dpm_std, -cl, cl)
        ang = 2 * torch.pi * hrs.float() / 24
        hs = torch.sin(ang)[:, None, None].expand(M.T_IN, M.H, M.W)
        hc = torch.cos(ang)[:, None, None].expand(M.T_IN, M.H, M.W)
        anom = torch.clamp((logc - self.clim24[hrs]) / self.std[0], -cl, cl)
        stat = self.static[:, None].expand(4, M.T_IN, M.H, M.W)
        x = torch.cat([feats, dpm[None], hs[None], hc[None], anom[None], stat], 0)
        return x[None], logc[-1][None], h0


class CeilAvg(nn.Module):
    """AvgPool2d(2, ceil_mode=True) as PyTorch computes it: edge windows divide by their in-bounds cells."""

    def forward(self, x):
        h, w = x.shape[-2], x.shape[-1]
        ph, pw = h % 2, w % 2
        s = nn.functional.avg_pool2d(nn.functional.pad(x, (0, pw, 0, ph)), 2) * 4
        c = nn.functional.avg_pool2d(nn.functional.pad(torch.ones(1, 1, h, w, dtype=x.dtype), (0, pw, 0, ph)), 2) * 4
        return s / c


t = torch.randn(2, 8, 35, 31)
print('CeilAvg vs AvgPool2d(ceil_mode) max diff', float((CeilAvg()(t) - nn.AvgPool2d(2, ceil_mode=True)(t)).abs().max()))


def stack(raw):
    return np.stack([np.asarray(raw[f], np.float32) for f in M.FEATS])


ex = dict(np.load(R + '/example_input.npz'))
rng = np.random.default_rng(1)
pert = {f: (v * rng.uniform(0.5, 1.5, v.shape)).astype(np.float32) if f not in ('u10', 'v10', 't2')
        else (v + rng.normal(0, 2, v.shape)).astype(np.float32) for f, v in ex.items()}

feat = Features().eval()
raw0 = torch.from_numpy(stack(ex))
torch.onnx.export(feat, (raw0, torch.tensor(-1, dtype=torch.int64)), OUT + '/features.onnx',
                  input_names=['raw', 'start_hour'], output_names=['x', 'last_log', 'hour'],
                  opset_version=17, dynamo=False)
sf = ort.InferenceSession(OUT + '/features.onnx')
for name, raw in (('example', ex), ('perturbed', pert)):
    for sh in (-1, 13):
        x_ref, ll_ref, h_ref = M.build_input(raw, st, fc.static, None if sh < 0 else sh)
        x, ll, h = sf.run(None, {'raw': stack(raw), 'start_hour': np.array(sh, np.int64)})
        print(f'features {name} start_hour={sh}: hour {int(h)} vs {h_ref}, x max diff {np.abs(x[0] - x_ref).max():.2e}, '
              f'last_log diff {np.abs(ll[0] - ll_ref).max():.2e}')

xs, lls, _ = sf.run(None, {'raw': stack(ex), 'start_hour': np.array(-1, np.int64)})
for s, net in (('real', fc.nets[0]),):
    net.pool2 = CeilAvg()
    path = f'{OUT}/resgru_{s}.onnx'
    torch.onnx.export(net, (torch.from_numpy(xs), torch.from_numpy(lls)), path,
                      input_names=['x', 'last_log'], output_names=['log_forecast'], opset_version=17, dynamo=False)
    print('exported', os.path.basename(path), round(os.path.getsize(path) / 1e6, 1), 'MB')

nets = [ort.InferenceSession(f'{OUT}/resgru_real.onnx')]
for name, raw in (('example', ex), ('perturbed', pert)):
    fc0 = M.Forecaster(R)
    ref, _ = fc0(raw, calibrate=False)
    x, ll, _ = sf.run(None, {'raw': stack(raw), 'start_hour': np.array(-1, np.int64)})
    p = np.zeros_like(ref)
    for n in nets:
        lf = n.run(None, {'x': x, 'last_log': ll})[0][0]
        p += np.maximum(np.expm1(np.minimum(lf, 13.0)), 0) / len(nets)
    print(f'onnx forecast {name}: max abs diff {np.abs(p - ref).max():.3e}, relative {np.abs(p - ref).max() / ref.max():.2e}')

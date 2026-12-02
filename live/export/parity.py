import sys, os, numpy as np, torch
sys.path.insert(0, '/Users/vetri/Downloads/Personal_Project/Code4CleanAir/pm2.5-backbone-study-pipeline-over-backbone/src')
import study as S
sys.path.insert(0, 'repo'); import model as M
rng = np.random.default_rng(3)
fc = M.Forecaster('repo')
st = fc.stats
C = S.C
# plausible raw input from the real-data stats
ex = {}
for i, f in enumerate(M.FEATS):
    m = st['mean'][i]; sd = st['std'][i]
    x = m[None] + sd[None] * rng.normal(0, 1, (10, M.H, M.W)).astype(np.float32)
    ex[f] = (np.expm1(x) if f in M.LOG_FEATS else x).clip(0 if f in ('cpm25','rain','swdown','pblh','q2') else -1e9).astype(np.float32)
for h0 in (0, 13, 21):
    arrs = {f: ex[f] for f in M.FEATS}
    feats = S.normalize_feats(arrs, st)
    x = np.empty((C.C_IN, C.T_IN, C.H, C.W), np.float32)
    x[:C.N_PRE] = feats.astype(np.float32).transpose(1, 0, 2, 3)
    dpm, anom = S.window_channels(np.log1p(ex['cpm25']), h0, st)
    x[12] = dpm; hs, hc = S.hour_channels(h0); x[13] = hs[:, None, None]; x[14] = hc[:, None, None]; x[15] = anom
    x[16:20] = fc.static[:, None]
    xm, ll, hh = M.build_input(ex, st, fc.static, h0)
    net = S.ResGRUUNet(C.C_IN).eval()
    ck = torch.load('../kout/real_finetune_s42_best.pt', map_location='cpu', weights_only=False)
    net.load_state_dict(ck['model'])
    with torch.no_grad():
        a = net(torch.from_numpy(x)[None], torch.from_numpy(np.log1p(ex['cpm25'][-1]))[None]).float().clamp(max=13)
        pa = torch.relu(torch.expm1(a))[0].numpy()
    pb, _ = fc(ex, start_hour=h0)
    print(f'h0={h0}: input max diff {np.abs(xm - x).max():.2e}; forecast max diff {np.abs(pa - pb).max():.2e} (range {pb.min():.1f}-{pb.max():.1f})')

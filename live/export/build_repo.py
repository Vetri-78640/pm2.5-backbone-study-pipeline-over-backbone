import sys, os, shutil, numpy as np, torch
from safetensors.torch import save_file
sys.path.insert(0, '/Users/vetri/Downloads/Personal_Project/Code4CleanAir/pm2.5-backbone-study-pipeline-over-backbone/src')
import study as S
T = '/Users/vetri/.claude/jobs/d40fac9d/tmp'
R = T + '/hfv4/repo'
st = np.load(T + '/kout/stats_real.npz'); stats = {k: st[k] for k in st.files}
train = ['DEC_25','JAN_26','FEB_26','MAR_26','APR_26','MAY_26','JUN_26','JUL_26','AUG_26']
sig = [np.load(f'{T}/kmask/ep_mask_{m}.npz')['sigma'] for m in train]
static = S.build_static(stats, np.mean(sig, axis=0))
np.save(R + '/static.npy', static)
np.savez(R + '/stats.npz', **stats)
ck = torch.load(T + '/kout/real_finetune_s42_best.pt', map_location='cpu', weights_only=False)
print('ckpt keys', list(ck.keys())[:8])
sd = {k: v.contiguous().float() for k, v in ck['model'].items()}
save_file(sd, R + '/resgru_real.safetensors')
print('static', static.shape, [float(static[i].mean().round(3)) for i in range(4)], 'params', sum(v.numel() for v in sd.values()))

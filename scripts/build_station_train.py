"""Build the Kaggle kernel that post-trains the live network with station readings as input (src/stationtrain.py).
Output: notebooks/kaggle/station_train/ with the script and kernel-metadata.json. GPU kernel."""
import json, os
import build_notebooks as B
import build_real as R

HERE = os.path.join(B.HERE, '..')
d = os.path.join(HERE, 'notebooks', 'kaggle', 'station_train')
os.makedirs(d, exist_ok=True)
ana = R.rd('src/analysis.py').replace("\n\nif __name__ == '__main__':\n    analyze()", '')
src = '\n\n'.join([R.study(), ana, R.rd('src/realtrain.py'), R.rd('src/stationtrain.py')])
run = '''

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
    station_run([yr, nov], os.path.join(yr, 'stations.json'), os.path.join(tdir, 'real_finetune_s42_best.pt'),
                os.path.join(yr, 'station_correction.json'))
'''
code = src + run
compile(code, 'station_train', 'exec')
open(os.path.join(d, 'station_train.py'), 'w').write(code)
m = R.meta('code4cleanair-station-train', 'Code4CleanAir Station Train', 'station_train.py', True,
           [R.ASM_K, R.MASK_K, 'imvetri0/code4cleanair-real-data-train'],
           ['imvetri0/openaq-india-nov-2026', 'imvetri0/openaq-india-2025-12-to-2026-10'])
json.dump(m, open(os.path.join(d, 'kernel-metadata.json'), 'w'), indent=2)
print('built', d, len(code.splitlines()), 'lines')

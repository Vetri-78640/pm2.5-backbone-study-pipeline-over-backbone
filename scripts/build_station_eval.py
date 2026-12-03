"""Build the Kaggle kernel that scores the real-data model against OpenAQ stations (src/station_eval.py).
Output: notebooks/kaggle/station_eval/ with the script and kernel-metadata.json. CPU kernel (no GPU queue)."""
import json, os
import build_notebooks as B
import build_real as R

HERE = os.path.join(B.HERE, '..')
d = os.path.join(HERE, 'notebooks', 'kaggle', 'station_eval')
os.makedirs(d, exist_ok=True)
ana = R.rd('src/analysis.py').replace("\n\nif __name__ == '__main__':\n    analyze()", '')
src = '\n\n'.join([R.study(), ana, R.rd('src/realtrain.py'), R.rd('src/station_eval.py')])
run = '''

# %%
if __name__ == '__main__':
    import shutil
    C.RAW = os.path.join(find_dir('/kaggle/input', ['raw/DEC_25/cpm25.npy']), 'raw')
    C.MASKDIR = find_dir('/kaggle/input', ['ep_mask_DEC_25.npz'])
    C.WORKERS = 2
    tdir = find_dir('/kaggle/input', ['real_finetune_s42_best.pt', 'stats_real.npz'])
    shutil.copy(os.path.join(tdir, 'stats_real.npz'), os.path.join(C.WORK, 'stats_real.npz'))
    sdir = find_dir('/kaggle/input', ['nov2026.jsonl'])
    station_eval(os.path.join(sdir, 'nov2026.jsonl'), os.path.join(tdir, 'real_finetune_s42_best.pt'), C.WORK)
'''
code = src + run
compile(code, 'station_eval', 'exec')
open(os.path.join(d, 'station_eval.py'), 'w').write(code)
json.dump(R.meta('code4cleanair-station-eval', 'Code4CleanAir Station Eval', 'station_eval.py', False,
                 [R.ASM_K, R.MASK_K, 'imvetri0/code4cleanair-real-data-train'], ['imvetri0/openaq-india-nov-2026']),
          open(os.path.join(d, 'kernel-metadata.json'), 'w'), indent=2)
print('built', d)

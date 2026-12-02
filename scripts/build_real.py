"""Build the Kaggle kernels of the real-data retraining: assemble (regrid GFS and CAMS), masks (STL per month) and
train (fine-tune and from scratch, with baselines). Output: kaggle/realdata_<stage>/ with the script and kernel-metadata.json.
"""
import json, os
import build_notebooks as B

HERE = os.path.join(B.HERE, '..')
KROOT = os.path.join(HERE, 'notebooks', 'kaggle')
CUT = "\n\nif __name__ == '__main__':\n    main()\n"
CAMS_DS = 'imvetri0/cams-pm25-india-2025-12-to-2026-11'
GFS_K, ASM_K, MASK_K = ('imvetri0/code4cleanair-real-data-gfs', 'imvetri0/code4cleanair-real-data-assemble',
                        'imvetri0/code4cleanair-real-data-masks')


def rd(p):
    return open(os.path.join(HERE, p)).read()


def study():
    s = rd('src/study.py')
    assert s.endswith(CUT)
    return s[:-len(CUT)]


def meta(slug, title, code, gpu, kernels, datasets=(), models=(), internet=False):
    m = {'id': f'{B.USER}/{slug}', 'title': title, 'code_file': code, 'language': 'python', 'kernel_type': 'script',
         'is_private': True, 'enable_gpu': gpu, 'enable_tpu': False, 'enable_internet': internet,
         'dataset_sources': list(datasets), 'competition_sources': [], 'kernel_sources': list(kernels), 'model_sources': list(models)}
    if gpu:
        m['machine_shape'] = 'NvidiaTeslaT4'
    return m


def write(stage, code, m):
    d = os.path.join(KROOT, f'realdata_{stage}')
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, m['code_file']), 'w').write(code)
    json.dump(m, open(os.path.join(d, 'kernel-metadata.json'), 'w'), indent=2)
    compile(code, stage, 'exec')
    print(stage, '->', d, f'({len(code.splitlines())} lines)', m['id'])


def assemble():
    build = rd('live/realdata_build.py').replace("if __name__ == '__main__':\n    main()\n", '')
    run = '''
import sys
G = find_dir('/kaggle/input', ['gfs_202512.npz'])
A = find_dir('/kaggle/input', ['cams_pm25_2025-12_to_2026-11.nc'])
sys.argv = ['x', G, A, os.path.join(A, 'grid.npz'), '/kaggle/working']
main()
'''
    helper = '''import os, sys, subprocess
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'netCDF4'], check=True)


def find_dir(root, must, depth=6):
    base = root.rstrip(os.sep).count(os.sep)
    for dp, dn, _ in os.walk(root):
        if all(os.path.exists(os.path.join(dp, m)) for m in must):
            return dp
        if dp.count(os.sep) - base >= depth:
            dn[:] = []
    return None

'''
    write('assemble', helper + build + run,
          meta('code4cleanair-real-data-assemble', 'Code4CleanAir Real Data Assemble', 'realdata_assemble.py', False, [GFS_K], [CAMS_DS], internet=True))


def masks():
    run = '''

# %%
# STL episode masks, one month at a time (training months by themselves, so no leak across roles)
C.RAW = os.path.join(find_dir('/kaggle/input', ['raw/DEC_25/cpm25.npy']), 'raw')
for month in ['DEC_25', 'JAN_26', 'FEB_26', 'MAR_26', 'APR_26', 'MAY_26', 'JUN_26', 'JUL_26', 'AUG_26', 'SEP_26', 'OCT_26', 'NOV_26']:
    if os.path.exists(os.path.join(C.WORK, f'ep_mask_{month}.npz')):
        continue
    episode_masks(month)
print('done')
'''
    write('masks', study() + run, meta('code4cleanair-real-data-masks', 'Code4CleanAir Real Data Masks', 'realdata_masks.py', False, [ASM_K]))


def train(dry=False):
    ana = rd('src/analysis.py').replace("\n\nif __name__ == '__main__':\n    analyze()", '')
    src = '\n\n'.join([study(), ana, rd('src/realtrain.py')])
    run = '''

# %%
if __name__ == '__main__':
    C.RAW = os.path.join(find_dir('/kaggle/input', ['raw/DEC_25/cpm25.npy']), 'raw')
    C.MASKDIR = find_dir('/kaggle/input', ['ep_mask_DEC_25.npz'])
    real_run(old_model_dir=find_dir('/kaggle/input', ['predict.py', 'stats.npz']))
'''
    write('train', src + run, meta('code4cleanair-real-data-train', 'Code4CleanAir Real Data Train', 'realdata_train.py', True,
                                   [ASM_K, MASK_K, 'imvetri0/code4cleanair-leak-free-resgru-seeds-42-1337-1-2-3',
                                    'imvetri0/code4cleanair-backbone-study-leak-check'],
                                   models=['imvetri0/resgru-unet-pm25/PyTorch/default/3']))


if __name__ == '__main__':
    assemble()
    masks()
    train()

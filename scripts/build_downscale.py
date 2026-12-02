"""Build the Kaggle kernel that trains the learned sharpener (src/downscale.py) on the WRF-Chem fields.
Output: notebooks/kaggle/downscale_train/ with the script and kernel-metadata.json."""
import json, os
import build_notebooks as B

HERE = os.path.join(B.HERE, '..')
d = os.path.join(HERE, 'notebooks', 'kaggle', 'downscale_train')
os.makedirs(d, exist_ok=True)
code = open(os.path.join(HERE, 'src', 'downscale.py')).read()
code = code.replace("if __name__ == '__main__':", "if __name__ == '__main__' and False:")
code += '''

if __name__ == '__main__':
    raw = os.path.join(find_dir('/kaggle/input', ['raw/APRIL_16/cpm25.npy']), 'raw')
    run(raw, '/kaggle/working', epochs=40)
'''
compile(code, 'downscale_train', 'exec')
open(os.path.join(d, 'downscale_train.py'), 'w').write(code)
json.dump({'id': f'{B.USER}/code4cleanair-downscale-train', 'title': 'Code4CleanAir Downscale Train', 'code_file': 'downscale_train.py',
           'language': 'python', 'kernel_type': 'script', 'is_private': True, 'enable_gpu': True, 'enable_tpu': False,
           'enable_internet': False, 'dataset_sources': [], 'competition_sources': ['anrf-aise-hack-phase-2-theme-2-pollution-forecasting-iitd'],
           'kernel_sources': [], 'model_sources': [], 'machine_shape': 'NvidiaTeslaT4'}, open(os.path.join(d, 'kernel-metadata.json'), 'w'), indent=2)
print('built', d)

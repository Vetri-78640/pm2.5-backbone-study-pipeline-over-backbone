"""Build the leak-free retraining notebooks: ResGRU-UNet and AFNO V4, seeds 42, 1337, 1, 2, 3,
same code and recipe as the 5-seed runs, with C.CLEAN_STL = True (STL spread channel and
training episode masks from training hours only, from the leak-check output).
AFNO V4 is split over two notebooks to fit the session limit.
Output: kaggle/clean_<part>/<slug>.ipynb and kernel-metadata.json.
"""
import json, os, re
import build_notebooks as B

PARTS = {'resgru': ('resgru', [42, 1337, 1, 2, 3]), 'afnov4_a': ('afnov4', [42, 1337, 1]),
         'afnov4_b': ('afnov4', [2, 3])}
LEAK_KERNEL = 'imvetri0/code4cleanair-backbone-study-leak-check'
FAM = {
    'resgru': dict(title='ResGRU-UNet', short='ResGRU', arch=B.MODELS['resgru']['arch']),
    'afnov4': dict(title='AFNO V4', short='AFNO V4',
                   arch=('The AFNO V4 network (`AFNOv4`, the class used in every pipeline check): '
                         'per-hour U-Net encoder, 1 AFNO block at 35x31, 6 at 18x16, a SimVP-style '
                         'temporal translator 10 -> 16 hours, 2 AFNO blocks per lead hour, U-Net '
                         'decoder with [last hour, mean] skips. 6.98M parameters.')),
}
HEADER = [
    ('# | seed | 42, one run |',
     '# | seeds | {seeds} in this notebook, leak-free STL inputs |'),
    ('# **Reference (not retrained):**', '# **Round-one reference (not retrained):**'),
    ('# **Decision rule (fixed before training):**', '# **Round-one decision rule:**'),
]
LOOP = """

# %% [markdown]
# ## 9. Seed loop, leak-free STL inputs
#
# C.CLEAN_STL = True: the STL residual spread channel and the training episode masks come
# from robust STL on the training hours of each month only (leak-check output). Validation
# is scored with the official full-month masks, as before.
#
# Seeds {seeds_txt}, one after another, each with the full phase A of
# section 6. After each seed, `summary.json` and `preds.npy` are renamed with the seed
# (`summary_s<seed>.json`, `preds_s<seed>.npy`); checkpoints are already named by seed.
# If the session stops, attach this output as an input and run again: finished seeds
# are skipped and an interrupted seed resumes from its last epoch.

# %%
SEEDS = {seeds}
C.CLEAN_STL = True


def run_seeds():
    if C.IS_KAGGLE and not C.CLEAN_DIR:
        raise RuntimeError('leak-check output not found: attach {leak} as input')
    for s in SEEDS:
        C.SEED = s
        if C.IS_KAGGLE:
            C.RESUME_DIR = find_dir('/kaggle/input', [f'{{BACKBONE}}_s{{s}}_phaseA_last.pt'])
        main()
        for f in ('summary.json', 'preds.npy'):
            src = os.path.join(C.WORK, f)
            if os.path.exists(src):
                base, ext = os.path.splitext(f)
                os.replace(src, os.path.join(C.WORK, f'{{base}}_s{{s}}{{ext}}'))
        print(f'seed {{s}} finished')


if __name__ == '__main__':
    run_seeds()
"""


def source(bb, seeds):
    s = open(B.SRC).read()
    for a, b in HEADER:
        assert s.count(a) == 1, a
        s = s.replace(a, b.format(seeds=', '.join(map(str, seeds))))
    s = re.sub(r"^BACKBONE = '[a-z0-9]+'", f"BACKBONE = '{bb}'", s, count=1, flags=re.M)
    s = re.sub(r'^SEED = 42 ', f'SEED = {seeds[0]} ', s, count=1, flags=re.M)
    tail = "\n\nif __name__ == '__main__':\n    main()\n"
    assert s.endswith(tail)
    return s[:-len(tail)] + LOOP.format(seeds=seeds, seeds_txt=', '.join(map(str, seeds)), leak=LEAK_KERNEL)


def build(part):
    bb, seeds = PARTS[part]
    f = FAM[bb]
    st = ', '.join(map(str, seeds))
    title = f'Code4CleanAir Leak-Free {f["short"]} Seeds {"-".join(map(str, seeds))}'
    assert len(title) <= 50, title
    summary = (f'Seeds {st} of **{f["title"]}**, retrained with the code and recipe of the 5-seed runs '
               '(phase A only, no post-processing), but with leak-free STL inputs: the spread channel and '
               'the training episode masks use training hours only.')
    notes = f'**{f["title"]} in this notebook**\n# \n# {f["arch"]}'
    src = source(bb, seeds)
    out = []
    for kind, text in B.cells_of(src):
        if kind == 'code' and text.startswith('# BACKBONE-CELL:'):
            first, _, rest = text.partition('\n')
            if bb not in first.split(':', 1)[1].split():
                continue
            text = rest
        if kind == 'markdown':
            text = (text.replace('{{TITLE}}', f'leak-free retraining, {f["title"]} seeds {st}').replace('{{SUMMARY}}', summary)
                    .replace('{{ARCH}}', f['arch']).replace('{{MODEL_NOTES}}', notes))
        out.append(B.to_nb_cell(kind, text))
    code = '\n'.join(''.join(c['source']) for c in out if c['cell_type'] == 'code')
    assert f"BACKBONE = '{bb}'" in code and 'C.CLEAN_STL = True' in code and '{{' not in json.dumps(out)
    compile(code, bb, 'exec')
    nb = {'cells': out,
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python',
                                      'name': 'python3'},
                       'language_info': {'name': 'python', 'version': '3.10'}},
          'nbformat': 4, 'nbformat_minor': 4}
    d = os.path.join(B.HERE, '..', 'notebooks', 'kaggle', f'clean_{part}')
    os.makedirs(d, exist_ok=True)
    fn = f'{B.slug(title)}.ipynb'
    json.dump(nb, open(os.path.join(d, fn), 'w'), indent=1)
    meta = {'id': f'{B.USER}/{B.slug(title)}', 'title': title, 'code_file': fn,
            'language': 'python', 'kernel_type': 'notebook', 'is_private': True,
            'enable_gpu': True, 'enable_tpu': False, 'enable_internet': False,
            'machine_shape': 'NvidiaTeslaT4',
            'dataset_sources': [], 'competition_sources': [B.COMP],
            'kernel_sources': [B.V4_KERNEL, LEAK_KERNEL], 'model_sources': []}
    json.dump(meta, open(os.path.join(d, 'kernel-metadata.json'), 'w'), indent=2)
    open(os.path.join(d, 'clean_source.py'), 'w').write(src)
    print(f'{part} -> kaggle/clean_{part}/{fn}  ({len(out)} cells)  id={meta["id"]}')


if __name__ == '__main__':
    for part in PARTS:
        build(part)

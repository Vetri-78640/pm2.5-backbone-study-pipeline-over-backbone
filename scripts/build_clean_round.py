"""Build the leak-free re-analysis notebook: the hybrid source (regression, baselines, ridge, hybrid) +
maps.py + clean_round.py. No training. Output: kaggle/clean_round/<slug>.ipynb, kernel-metadata.json,
clean_round_source.py.
"""
import json, os
import build_notebooks as B
import build_regression as R

TITLE = 'Code4CleanAir Leak-Free Re-Analysis'
SOURCES = [B.V4_KERNEL,
           'imvetri0/code4cleanair-backbone-study-leak-check',
           'imvetri0/code4cleanair-leak-free-resgru-seeds-42-1337-1-2-3',
           'imvetri0/code4cleanair-leak-free-afno-v4-seeds-42-1337-1',
           'imvetri0/code4cleanair-leak-free-afno-v4-seeds-2-3',
           'imvetri0/code4cleanair-backbone-study-fmg-waclu',
           'imvetri0/code4cleanair-backbone-study-convlstm',
           'imvetri0/code4cleanair-backbone-study-patch-afno',
           'imvetri0/code4cleanair-backbone-study-ablations-a',
           'imvetri0/code4cleanair-backbone-study-ablations-b']


def source():
    rd = lambda n: open(os.path.join(B.HERE, '..', 'src', n)).read()
    main = lambda fn: f"\n\nif __name__ == '__main__':\n    {fn}()"
    return '\n\n'.join([R.cut(R.source(), main('regression')), R.cut(rd('baselines.py'), main('baselines')),
                        R.cut(rd('ridge.py'), main('ridge')), R.cut(rd('hybrid.py'), main('hybrid')),
                        R.cut(rd('maps.py'), main('maps')), rd('clean_round.py')])


def build():
    assert len(TITLE) <= 50, TITLE
    src = source()
    note = ('Leak-free re-analysis: the 10 retrained finalists, with the STL spread channel and the training '
            'episode masks from training hours only (section 16). No network is trained.')
    out = []
    for kind, text in B.cells_of(src):
        if kind == 'code' and text.startswith('# BACKBONE-CELL:'):
            text = text.partition('\n')[2]
        if kind == 'markdown':
            text = (text.replace('{{TITLE}}', 'leak-free re-analysis').replace('{{SUMMARY}}', note)
                    .replace('{{ARCH}}', note).replace('{{MODEL_NOTES}}', note))
        out.append(B.to_nb_cell(kind, text))
    code = '\n'.join(''.join(c['source']) for c in out if c['cell_type'] == 'code')
    head = code[:code.index('C.CLEAN_STL = True\nCLEAN_TAG')]
    for fn in ('regression', 'baselines', 'ridge', 'hybrid', 'maps', 'analyze', 'run_variants'):
        assert f'{fn}()\n' not in head.replace(f'def {fn}():\n', ''), fn
    assert 'def clean_round' in code and code.rstrip().endswith('clean_round()') and '{{' not in json.dumps(out)
    compile(code, 'clean_round', 'exec')
    nb = {'cells': out, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                     'language_info': {'name': 'python', 'version': '3.10'}},
          'nbformat': 4, 'nbformat_minor': 4}
    d = os.path.join(B.HERE, '..', 'notebooks', 'kaggle', 'clean_round')
    os.makedirs(d, exist_ok=True)
    fn = f'{B.slug(TITLE)}.ipynb'
    json.dump(nb, open(os.path.join(d, fn), 'w'), indent=1)
    meta = {'id': f'{B.USER}/{B.slug(TITLE)}', 'title': TITLE, 'code_file': fn, 'language': 'python',
            'kernel_type': 'notebook', 'is_private': True, 'enable_gpu': True, 'machine_shape': 'NvidiaTeslaT4', 'enable_tpu': False,
            'enable_internet': False, 'dataset_sources': [], 'competition_sources': [B.COMP],
            'kernel_sources': SOURCES, 'model_sources': []}
    json.dump(meta, open(os.path.join(d, 'kernel-metadata.json'), 'w'), indent=2)
    open(os.path.join(d, 'clean_round_source.py'), 'w').write(src)
    print(f'clean round -> kaggle/clean_round/{fn}  ({len(out)} cells)  id={meta["id"]}')


if __name__ == '__main__':
    build()

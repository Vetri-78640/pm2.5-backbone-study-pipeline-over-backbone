# %% [markdown]
# ## 16. Leak-free re-analysis
#
# The 10 finalists (ResGRU-UNet and AFNO V4, seeds 42, 1337, 1, 2, 3) were retrained with
# C.CLEAN_STL = True: the STL residual spread channel and the training episode masks use
# training hours only. This section reruns, on those checkpoints and with the same clean
# inputs, the 5-seed analysis (section 9), the regression metrics (section 11), the maps
# (section 14), the hybrid (section 15) and the ridge baseline. The other networks and the
# ablations are not retrained; they are scored with the clean inputs. Every reference value
# is read from this run's own outputs. Validation is scored with the official full-month masks.

# %%
C.CLEAN_STL = True
CLEAN_TAG = 'leak-free'


def ckpt_path(fam, seed):
    n = f'{fam}_s{seed}_phaseA_best.pt'
    d = find_dir(INPUT_ROOT, [n]) if INPUT_ROOT else None
    if d and fam in FAMS and C.IS_KAGGLE and CLEAN_TAG not in d:
        raise RuntimeError(f'{n} found in {d}, which is not a leak-free retraining output')
    return os.path.join(d, n) if d else None


ckpt_of = ckpt_path


def find_ref(name, key=None):
    for root in (C.WORK, INPUT_ROOT):
        if not root:
            continue
        for dp, _, fs in os.walk(root):
            if name in fs:
                p = os.path.join(dp, name)
                if key is None or key in json.load(open(p)):
                    return p
    return None


def clean_round():
    if C.IS_KAGGLE and not C.CLEAN_DIR:
        raise RuntimeError('leak-check output (ep_mask_clean_*.npz) is not attached')
    global HYB_ENSEMBLE_REF, HYB_FIRST_RUN_OOF
    t0 = time.time()
    for name, fn in (('analysis', analyze), ('regression', regression), ('maps', maps)):
        print('#' * 60, f'\n{name}\n', '#' * 60)
        fn()
    HYB_ENSEMBLE_REF = json.load(open(os.path.join(C.WORK, 'analysis.json')))['ensemble_val']['resgru']['score']
    HYB_FIRST_RUN_OOF = None
    print('#' * 60, '\nhybrid\n', '#' * 60)
    hybrid()
    print('#' * 60, '\nridge\n', '#' * 60)
    ridge()
    ok = {}
    for f in ('analysis.json', 'regression_metrics.json', 'maps.json', 'hybrid.json', 'ridge.json'):
        p = os.path.join(C.WORK, f)
        ok[f] = bool(os.path.exists(p) and json.load(open(p)).get('all_checks_pass', False))
    json.dump(dict(clean_stl=True, outputs_all_checks_pass=ok, minutes=round((time.time() - t0) / 60, 1)),
              open(os.path.join(C.WORK, 'clean_round.json'), 'w'), indent=1)
    print('clean round finished:', ok)


if __name__ == '__main__':
    clean_round()

"""The validation split leaks nothing through the windows or the normalization statistics.

Synthetic months, no competition data. The STL inputs (spread channel, episode masks) are
checked separately by the leak-check notebook (src/leakcheck.py, results/leakcheck/).
"""
import importlib.util
import os

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = 150


@pytest.fixture(scope='module')
def S(tmp_path_factory):
    d = tmp_path_factory.mktemp('noleak')
    cwd = os.getcwd()
    os.chdir(d)
    spec = importlib.util.spec_from_file_location('study_noleak', os.path.join(ROOT, 'src', 'study.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    os.chdir(cwd)
    C = mod.C
    rng = np.random.default_rng(0)
    vb = mod.month_val_start(T)
    for m in C.MONTHS:
        os.makedirs(d / 'raw' / m)
        for f in C.FEATS:
            a = (1 + rng.random((T, C.H, C.W))).astype(np.float32)
            a[vb:] = np.nan
            np.save(d / 'raw' / m / f'{f}.npy', a)
    ll = np.stack(np.meshgrid(np.linspace(8, 37, C.H), np.linspace(68, 97, C.W), indexing='ij'), -1)
    np.save(d / 'raw' / 'lat_long.npy', ll.astype(np.float32))
    C.RAW, C.WORK = str(d / 'raw'), str(d)
    return mod


def windows(S, split):
    C = S.C
    months = {m: dict(T=T, mask=np.zeros((T, C.H, C.W), np.uint8),
                      sw_mean=np.ones(T, np.float32), t2_mean=np.ones(T, np.float32)) for m in C.MONTHS}
    stats = dict(sw_prof=np.ones(24, np.float32), t2_prof=np.ones(24, np.float32))
    return S.PM25Windows(months, None, stats, split)


def test_stats_use_training_hours_only(S):
    st = S.build_stats()
    for k in ('mean', 'std', 'clim24', 'dpm_std', 'sw_prof', 't2_prof'):
        assert np.isfinite(st[k]).all(), k


def test_train_windows_end_gap_hours_before_validation(S):
    C = S.C
    vb = S.month_val_start(T)
    tr = windows(S, 'train')
    assert tr.samples
    assert max(s + C.WIN for _, s in tr.samples) == vb - C.GAP


def test_train_and_val_windows_share_no_hours(S):
    C = S.C
    tr, va = windows(S, 'train'), windows(S, 'val')
    for mi in range(len(C.MONTHS)):
        a = {h for m, s in tr.samples if m == mi for h in range(s, s + C.WIN)}
        b = {h for m, s in va.samples if m == mi for h in range(s, s + C.WIN)}
        assert a and b and not a & b


def test_clean_stl_replaces_training_masks_and_spread(S, monkeypatch):
    C = S.C
    vb = S.month_val_start(T)
    full = np.ones((T, C.H, C.W), np.uint8)
    monkeypatch.setattr(S, 'episode_masks', lambda m: (full.copy(), np.full((C.H, C.W), 5, np.float32)))
    monkeypatch.setattr(S, 'normalize_feats', lambda arrs, stats: None)
    for m in C.MONTHS:
        np.savez(os.path.join(C.WORK, f'ep_mask_clean_{m}.npz'), mask_tr=np.zeros((vb, C.H, C.W), np.uint8),
                 sigma_tr=np.full((C.H, C.W), 2, np.float32), mask_va=np.zeros((T - vb, C.H, C.W), np.uint8))
    stats = dict(lat=np.random.rand(C.H, C.W), lon=np.random.rand(C.H, C.W), mean=np.random.rand(12, C.H, C.W))
    monkeypatch.setattr(C, 'CLEAN_STL', True)
    months, static = S.load_months(stats)
    for k in C.MONTHS:
        assert months[k]['mask'][:vb].sum() == 0 and months[k]['mask'][vb:].all()
    monkeypatch.setattr(C, 'CLEAN_STL', False)
    months0, static0 = S.load_months(stats)
    assert all(months0[k]['mask'].all() for k in C.MONTHS)
    assert np.array_equal(static[:3], static0[:3])

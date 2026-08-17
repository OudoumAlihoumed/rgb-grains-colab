"""Tests for the Mengtsu et al. (Turkish OMU) dataset adapter:
label/grain-group parsing in load_datasets_microplot_split (dataset_choice="mengtsu")
and the grainHoldout_80train20test splitting choice.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rgb_grains.data.dataset import load_datasets_microplot_split

N_CLASSES = 3
N_GRAINS_PER_CLASS = 5
N_VIEWS_PER_GRAIN = 3


def _make_mengtsu_processed_dir(root):
    """Write fake .npz files following the mengtsu_rar_to_npz.py naming scheme:
    mengtsu<variety_idx:03d>_g<grain_id>_v<view_idx:02d>_<stem>.npz
    """
    out_dir = root / "mengtsu_processed"
    out_dir.mkdir()
    rng = np.random.RandomState(0)
    for variety_idx in range(N_CLASSES):
        for grain_id in range(1, N_GRAINS_PER_CLASS + 1):
            for view_idx in range(N_VIEWS_PER_GRAIN):
                x = rng.randint(0, 255, size=(252, 252, 3)).astype(np.int16)
                name = f"mengtsu{variety_idx:03d}_g{grain_id:02d}_v{view_idx:02d}_IMG_fake.npz"
                np.savez(out_dir / name, x=x)
    return out_dir


def _grain_key(filepath):
    """Extract the (variety, grain) group key a filename encodes, e.g. 'mengtsu000_g01'."""
    import re
    m = re.search(r"(mengtsu\d+_g\d+)_v", filepath)
    assert m, f"Could not parse grain key from {filepath}"
    return m.group(1)


def _variety_idx(filepath):
    import re
    m = re.search(r"mengtsu(\d+)_g", filepath)
    return int(m.group(1))


def test_mengtsu_label_parsing(tmp_path):
    _make_mengtsu_processed_dir(tmp_path)
    train_data, test_data = load_datasets_microplot_split(
        dataset_path=tmp_path,
        _log_fn=lambda *a, **k: None,
        output_dir=tmp_path / "out",
        splitting_choice="grainHoldout_80train20test",
        NUM_CLASSES=N_CLASSES,
        dataset_choice="mengtsu",
        equalize_classes=False,
    )
    total = len(train_data["ids"]) + len(test_data["ids"])
    assert total == N_CLASSES * N_GRAINS_PER_CLASS * N_VIEWS_PER_GRAIN

    for ids, y in [(train_data["ids"], train_data["y"]), (test_data["ids"], test_data["y"])]:
        predicted_label = np.asarray(y).argmax(axis=1)
        for filepath, label in zip(ids, predicted_label):
            assert label == _variety_idx(filepath)


def test_mengtsu_grain_holdout_never_splits_a_grain(tmp_path):
    _make_mengtsu_processed_dir(tmp_path)
    train_data, test_data = load_datasets_microplot_split(
        dataset_path=tmp_path,
        _log_fn=lambda *a, **k: None,
        output_dir=tmp_path / "out",
        splitting_choice="grainHoldout_80train20test",
        NUM_CLASSES=N_CLASSES,
        dataset_choice="mengtsu",
        equalize_classes=False,
    )
    train_grains = {_grain_key(f) for f in train_data["ids"]}
    test_grains = {_grain_key(f) for f in test_data["ids"]}
    assert train_grains.isdisjoint(test_grains), (
        "A grain's views must never be split across train and test "
        f"(overlap: {train_grains & test_grains})"
    )

    # every view of a test grain must be in the test set (holdout is per-grain, not per-view)
    grain_view_counts = {}
    for f in test_data["ids"]:
        grain_view_counts[_grain_key(f)] = grain_view_counts.get(_grain_key(f), 0) + 1
    for grain, count in grain_view_counts.items():
        assert count == N_VIEWS_PER_GRAIN, f"Grain {grain} has {count}/{N_VIEWS_PER_GRAIN} views in test"

    # ~20% of grains per class held out (round(0.2*5) = 1 grain/class here)
    n_test_grains = len(test_grains)
    assert n_test_grains == N_CLASSES * 1


def test_mengtsu_fold_number_rotates_held_out_grains(tmp_path):
    _make_mengtsu_processed_dir(tmp_path)
    held_out_by_fold = []
    for fold in range(N_GRAINS_PER_CLASS):
        _, test_data = load_datasets_microplot_split(
            dataset_path=tmp_path,
            _log_fn=lambda *a, **k: None,
            output_dir=tmp_path / f"out{fold}",
            splitting_choice="grainHoldout_80train20test",
            NUM_CLASSES=N_CLASSES,
            dataset_choice="mengtsu",
            equalize_classes=False,
            fold_number=fold,
        )
        held_out_by_fold.append(frozenset(_grain_key(f) for f in test_data["ids"]))
    # different folds should not all pick the exact same held-out grains
    assert len(set(held_out_by_fold)) > 1

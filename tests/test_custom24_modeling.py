"""训练集填补、标准化和 mask 处理的测试。"""

import numpy as np
import pytest

from src.data.custom24 import BIN_COUNT, SPECTRAL_BANDS
from src.data.custom24_modeling import (
    build_rf_features,
    build_transformer_inputs,
    fill_missing,
    fit_train_stats,
    standardize_valid,
    validate_masks,
)


def _synthetic():
    rng = np.random.RandomState(0)
    N = 8
    X = rng.normal(0.3, 0.1, size=(N, BIN_COUNT, len(SPECTRAL_BANDS))).astype(np.float32)
    mask = np.ones((N, BIN_COUNT), dtype=np.uint8)
    mask[0, 3] = 0
    mask[1, 5:8] = 0
    X[mask == 0] = np.nan
    count = mask.copy()
    return X, mask, count


def test_fit_is_train_only_and_imputation_is_explicit():
    X, mask, count = _synthetic()
    train_idx = np.array([0, 1, 2, 3])
    stats1 = fit_train_stats(X, mask, train_idx)
    X2 = X.copy()
    X2[4:] += 100.0  # validation/test values must not affect train statistics
    stats2 = fit_train_stats(X2, mask, train_idx)
    assert np.allclose(stats1["medians"], stats2["medians"])
    assert np.allclose(stats1["means"], stats2["means"])
    assert np.allclose(stats1["stds"], stats2["stds"])

    filled = fill_missing(X, mask, stats1["medians"])
    assert np.isfinite(filled).all()
    assert np.allclose(filled[mask == 0], np.tile(stats1["medians"], (int((mask == 0).sum()), 1)))
    scaled = standardize_valid(filled, mask, stats1["means"], stats1["stds"])
    assert np.isfinite(scaled).all()
    assert np.all(scaled[mask == 0] == 0)


def test_rf_features_have_mask_and_count_without_ids():
    X, mask, count = _synthetic()
    stats = fit_train_stats(X, mask, np.arange(6))
    features, names = build_rf_features(X, mask, count, stats)
    assert features.shape == (len(X), 288)
    assert len(names) == 288
    assert np.isfinite(features).all()
    assert np.array_equal(features[:, 240:264], mask.astype(np.float32))
    assert np.array_equal(features[:, 264:288], count.astype(np.float32))


def test_transformer_inputs_and_masks():
    X, mask, count = _synthetic()
    stats = fit_train_stats(X, mask, np.arange(6))
    xs, m = build_transformer_inputs(X, mask, stats)
    assert xs.shape == X.shape and m.shape == mask.shape
    assert xs.dtype == np.float32 and m.dtype == bool
    assert np.isfinite(xs).all()
    assert np.all(xs[~m] == 0)


def test_all_missing_parcel_is_rejected():
    mask = np.ones((2, BIN_COUNT), dtype=np.uint8)
    mask[1] = 0
    with pytest.raises(ValueError):
        validate_masks(mask)

"""24 期缓存的边界和合成聚合测试。"""

from datetime import date, timedelta

import numpy as np

from src.data.custom24 import (
    BIN_COUNT,
    aggregate_raw,
    bin_boundaries,
    date_to_bin,
    day_to_bin,
)


def _ns(*dates):
    return np.array([np.datetime64(d, "ns").astype("int64") for d in dates], dtype=np.int64)


def test_boundaries_cover_every_2017_day_exactly_once():
    bounds = bin_boundaries(2017)
    assert len(bounds) == BIN_COUNT
    assert bounds[0]["bin_index"] == 0 and bounds[0]["start"] == "2017-01-01"
    assert bounds[0]["end_exclusive"] == "2017-01-16"
    assert bounds[3]["start"] == "2017-02-16" and bounds[3]["end_exclusive"] == "2017-03-01"
    assert bounds[23]["start"] == "2017-12-16" and bounds[23]["end_exclusive"] == "2018-01-01"

    d = date(2017, 1, 1)
    while d <= date(2017, 12, 31):
        matches = [
            b["bin_index"] for b in bounds
            if date.fromisoformat(b["start"]) <= d < date.fromisoformat(b["end_exclusive"])
        ]
        assert len(matches) == 1, (d, matches)
        assert matches[0] == date_to_bin(d, 2017)
        assert matches[0] == day_to_bin((d - date(1970, 1, 1)).days, 2017)
        d += timedelta(days=1)


def test_leap_day_maps_to_february_second_half():
    bounds = bin_boundaries(2020)
    assert bounds[3]["start"] == "2020-02-16" and bounds[3]["end_exclusive"] == "2020-03-01"
    assert date_to_bin(date(2020, 2, 29), 2020) == 3


def test_aggregate_median_mask_count_and_missing_placeholder():
    # 一月上半月两个观测、一月下半月一个、十二月下半月一个，
    # 另有一个跨年、一个全零和一个负值观测。
    dates = _ns("2017-01-01", "2017-01-15", "2017-01-16", "2017-12-31",
                "2018-01-01", "2017-01-20", "2017-01-21")
    raw = np.zeros((len(dates), 14), dtype=np.float64)
    raw[:, 0] = dates
    raw[0, 1:11] = np.arange(10) + 1000.0
    raw[1, 1:11] = np.arange(10) + 3000.0
    raw[2, 1:11] = np.arange(10) + 5000.0
    raw[3, 1:11] = np.arange(10) + 7000.0
    raw[4, 1:11] = np.arange(10) + 9000.0
    raw[5, 1:11] = 0.0
    raw[6, 1:11] = -1.0
    raw[:, 11] = 0.25
    raw[:, 12] = 0.5
    raw[:, 13] = 0.0

    X, mask, count, Q, stats = aggregate_raw(raw, year=2017)
    assert X.shape == (24, 10) and Q.shape == (24, 3)
    assert count[0] == 2 and mask[0] == 1
    assert count[1] == 1 and mask[1] == 1
    assert count[23] == 1 and mask[23] == 1
    expected = np.stack([np.arange(10) + 1000.0, np.arange(10) + 3000.0]).mean(axis=0) * 1e-4
    assert np.allclose(X[0], expected)
    assert np.allclose(X[1], (np.arange(10) + 5000.0) * 1e-4)
    assert np.isnan(X[2]).all() and mask[2] == 0 and count[2] == 0
    assert np.isnan(X[4]).all() and mask[4] == 0
    assert stats["raw_observations"] == 7
    assert stats["valid_observations"] == 4
    assert stats["all_zero_rows"] == 1
    assert stats["negative_rows"] == 1
    assert stats["outside_year_rows"] == 1
    # CLD 中位数为 0.25；缺失窗口继续为 NaN。
    assert np.allclose(Q[0], [0.25, 0.5, 0.0]) and np.isnan(Q[2]).all()


def test_aggregate_is_deterministic():
    dates = _ns("2017-03-01", "2017-03-16", "2017-04-01")
    raw = np.ones((3, 14), dtype=np.float64)
    raw[:, 0] = dates
    raw[:, 1:11] = np.arange(30).reshape(3, 10) + 100.0
    a = aggregate_raw(raw)
    b = aggregate_raw(raw.copy())
    assert np.allclose(a[0], b[0], equal_nan=True)
    assert np.array_equal(a[1], b[1])
    assert np.array_equal(a[2], b[2])
    assert np.allclose(a[3], b[3], equal_nan=True)
    assert a[4] == b[4]

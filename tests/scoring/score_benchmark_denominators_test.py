"""Frozen denominators round trip bit for bit; the summary places the denominator window against the first origin."""

import numpy as np
import pandas as pd
from scripts.evaluation import score_benchmark


def test_frozen_denominators_round_trip_bit_identical(tmp_path):
    generator = np.random.default_rng(20261119)
    values = np.concatenate([generator.uniform(0.01, 500.0, 400), [0.1 + 0.2, 1 / 3, 2.675, 1e-17, 123456.789012345678]])
    written = pd.DataFrame(dict(community_id=np.arange(len(values)), target="generation", denominator=values,
                                in_sample_mean=values[::-1].copy(), passes_floor=True))
    path = tmp_path / "denominators.csv"
    written.to_csv(path, index=False)
    read_back = score_benchmark.load_denominators([], str(path))
    for column in ("denominator", "in_sample_mean"):
        assert np.array_equal(read_back[column].to_numpy().view(np.uint64), written[column].to_numpy().view(np.uint64))


def test_summary_relation_reads_the_first_scored_origin():
    origins = pd.Series(pd.to_datetime(["2026-01-02 23:00", "2025-12-31 23:00"], utc=True))
    assert score_benchmark.denominator_window_relation(origins) == "entirely before the first scored origin 2026-01-01"
    overlapping = pd.Series(pd.to_datetime(["2025-01-10 23:00"], utc=True))
    assert score_benchmark.denominator_window_relation(overlapping).startswith("not entirely before")

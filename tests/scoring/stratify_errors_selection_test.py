import pandas as pd

from scripts.evaluation import stratify_errors


def make_frame(community_id, target, arm, window="26w", normalisation="raw"):
    return pd.DataFrame({"community_id": [community_id, community_id], "target": [target, target], "arm": [arm, arm],
                         "window": [window, window], "normalisation": [normalisation, normalisation]})


FRAMES = [make_frame(1, "consumption", "tft"), make_frame(1, "generation", "tft"), make_frame(2, "generation", "tft"),
          make_frame(2, "generation", "ridge"), make_frame(1, "generation", "tft", window="13w"),
          make_frame(1, "generation", "tft", normalisation="per_meter")]


def keys(frames):
    return sorted((int(frame.community_id.iloc[0]), frame.target.iloc[0], frame.arm.iloc[0]) for frame in frames)


def test_without_filters_keeps_every_community_and_target_of_the_arms():
    assert keys(stratify_errors.select_frames(FRAMES, {"tft"}, "26w", "raw")) == [
        (1, "consumption", "tft"), (1, "generation", "tft"), (2, "generation", "tft")]


def test_community_and_target_filters():
    selected = stratify_errors.select_frames(FRAMES, {"tft", "ridge"}, "26w", "raw", communities={2},
                                             targets=["generation"])
    assert keys(selected) == [(2, "generation", "ridge"), (2, "generation", "tft")]


def test_window_and_normalisation_must_match():
    assert keys(stratify_errors.select_frames(FRAMES, {"tft"}, "13w", "raw")) == [(1, "generation", "tft")]
    assert keys(stratify_errors.select_frames(FRAMES, {"tft"}, "26w", "per_meter")) == [(1, "generation", "tft")]


def test_cell_index_filter_keeps_alias_rows_of_the_selection():
    index = pd.DataFrame({"community_id": [1, 1, 2, 1], "target": ["generation"] * 4,
                          "arm": ["climatology_7d", "climatology_7d", "climatology_7d", "ridge"],
                          "tier": ["analysis", "aifs", "analysis", "aifs"], "window": ["26w"] * 4,
                          "normalisation": ["raw"] * 4, "status": ["run", "alias", "run", "run"]})
    selected = stratify_errors.select_cell_index(index, {"climatology_7d"}, "26w", "raw", communities={1},
                                                 targets=["generation"])
    assert selected[["community_id", "tier", "status"]].values.tolist() == [[1, "analysis", "run"],
                                                                            [1, "aifs", "alias"]]


def test_common_start_is_required():
    import pytest
    with pytest.raises(SystemExit):
        stratify_errors.main(["--predictions_dir", "x", "--contrast", "tft:seasonal_naive_168", "--roster_window", "26w",
                              "--output_dir", "/tmp/unused_strata_out"])

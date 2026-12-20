"""Ratio matrix, transfer rule, LOCO read-out and the transfer record of the hyperparameter tuning.

Pure functions on check-cell predictions and study records. R[j, k] is the MAE (lead hours 24-71) of candidate k
on the check blocks of community j divided by that of the library default; the default is candidate "default"
with R[j, default] = 1. One donor per (arm, target) is chosen on the hp-stage matrix of the selection tier
(analysis) by the geometric mean over the communities the candidate was not tuned on; a diagnostic tier or the
fs stage can never feed the choice. A candidate or origin that is dropped is listed with its reason.

`TRANSFER_RECORD_KEYS`, `validate_transfer_record`, `build_transfer_record`, `write_transfer_record` and
`read_transfer_record` are the only definition, builder and reader of the transfer record format; the grid reads it
through `read_transfer_record`.

Net arms take the same rule on the hp stage only: candidates default and the local hp winners at the control
features, no fs entry, no fs check cells, no fs label. Their transfer record carries `arm_kind: "net"` and hp
entries only; a record without `arm_kind` is a tree record and keeps the fs entries.

The label-simulation and B-choice functions (`blocks_per_community` to `choose_b`) and `transfer_for_community` are
not called by any entry point.
"""

import copy
import dataclasses
import hashlib
import json
import os
import pathlib
import re
import uuid
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from rec_forecasting_benchmark.benchmark.run import persistence
from rec_forecasting_benchmark.benchmark.scoring import scoring
from rec_forecasting_benchmark.benchmark.tuning import tuning_windows
from rec_forecasting_benchmark.benchmark.run.grid import Cell
from rec_forecasting_benchmark.benchmark.tuning.tuning_record import file_sha256

DEFAULT_CANDIDATE = "default"
OFFSET_TIMESTAMP_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}(:?\d{2})?)")
SELECTION_TIER = "analysis"
SELECTION_STAGE = "hp"
LEAD_HOUR_FIRST = 24
LEAD_HOUR_LAST = 71
TARGETS = tuning_windows.TARGETS
STAGES = ("fs", "hp")
LABEL_NULL = "tuning_null"
LABEL_SUPPORTED = "transfer_supported"
LABEL_NOT_SUPPORTED = "transfer_not_supported"
LABELS = (LABEL_NULL, LABEL_SUPPORTED, LABEL_NOT_SUPPORTED)
SCENARIO_USELESS_TRANSFER = "useless_transfer"
SCENARIO_COMPLETE_TRANSFER = "complete_transfer"
SCENARIO_NO_LOCAL_GAIN = "no_local_gain"
CHECK_FRAME_COLUMNS = ("community_id", "candidate", "check_block", "origin", "lead_hour", "prediction", "truth",
                       "failed", "tier", "target")
EXCLUSION_COLUMNS = ["community_id", "check_block", "origin", "reason"]
CALIBRATION_NORMALISATION = "raw"
TIE_TOLERANCE_LOG = 1e-12
STRESS_TAU = 0.3
STRESS_SETTING = "stress"

TRANSFER_RECORD_SCHEMA = "tuning_transfer_record/1"
TRANSFER_RECORD_KEYS = (
    "schema", "arm", "target", "tuning_end", "rule_sha256", "selection_tier", "donor", "transfer", "loco", "local",
    "n_trials", "label", "ratio_matrix_csv_sha256", "study_records", "check_cells", "git_commit", "git_dirty",
    "written_at")
RESOLVED_KEYS = ("x_features", "model_params", "source")
OPTIONAL_RESOLVED_KEYS = ("window",)
RESOLVED_SOURCES = ("trial", "default", "fs_winner")
NULLABLE_SUBTREES = (("readout",),)
ARM_KIND_NET = "net"
NET_STAGES = ("hp",)
NET_TRANSFER_REQUIRED = dict(stages=["hp"], fs_entry="none", features="control",
                             candidates="default_and_local_hp_winners")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
OFFSET_PATTERN = re.compile(r"(Z|[+-]\d{2}:\d{2})$")


class RatioMatrix:
    """R[j, k] pooled over the check blocks of j (`pooled`), per block (`per_block`), with the tier and stage it was
    computed for and the origins that were left out (`exclusions`) and kept (`n_origins`) per community"""

    def __init__(self, pooled: pd.DataFrame, per_block: pd.DataFrame, tier: str, stage: str | None,
                 exclusions: pd.DataFrame, n_origins: pd.Series, n_null_truth_rows: int = 0,
                 n_failed_na_rows: int = 0, loco_matrices: dict | None = None):
        self.pooled = pooled
        self.per_block = per_block
        self.tier = tier
        self.stage = stage
        self.exclusions = exclusions
        self.n_origins = n_origins
        self.n_null_truth_rows = n_null_truth_rows
        self.n_failed_na_rows = n_failed_na_rows
        self.loco_matrices = loco_matrices

    def loco_view(self, community: int) -> "RatioMatrix":
        """The matrix the LOCO donor k(-community) is chosen on: built from the check frames without candidate
        `community` before the joint origin exclusion, rows of `community` removed (`loco_matrices`). A matrix
        without frames (`from_pooled`) is its own view."""
        if self.loco_matrices is None:
            return self
        return self.loco_matrices[int(community)]

    @classmethod
    def from_pooled(cls, pooled: pd.DataFrame, tier: str, stage: str | None) -> "RatioMatrix":
        """A matrix from a ready pooled table (communities x candidates, with a `default` column); no blocks, no
        exclusions."""
        if DEFAULT_CANDIDATE not in pooled.columns:
            raise ValueError(f"a ratio matrix needs the '{DEFAULT_CANDIDATE}' column")
        return cls(pooled.copy(), pd.DataFrame(), tier, stage, pd.DataFrame(columns=pd.Index(EXCLUSION_COLUMNS)),
                   pd.Series(dtype="int64", name="n_origins"))


def candidate_sort_key(candidate: str) -> tuple[int, int]:
    """Sort key that puts community-id candidates in numeric order and `default` last."""
    if candidate == DEFAULT_CANDIDATE:
        return 1, 0
    if not candidate.isdigit():
        raise ValueError(f"candidate '{candidate}' is neither a community id nor '{DEFAULT_CANDIDATE}'")
    return 0, int(candidate)


def ratio_matrix(check_frames: pd.DataFrame, tier: str = SELECTION_TIER, stage: str | None = None, *,
                 block_origins: dict | None = None) -> RatioMatrix:
    """R[j, k] and R_b[j, k] from the long frame of check-cell rows of one tier.

    The frame holds one target (`target` column; origins are tz-aware, predictions and truth in kWh per hour, lead
    hours 24-71 enter). Rows are scored as the benchmark scores them (`scoring.prepare_predictions`): null truth
    dropped, generation predictions clipped at 0, consumption left as it is.
    An origin of community j enters only if every candidate of j has the same lead hours at it and none failed;
    otherwise it leaves all candidates of j (and only j) and is listed in `exclusions` with its reason.
    A `failed` flag that is missing (NA, a table written without the flag) is read as not failed and the
    rows are counted in `n_failed_na_rows`.
    `block_origins` is {(j, block): origins}; an origin of it that no row of any candidate carries after the joint
    exclusion is listed as `skipped_all` (skipped by every candidate, or without truth).
    For the LOCO donor of each community c the same exclusion runs a second time on the frames without candidate c
    and without the rows of c (`loco_matrices`, `RatioMatrix.loco_view`); R, `exclusions` and `n_origins` stay those
    of the full candidate set.
    """
    missing = [column for column in CHECK_FRAME_COLUMNS if column not in check_frames.columns]
    if missing:
        raise ValueError(f"check frames lack columns {missing}")
    frame = check_frames.loc[check_frames["tier"] == tier]
    if frame.empty:
        raise ValueError(f"check frames hold no rows of tier '{tier}'")
    if frame["target"].nunique() != 1:
        raise ValueError(f"check frames hold the targets {sorted(frame['target'].astype(str).unique())}; "
                         "consumption and generation never share a ratio matrix")
    if not isinstance(frame["origin"].dtype, pd.DatetimeTZDtype):
        raise ValueError("origin must be a timezone aware datetime column, a naive one never matches a split")
    # lead hours 24..71 only: the check-block MAE covers lead days 2 and 3, like the tuning objective
    frame = frame.loc[frame["lead_hour"].between(LEAD_HOUR_FIRST, LEAD_HOUR_LAST)].copy()
    frame["candidate"] = frame["candidate"].astype(str)
    n_failed_na_rows = int(frame["failed"].isna().sum())
    frame["failed"] = frame["failed"].fillna(False).astype(bool)
    keys = ["community_id", "candidate", "origin", "lead_hour"]
    if frame.duplicated(keys).any():
        raise ValueError(f"{int(frame.duplicated(keys).sum())} duplicate rows on {keys}")
    n_null_truth_rows = int(frame["truth"].isna().sum())
    frame = frame.loc[frame["truth"].notna()]
    unflagged = frame["prediction"].isna() & ~frame["failed"]
    if unflagged.any():
        raise ValueError(f"{int(unflagged.sum())} null prediction hours on rows not flagged failed")
    frame = scoring.prepare_predictions(frame)

    candidates = sorted(frame["candidate"].unique(), key=candidate_sort_key)
    if DEFAULT_CANDIDATE not in candidates:
        raise ValueError(f"check frames hold no '{DEFAULT_CANDIDATE}' candidate")
    for community_id, rows in frame.groupby("community_id"):
        if set(rows["candidate"]) != set(candidates):
            raise ValueError(f"community {community_id}: candidates {sorted(set(rows['candidate']))} differ from "
                             f"{candidates}, a check cell is missing")

    exclusions = _origin_exclusions(frame, len(candidates))
    removed = frame.merge(exclusions[["community_id", "origin"]], on=["community_id", "origin"], how="left",
                          indicator=True)
    kept = frame.loc[(removed["_merge"] == "left_only").to_numpy()].copy()
    kept["absolute_error"] = (kept["prediction"] - kept["truth"]).abs()
    n_origins = kept.groupby("community_id")["origin"].nunique().rename("n_origins")
    if block_origins:
        exclusions = _with_skipped_all(exclusions, kept, block_origins)
    empty = sorted(set(frame["community_id"]) - set(n_origins.index))
    if empty:
        raise ValueError(f"communities {empty}: no origin left after removing failed and incomplete origins")

    pooled = _mean_error_ratio(kept, ["community_id"], candidates)
    all_blocks = frame[["community_id", "check_block"]].drop_duplicates().sort_values(["community_id", "check_block"])
    block_index = pd.MultiIndex.from_frame(all_blocks)
    per_block = _mean_error_ratio(kept, ["community_id", "check_block"], candidates).reindex(block_index)
    loco_matrices = {int(community_id): _loco_matrix(frame, candidates, int(community_id), tier, stage)
                     for community_id in pooled.index if str(community_id) in candidates}
    return RatioMatrix(pooled, per_block, tier, stage, exclusions, n_origins.astype(int), n_null_truth_rows,
                       n_failed_na_rows, loco_matrices or None)


def _loco_matrix(frame: pd.DataFrame, candidates: list[str], community: int, tier: str, stage: str | None
                 ) -> RatioMatrix:
    """R without candidate `community` and without its rows; the joint origin exclusion runs on the remaining
    candidates, so a failure or gap of theta_community moves no origin set and no ratio"""
    remaining = [candidate for candidate in candidates if candidate != str(community)]
    rows = frame.loc[(frame["candidate"] != str(community)) & (frame["community_id"] != community)]
    if rows.empty:
        pooled = pd.DataFrame(columns=pd.Index(remaining), index=pd.Index([], name="community_id"), dtype=float)
        return RatioMatrix(pooled, pd.DataFrame(), tier, stage, pd.DataFrame(columns=pd.Index(EXCLUSION_COLUMNS)),
                           pd.Series(dtype="int64", name="n_origins"))
    exclusions = _origin_exclusions(rows, len(remaining))
    removed = rows.merge(exclusions[["community_id", "origin"]], on=["community_id", "origin"], how="left",
                         indicator=True)
    kept = rows.loc[(removed["_merge"] == "left_only").to_numpy()].copy()
    kept["absolute_error"] = (kept["prediction"] - kept["truth"]).abs()
    n_origins = kept.groupby("community_id")["origin"].nunique().rename("n_origins").astype(int)
    return RatioMatrix(_mean_error_ratio(kept, ["community_id"], remaining), pd.DataFrame(), tier, stage, exclusions,
                       n_origins)


def _with_skipped_all(exclusions: pd.DataFrame, kept: pd.DataFrame, block_origins: dict) -> pd.DataFrame:
    expected = pd.DataFrame([(int(community_id), int(block), origin)
                             for (community_id, block), origins in block_origins.items()
                             for origin in pd.DatetimeIndex(origins).tz_convert("UTC")],
                            columns=["community_id", "check_block", "origin"])
    present = (kept[["community_id", "origin"]].assign(community_id=lambda rows: rows["community_id"].astype(int))
               .drop_duplicates())
    present["origin"] = pd.DatetimeIndex(present["origin"]).tz_convert("UTC")
    listed = exclusions.assign(community_id=exclusions["community_id"].astype(int))
    listed = listed[["community_id", "origin"]].assign(origin=pd.DatetimeIndex(listed["origin"]).tz_convert("UTC"))
    known = pd.concat([present, listed]).drop_duplicates()
    merged = expected.merge(known, on=["community_id", "origin"], how="left", indicator=True)
    missing = merged.loc[merged["_merge"] == "left_only", ["community_id", "check_block", "origin"]]
    if missing.empty:
        return exclusions
    missing = missing.assign(reason="skipped_all", origin=pd.DatetimeIndex(missing["origin"]).tz_convert(
        exclusions["origin"].dt.tz if len(exclusions) else "UTC"))[EXCLUSION_COLUMNS]
    combined = pd.concat([exclusions, missing], ignore_index=True)
    return combined.sort_values(["community_id", "origin"]).reset_index(drop=True)


def _origin_exclusions(frame: pd.DataFrame, n_candidates: int) -> pd.DataFrame:
    by_origin = frame.groupby(["community_id", "origin"])
    if (by_origin["check_block"].nunique() > 1).any():
        raise ValueError("an origin sits in more than one check block")
    any_failed = by_origin["failed"].any()
    n_present = by_origin["candidate"].nunique()
    lead_hours = (frame.groupby(["community_id", "origin", "candidate"])["lead_hour"]
                  .agg(lambda hours: tuple(sorted(hours))))
    n_signatures = lead_hours.groupby(level=["community_id", "origin"]).nunique()
    reason = pd.Series(pd.NA, index=any_failed.index, dtype="object")
    reason[n_signatures > 1] = "lead_mismatch"
    reason[n_present < n_candidates] = "missing_candidate"
    reason[any_failed] = "failed"
    block = by_origin["check_block"].first()
    listed = pd.DataFrame(reason.dropna().rename("reason").reset_index())
    listed_keys = pd.MultiIndex.from_frame(pd.DataFrame(listed[["community_id", "origin"]]))
    listed["check_block"] = block.reindex(listed_keys).to_numpy()
    return pd.DataFrame(listed[EXCLUSION_COLUMNS]).sort_values(["community_id", "origin"]).reset_index(drop=True)


def _mean_error_ratio(kept: pd.DataFrame, group_keys: list[str], candidates: list[str]) -> pd.DataFrame:
    mean_error = kept.groupby(group_keys + ["candidate"])["absolute_error"].mean().unstack("candidate")
    mean_error = pd.DataFrame(mean_error).reindex(columns=pd.Index(candidates))
    if (mean_error[DEFAULT_CANDIDATE] <= 0).any():
        raise ValueError(f"the default has zero mean error on {group_keys}, a ratio to it is undefined")
    return mean_error.div(mean_error[DEFAULT_CANDIDATE], axis=0)


def require_selection_use(ratios: RatioMatrix, selection_tier: str) -> None:
    """Raises ValueError unless the matrix is of the hp stage and the selection tier."""
    if ratios.stage != SELECTION_STAGE:
        raise ValueError(f"the donor is chosen on the '{SELECTION_STAGE}' stage only, the matrix is of stage "
                         f"{ratios.stage!r}")
    if ratios.tier != selection_tier:
        raise ValueError(f"the matrix is of tier '{ratios.tier}', the selection tier is '{selection_tier}': "
                         "a diagnostic tier never selects")


def choose_donor_index(log_scores: np.ndarray, scored: np.ndarray) -> np.ndarray:
    """Per leading index the column with the lowest mean log ratio over its scored rows, -1 for the default.

    `log_scores` is (..., J, K); `scored[j, k]` says whether row j counts for column k. The default has mean 0,
    so a column wins only with a mean below `TIE_TOLERANCE_LOG` (a mathematical tie such as ratios a and 1/a
    must not be decided by float noise); columns within `TIE_TOLERANCE_LOG` of the lowest mean tie and the first
    (lowest community id) of them wins.
    """
    counts = scored.sum(axis=0)
    sums = np.where(scored, log_scores, 0.0).sum(axis=-2)
    means = np.where(counts > 0, sums / np.maximum(counts, 1), np.inf)
    lowest = means.min(axis=-1)
    eligible = (means <= lowest[..., None] + TIE_TOLERANCE_LOG) & (means < -TIE_TOLERANCE_LOG)
    best = eligible.argmax(axis=-1)
    return np.where(lowest < -TIE_TOLERANCE_LOG, best, -1)


def donor_index_per_community(log_ratios: np.ndarray) -> np.ndarray:
    """For (..., n, n) log R[j, k] (rows j, columns k, communities in ascending community id order) the LOCO donor
    column of each community c (rows and columns c removed, -1 for the default)"""
    n_communities = log_ratios.shape[-1]
    donors = np.empty(log_ratios.shape[:-2] + (n_communities,), dtype=int)
    for community in range(n_communities):
        rest = np.array([index for index in range(n_communities) if index != community])
        sub = log_ratios[..., rest, :][..., :, rest]
        chosen = choose_donor_index(sub, ~np.eye(len(rest), dtype=bool))
        donors[..., community] = np.where(chosen < 0, -1, rest[np.maximum(chosen, 0)])
    return donors


def select_candidate(ratios: RatioMatrix, pool, exclude=(), selection_tier: str = SELECTION_TIER) -> str:
    """k* = argmin over `pool` (community ids as strings plus 'default') of the geometric mean of R[j, k] over the
    communities j that are neither excluded nor k itself; ties go to the default, then the lower community id"""
    require_selection_use(ratios, selection_tier)
    pool = [str(candidate) for candidate in pool]
    if DEFAULT_CANDIDATE not in pool:
        raise ValueError(f"the pool must hold '{DEFAULT_CANDIDATE}'")
    excluded = {int(community) for community in exclude}
    candidates = sorted(int(candidate) for candidate in pool
                        if candidate != DEFAULT_CANDIDATE and int(candidate) not in excluded)
    rows = [community for community in ratios.pooled.index if int(community) not in excluded]
    absent = [candidate for candidate in candidates if str(candidate) not in ratios.pooled.columns]
    if absent:
        raise ValueError(f"candidates {absent} are not columns of the ratio matrix")
    if not candidates or not rows:
        return DEFAULT_CANDIDATE
    values = ratios.pooled.loc[rows, [str(candidate) for candidate in candidates]].to_numpy(dtype=float)
    if not (np.isfinite(values) & (values > 0)).all():
        raise ValueError("ratios must be positive and finite to take a geometric mean")
    scored = np.array([[int(row) != candidate for candidate in candidates] for row in rows])
    index = int(choose_donor_index(np.log(values), scored))
    return DEFAULT_CANDIDATE if index < 0 else str(candidates[index])


def label_quantities(log_local: np.ndarray, log_transfer: np.ndarray, labels: dict) -> dict:
    """Quantities and label codes of the pre-window read-out, over the last axis (communities)"""
    n_communities = log_local.shape[-1]
    g_local = np.exp(log_local.mean(axis=-1))
    n_beat = (log_transfer < 0).sum(axis=-1)
    defined = log_local < 0
    recovered = np.where(defined, log_transfer / np.where(defined, log_local, 1.0), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        median_q = np.nanmedian(recovered, axis=-1)
    null = g_local > labels["null_g_local_above"]
    supported = (~null & (n_beat >= n_communities - labels["n_beat_slack"])
                 & (median_q >= labels["median_q_min"]))
    codes = np.where(null, 0, np.where(supported, 1, 2))
    return dict(g_local=g_local, n_beat=n_beat, median_q=median_q, n_q_undefined=(~defined).sum(axis=-1),
                recovered=recovered, codes=codes)


def label_codes_for_draws(log_ratios: np.ndarray, labels: dict) -> np.ndarray:
    """Label codes (index into LABELS) for (..., n, n) draws of log R, donors chosen as in the read-out"""
    donors = donor_index_per_community(log_ratios)
    n_communities = log_ratios.shape[-1]
    positions = np.arange(n_communities)
    picked = np.take_along_axis(log_ratios, np.maximum(donors, 0)[..., None], axis=-1)[..., 0]
    log_transfer = np.where(donors < 0, 0.0, picked)
    log_local = log_ratios[..., positions, positions]
    return label_quantities(log_local, log_transfer, labels)["codes"]


def loco_readout(ratios: RatioMatrix, rule: dict, community_meters: pd.Series | None = None,
                 community_atypical: pd.Series | None = None) -> tuple[pd.DataFrame, str]:
    """Per community c the LOCO donor k(-c), r_c = R[c, k(-c)], l_c = R[c, c], q_c, the regret of the three arms
    (default, transferred, own-tuned) against the best of the three, the block spread, and the label.
    k(-c) is chosen on `ratios.loco_view(c)` (built without candidate c); `n_origins`, r_c, l_c and the
    block spread are those of c's row in the main matrix R, i.e. the origins c is scored on, not the origin set
    k(-c) was chosen on (`ratios.loco_matrices[c].n_origins`, rows j != c only, each a superset of R's row j).

    Descriptive: the label routes nothing. `community_meters` adds the size stratum of
    `strata.size.loco_cuts`, `community_atypical` a boolean profile flag.
    """
    require_selection_use(ratios, rule["selection_tier"])
    communities = [int(community) for community in ratios.pooled.index]
    pool = [str(community) for community in communities] + [DEFAULT_CANDIDATE]
    rows = []
    for community in communities:
        donor = select_candidate(ratios.loco_view(community),
                                 [candidate for candidate in pool if candidate != str(community)],
                                 exclude=[community], selection_tier=rule["selection_tier"])
        local = float(ratios.pooled.loc[community, str(community)])
        transfer = 1.0 if donor == DEFAULT_CANDIDATE else float(ratios.pooled.loc[community, donor])
        best = min(1.0, transfer, local)
        rows.append(dict(
            community_id=community, donor=donor, l_c=local, r_c=transfer,
            q_c=float(np.log(transfer) / np.log(local)) if local < 1 else float("nan"),
            regret_default=1.0 / best - 1.0, regret_transfer=transfer / best - 1.0, regret_local=local / best - 1.0,
            n_origins=int(ratios.n_origins.get(community, 0) or 0),
            log_l_block_sd=_block_log_sd(ratios, community, str(community)),
            log_r_block_sd=_block_log_sd(ratios, community, donor)))
    frame = pd.DataFrame(rows)
    if community_meters is not None:
        frame = frame.merge(_size_strata(communities, community_meters, rule), on="community_id")
    if community_atypical is not None:
        absent = [community for community in communities if community not in community_atypical.index]
        if absent:
            raise ValueError(f"no atypical flag for communities {absent}")
        frame["atypical"] = [bool(community_atypical[community]) for community in frame["community_id"]]
    return frame, loco_summary(frame, rule)["label"]


def _block_log_sd(ratios: RatioMatrix, community: int, candidate: str) -> float:
    if candidate == DEFAULT_CANDIDATE or ratios.per_block.empty:
        return float("nan")
    values = ratios.per_block.loc[community, candidate].dropna()
    return float(np.log(values).std(ddof=1)) if len(values) > 1 else float("nan")


def size_stratum_labels(cuts: list[float]) -> list[str]:
    """Interval labels of the size strata for the cut points, e.g. `<=10`, `(10,20]`, `>20`."""
    cut_texts = [f"{cut:g}" for cut in cuts]
    if len(cut_texts) == 1:
        return [f"<={cut_texts[0]}", f">{cut_texts[0]}"]
    middle = [f"({low},{high}]" for low, high in zip(cut_texts, cut_texts[1:])]
    return [f"<={cut_texts[0]}", *middle, f">{cut_texts[-1]}"]


def _size_strata(communities: list[int], meters: pd.Series, rule: dict) -> pd.DataFrame:
    absent = [community for community in communities if community not in meters.index
              or not np.isfinite(meters[community])]
    if absent:
        raise ValueError(f"no finite meters value for communities {absent}")
    cuts = list(rule["strata"]["size"]["loco_cuts"])
    labels = size_stratum_labels(cuts)
    positions = np.searchsorted(cuts, [float(meters[community]) for community in communities], side="left")
    return pd.DataFrame(dict(community_id=communities, meters=[float(meters[c]) for c in communities],
                             size_stratum=[labels[position] for position in positions]))


def loco_summary(readout: pd.DataFrame, rule: dict) -> dict:
    """g_local, n_beat, median recovered share, the number of undefined shares and the transfer label (one of
    `LABELS`)"""
    quantities = label_quantities(np.log(readout["l_c"].to_numpy(dtype=float)),
                                  np.log(readout["r_c"].to_numpy(dtype=float)), rule["labels"])
    median_q = float(quantities["median_q"])
    return dict(label=LABELS[int(quantities["codes"])], g_local=float(quantities["g_local"]),
                n_beat=int(quantities["n_beat"]), n_communities=len(readout),
                median_q=None if np.isnan(median_q) else median_q, n_q_undefined=int(quantities["n_q_undefined"]),
                thresholds=dict(rule["labels"]))


def _check_default_resolved(default_resolved: dict) -> None:
    features = default_resolved.get("x_features")
    if (default_resolved.get("source") != "default" or default_resolved.get("model_params") != {}
            or not isinstance(features, list) or not features):
        raise ValueError("default_resolved must be the default: a non-empty x_features list, model_params {} and "
                         f"source 'default', got {default_resolved!r}")


def assert_tuned_arm(rule: dict, arm: str) -> None:
    """The arm is a tuned tree arm or a tuned net arm of the rule; an excluded arm is refused with its reason"""
    tuned = [*rule["tuned_arms"], *rule.get("tuned_net_arms", [])]
    if arm in tuned:
        return
    excluded = (rule.get("excluded_tuned_arms") or {}).get(arm)
    if excluded:
        raise ValueError(f"arm {arm!r} is excluded from tuning: {excluded}")
    raise ValueError(f"arm {arm!r} is not a tuned arm of the rule: {tuned}")


def window_levels_of(rule: dict, arm: str) -> tuple | None:
    """The training-window levels the rule searches for `arm`, None when the rule does not tune the window"""
    search = rule.get("training_window_search")
    if not search:
        return None
    return tuple(search["levels"]["nets" if arm in rule.get("tuned_net_arms", []) else "trees"])


def check_window(window, levels: tuple, where: str) -> None:
    """Raises ValueError unless `window` is one of the training-window levels the rule searches."""
    if window not in levels:
        raise ValueError(f"{where}: window {window!r} is missing or not one of the levels {list(levels)} the rule "
                         "searches; a tuned configuration carries the window it was tuned with")


def _resolved_of(by_key: dict, stage: str, community_id: int, levels: tuple | None = None) -> dict:
    winner = by_key[(stage, community_id)]["winner"]
    features = winner["x_features"]
    if not isinstance(features, list) or not features:
        raise ValueError(f"{stage} record of community {community_id}: winner.x_features must be a non-empty list")
    source = winner["source"]
    params = {}
    if stage == "hp":
        params = dict(winner["params"] or {})
        if source != "trial" and params:
            raise ValueError(f"hp record of community {community_id}: winner.params {sorted(params)} although the "
                             f"source is '{source}'")
    resolved = dict(x_features=list(features), model_params=copy.deepcopy(params), source=source)
    if levels is not None:
        check_window(winner.get("window"), levels, f"{stage} record of community {community_id}")
        resolved["window"] = winner["window"]
    return resolved


def _pair_of(by_key: dict, community_id: int, levels: tuple | None = None) -> dict:
    pair = dict(fs=_resolved_of(by_key, "fs", community_id, levels),
                hp=_resolved_of(by_key, "hp", community_id, levels))
    if pair["fs"]["x_features"] != pair["hp"]["x_features"]:
        raise ValueError(f"community {community_id}: the features of the fs and the hp winner differ, the hp study was "
                         "not run at the fs winner")
    return pair


def _trial_count(by_key: dict, stage: str, community_id: int) -> int:
    record = by_key[(stage, community_id)]
    return int(record["n_trials_completed"]) + int(record["n_trials_failed"])


def transfer_parameters(records: list[dict], ratios: RatioMatrix, rule: dict, default_resolved: dict, *,
                        stages: tuple = STAGES) -> dict:
    """One donor per (arm, target) chosen on the hp-stage matrix: theta_T = (F_k*, default HP) for fs and
    (F_k*, H_k*) for hp, the same pair per community for the LOCO donor, and the local winners.

    `records` are the study records (fs and hp) of the tuning communities, one per (stage, community).
    `default_resolved` is the library default of the arm and target ('default' source, empty model_params).
    `stages=NET_STAGES` is the net transfer of a tuned net arm: hp records only (an fs record is refused), every
    entry holds the hp part only, and each hp winner must carry the control features of `default_resolved`.

    Returns:
        `donor` (community id string or `default`), `transfer` (the donor's entry per stage), `loco`
        (`{community: {donor, <stage>: entry}}`), `local` (`{community: {<stage>: entry}}`) and `n_trials`
        (`local` per community and stage, `donor` per stage); each entry holds `x_features`, `model_params`,
        `source` and, when the rule searches the window, `window`.

    Raises:
        ValueError: records of several arms or targets, of a non-tuning community, duplicate or missing records,
            or a ratio matrix over other communities than the tuning communities.
    """
    require_selection_use(ratios, rule["selection_tier"])
    _check_default_resolved(default_resolved)
    stages = tuple(stages)
    if stages not in (STAGES, NET_STAGES):
        raise ValueError(f"stages {stages}: either {STAGES} (tree transfer) or {NET_STAGES} (net transfer)")
    net = stages == NET_STAGES
    records = list(records)
    arms, targets = {record["arm"] for record in records}, {record["target"] for record in records}
    if len(arms) != 1 or len(targets) != 1:
        raise ValueError(f"records must be of one arm and one target, got arms {sorted(arms)}, targets "
                         f"{sorted(targets)}")
    arm, target = arms.pop(), targets.pop()
    assert_tuned_arm(rule, arm)
    if net and arm not in rule.get("tuned_net_arms", []):
        raise ValueError(f"arm {arm!r} is not a tuned net arm of the rule: the hp-only transfer is the net transfer")
    levels = window_levels_of(rule, arm)
    if target not in TARGETS:
        raise ValueError(f"unknown target '{target}'")
    tuning_communities = [int(community) for community in rule["tuning_communities"][target]]
    by_key = {}
    for record in records:
        community_id, stage = int(record["community_id"]), record["stage"]
        if net and stage != "hp":
            raise ValueError(f"record of community {community_id} has stage {stage!r}: a net arm has no feature step, "
                             "its transfer reads hp records only")
        if stage not in STAGES:
            raise ValueError(f"record of community {community_id} has stage {stage!r}")
        if community_id not in tuning_communities:
            raise ValueError(f"record of community {community_id} is not of a tuning community of {target}: "
                             f"{tuning_communities}")
        if (stage, community_id) in by_key:
            raise ValueError(f"two records for stage {stage}, community {community_id} (duplicate)")
        by_key[(stage, community_id)] = record
    absent = [(stage, community) for community in tuning_communities for stage in stages
              if (stage, community) not in by_key]
    if absent:
        raise ValueError(f"missing study records (stage, community): {absent}")
    if sorted(int(community) for community in ratios.pooled.index) != sorted(tuning_communities):
        raise ValueError(f"ratio matrix communities {sorted(ratios.pooled.index)} differ from the tuning "
                         f"communities {sorted(tuning_communities)}")

    pool = [str(community) for community in tuning_communities] + [DEFAULT_CANDIDATE]
    default_pair = {stage: copy.deepcopy(default_resolved) for stage in stages}
    if levels is not None:
        for resolved in default_pair.values():
            resolved["window"] = rule["training_window"]

    def local_of(community_id: int) -> dict:
        if net:
            return dict(hp=_net_hp_resolved(by_key, community_id, levels, default_resolved["x_features"]))
        return _pair_of(by_key, community_id, levels)

    def pair_of_candidate(candidate: str) -> dict:
        if candidate == DEFAULT_CANDIDATE:
            return copy.deepcopy(default_pair)
        return local_of(int(candidate))

    donor = select_candidate(ratios, pool, exclude=(), selection_tier=rule["selection_tier"])
    loco = {}
    for community in tuning_communities:
        loco_donor = select_candidate(ratios.loco_view(community),
                                      [candidate for candidate in pool if candidate != str(community)],
                                      exclude=[community], selection_tier=rule["selection_tier"])
        loco[str(community)] = dict(donor=loco_donor, **pair_of_candidate(loco_donor))
    local = {str(community): local_of(community) for community in tuning_communities}
    donor_trials = ({stage: 0 for stage in stages} if donor == DEFAULT_CANDIDATE
                    else {stage: _trial_count(by_key, stage, int(donor)) for stage in stages})
    n_trials = dict(local={str(community): {stage: _trial_count(by_key, stage, community) for stage in stages}
                           for community in tuning_communities}, donor=donor_trials)
    return dict(donor=donor, transfer=pair_of_candidate(donor), loco=loco, local=local, n_trials=n_trials)


def _net_hp_resolved(by_key: dict, community_id: int, levels: tuple | None, control_features) -> dict:
    """The hp winner of a net arm: its params and window at the control features; a winner at other features (an hp
    study that was not run at `--fixed_features control`) is refused, never overwritten"""
    resolved = _resolved_of(by_key, "hp", community_id, levels)
    if resolved["x_features"] != list(control_features):
        raise ValueError(f"hp record of community {community_id}: winner.x_features {resolved['x_features']} differ "
                         f"from the control features {list(control_features)}; a net hp study runs at the control "
                         "features")
    return resolved


def transfer_for_community(parameters: dict, community_id: int, rule: dict, target: str | None = None) -> dict:
    """The one transferred (fs, hp) pair, for a transfer community only: of `target`, or of either target (the union
    over both) when `target` is None"""
    transfer = (tuning_windows.all_transfer_communities(rule) if target is None
                else tuning_windows.transfer_communities_of(rule, target))
    tuning = {int(community) for key, members in rule["tuning_communities"].items() if target in (None, key)
              for community in members}
    if community_id in transfer:
        return copy.deepcopy(parameters["transfer"])
    if community_id in tuning:
        raise ValueError(f"community {community_id} is a tuning community, it uses its local or LOCO parameters")
    raise ValueError(f"community {community_id} is not a transfer community: {transfer}")


def blocks_per_community(rule: dict, n_blocks: int, first_candidates: dict) -> dict[int, int]:
    """Check blocks each community covers under `b_assignment[n_blocks]`, from its first trainable origin"""
    blocks = tuning_windows.blocks_for_b(rule, n_blocks)
    covered = {}
    for community_id, first_origin in first_candidates.items():
        split = tuning_windows.validation_origin_split(
            first_origin, rule["tuning_end_local"], blocks, horizon_hours=rule["horizon_hours"],
            timezone=rule["timezone"])
        covered[int(community_id)] = int(split["check_block"].nunique())
    return covered


def _read_calibration_cell(predictions_dir, community_id: int, target: str, arm: str, rule: dict, tier: str):
    cell = Cell(community_id=community_id, target=target, arm=arm, tier=tier, window=rule["training_window"],
                seed=rule["model_seed"], normalisation=CALIBRATION_NORMALISATION)
    path = persistence.predictions_path(predictions_dir, cell.cell_id)
    if not path.is_file():
        raise FileNotFoundError(f"calibration cell {cell.cell_id} is not in {predictions_dir}")
    frame, _ = persistence.read_cell(path)
    local_date = frame["origin"].dt.tz_convert(rule["timezone"]).dt.tz_localize(None).dt.normalize()
    frame = frame.assign(local_date=local_date).loc[frame["truth"].notna()]
    frame = frame.loc[frame["lead_hour"].between(LEAD_HOUR_FIRST, LEAD_HOUR_LAST)]
    return frame, path


def _origin_horizon_clears_cut(local_date: pd.Timestamp, cut_text: str,
                               horizon_hours: int = tuning_windows.HORIZON_HOURS,
                               timezone: str = tuning_windows.TIMEZONE) -> bool:
    """True when an origin at local midnight of `local_date` plus the forecast horizon (absolute hours) ends by
    the cut"""
    origin = pd.Timestamp(local_date).tz_localize(timezone)
    cut = pd.Timestamp(cut_text).tz_localize(timezone)
    return origin + pd.Timedelta(hours=horizon_hours) <= cut


def _calibration_window(config: dict, cut_text: str, horizon_hours: int,
                        timezone: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    cut = pd.Timestamp(cut_text)
    days = list(config["window"])
    try:
        parsed = [pd.Timestamp(day) for day in days]
    except (ValueError, TypeError) as error:
        raise ValueError(f"calibration window {config['window']} must be two ISO dates") from error
    if len(parsed) != 2 or not isinstance(parsed[0], pd.Timestamp) or not isinstance(parsed[1], pd.Timestamp):
        raise ValueError(f"calibration window {config['window']} must be two ISO dates")
    window_start, window_end = parsed[0], parsed[1]
    if window_start > window_end:
        raise ValueError(f"calibration window {config['window']} ends before it starts")
    if not _origin_horizon_clears_cut(window_end, cut_text, horizon_hours, timezone):
        raise ValueError(f"calibration window {config['window']} reaches the cut {cut_text}: the horizon of its last "
                         f"origin (+{horizon_hours} h) must end by the cut, a calibration may "
                         "only use truth before it")
    return window_start, window_end


def calibrate_block_noise(predictions_dir, rule: dict) -> dict:
    """SD of per-block log MAE ratios and their correlation across communities, from pre-window cells.

    Reads the analysis cells (seed, window and normalisation of the rule) of the tuning communities for each
    calibration pair, restricted to `calibration.window`; blocks are consecutive `block_days` spans from the window
    start, a trailing partial span is left out and counted. `noise_sd` pools the deviations of a unit's block log
    ratios (unit = pair, target, community) from the unit mean; `total_sd` is the plain SD. The correlation is the
    mean pairwise correlation of the communities' block deviations per (pair, target), averaged over them.
    Cells may hold origins outside the window (grid cells span the whole evaluation window): they
    are removed before any statistic, counted per unit (`n_origins_before_window`, `n_origins_after_window`) and
    their date range after the window is reported (`after_window_range`); the result does not depend on them.
    Raises when the window itself reaches the cut and on a missing cell.
    """
    config = rule["label_simulation"]["calibration"]
    window_start, window_end = _calibration_window(config, rule["tuning_end_local"], rule["horizon_hours"],
                                                   rule["timezone"])
    block_days = rule["check_blocks"]["block_days"]
    n_full_blocks = ((window_end - window_start).days + 1) // block_days
    if n_full_blocks < 2:
        raise ValueError(f"the calibration window {config['window']} holds {n_full_blocks} full blocks of "
                         f"{block_days} days, a spread needs two")
    counts = dict(n_origins_before_window=0, n_origins_after_window=0, n_origins_outside_full_blocks=0,
                  n_failed_origins_removed=0, n_origins_one_arm_only=0, n_failed_flag_missing_rows=0)
    units, used_dates, after_window_dates, cell_sha256 = {}, [], set(), {}
    for target in TARGETS:
        for community_id in rule["tuning_communities"][target]:
            for arm_a, arm_b in config["pairs"]:
                sides = {}
                for arm in (arm_a, arm_b):
                    frame, path = _read_calibration_cell(predictions_dir, community_id, target, arm, rule,
                                                         config["tier"])
                    sides[arm] = frame
                    cell_sha256[str(path)] = file_sha256(path)
                block_log_ratios = _block_log_ratios(sides[arm_a], sides[arm_b], window_start, window_end,
                                                     block_days, n_full_blocks, counts, used_dates,
                                                     after_window_dates)
                if len(block_log_ratios) < 2:
                    raise ValueError(f"community {community_id} {target} {arm_a}/{arm_b}: {len(block_log_ratios)} "
                                     "blocks with origins, a spread needs two")
                units[(arm_a, arm_b, target, community_id)] = block_log_ratios
    if not _origin_horizon_clears_cut(max(used_dates), rule["tuning_end_local"], rule["horizon_hours"],
                                      rule["timezone"]):
        raise ValueError("a calibration origin whose horizon reaches the cut entered the statistics")
    squares, degrees, values = 0.0, 0, []
    deviations = {}
    for key, series in units.items():
        deviation = series - series.mean()
        deviations[key] = deviation
        squares += float((deviation ** 2).sum())
        degrees += len(series) - 1
        values.extend(series.tolist())
    correlations, groups_skipped, pairs_non_finite = _cross_community_correlations(deviations)
    return dict(
        noise_sd=float(np.sqrt(squares / degrees)), total_sd=float(np.std(values, ddof=1)),
        block_correlation=float(np.mean(correlations)) if correlations else None,
        block_correlation_range=[float(min(correlations)), float(max(correlations))] if correlations else None,
        n_correlations=len(correlations), n_correlation_groups_skipped=groups_skipped,
        n_correlation_pairs_non_finite=pairs_non_finite, n_units=len(units),
        n_blocks_per_unit=min(len(series) for series in units.values()),
        first_origin=str(min(used_dates).date()), last_origin=str(max(used_dates).date()),
        after_window_range=([str(min(after_window_dates).date()), str(max(after_window_dates).date())]
                            if after_window_dates else None),
        window=list(config["window"]), pairs=[list(pair) for pair in config["pairs"]], tier=config["tier"],
        cell_sha256=cell_sha256, **counts)


def _block_log_ratios(side_a: pd.DataFrame, side_b: pd.DataFrame, window_start: pd.Timestamp,
                      window_end: pd.Timestamp, block_days: int, n_full_blocks: int, counts: dict,
                      used_dates: list, after_window_dates: set) -> pd.Series:
    keys = ["origin", "lead_hour", "local_date"]
    aligned = side_a[keys].merge(side_b[keys], on=keys, how="outer", indicator=True)
    one_arm_only = (aligned["_merge"] != "both") & aligned["local_date"].between(window_start, window_end)
    counts["n_origins_one_arm_only"] += int(aligned.loc[one_arm_only, "origin"].nunique())
    merged = side_a.merge(side_b, on=keys, suffixes=("_a", "_b"))
    flagged = (merged["failed_a"] | merged["failed_b"]).fillna(False).astype(bool)
    failed_origins = merged.loc[flagged, "origin"].unique()
    in_window = merged["local_date"].between(window_start, window_end)
    before, after = merged["local_date"] < window_start, merged["local_date"] > window_end
    counts["n_origins_before_window"] += int(merged.loc[before, "origin"].nunique())
    counts["n_origins_after_window"] += int(merged.loc[after, "origin"].nunique())
    after_window_dates.update(merged.loc[after, "local_date"].unique())
    merged = merged.loc[in_window]
    counts["n_failed_flag_missing_rows"] += int((merged["failed_a"].isna() | merged["failed_b"].isna()).sum())
    unflagged = merged["prediction_a"].isna() & ~merged["failed_a"].fillna(False).astype(bool)
    unflagged |= merged["prediction_b"].isna() & ~merged["failed_b"].fillna(False).astype(bool)
    if unflagged.any():
        raise ValueError(f"{int(unflagged.sum())} null predictions inside the calibration window on rows not "
                         "flagged failed")
    counts["n_failed_origins_removed"] += int(merged.loc[merged["origin"].isin(failed_origins), "origin"].nunique())
    merged = merged.loc[~merged["origin"].isin(failed_origins)]
    block = (merged["local_date"] - window_start).dt.days // block_days
    counts["n_origins_outside_full_blocks"] += int(merged.loc[block >= n_full_blocks, "origin"].nunique())
    merged, block = merged.loc[block < n_full_blocks], block.loc[block < n_full_blocks]
    used_dates.extend(merged["local_date"].unique())
    error_a = _scored_absolute_error(merged, "a")
    error_b = _scored_absolute_error(merged, "b")
    mean_a, mean_b = error_a.groupby(block).mean(), error_b.groupby(block).mean()
    if (mean_b <= 0).any() or (mean_a <= 0).any():
        raise ValueError("a calibration block has zero mean error, its log ratio is undefined")
    return np.log(mean_a / mean_b).sort_index()


def _scored_absolute_error(merged: pd.DataFrame, side: str) -> pd.Series:
    """|prediction - truth| of one side of the merged cells, the prediction as the benchmark scores it
    (`scoring.prepare_predictions`: generation clipped at 0); rows are not dropped (null truth is gone, failed
    origins were removed before)"""
    view = pd.DataFrame({column: merged[f"{column}_{side}"] for column in ("prediction", "truth", "target", "failed")})
    view["lead_hour"] = merged["lead_hour"]
    scored = scoring.prepare_predictions(view)
    if len(scored) != len(view):
        raise ValueError(f"{len(view) - len(scored)} rows with null truth reached the calibration statistics")
    return (scored["prediction"] - scored["truth"]).abs()


def _cross_community_correlations(deviations: dict) -> tuple[list[float], int, int]:
    """Mean pairwise correlation per (pair, target) group, the number of groups left out (fewer than two
    communities, a missing block, no finite pair correlation) and of non-finite pair correlations left out"""
    by_group: dict = {}
    for (arm_a, arm_b, target, community_id), deviation in deviations.items():
        by_group.setdefault((arm_a, arm_b, target), {})[community_id] = deviation
    correlations, groups_skipped, pairs_non_finite = [], 0, 0
    for members in by_group.values():
        frame = pd.DataFrame(members)
        if frame.shape[1] < 2 or bool(frame.isna().to_numpy().any()):
            groups_skipped += 1
            continue
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            matrix = np.corrcoef(frame.to_numpy(), rowvar=False)
        pairs = matrix[np.triu_indices_from(matrix, k=1)]
        finite = np.isfinite(pairs)
        pairs_non_finite += int((~finite).sum())
        if finite.any():
            correlations.append(float(pairs[finite].mean()))
        else:
            groups_skipped += 1
    return correlations, groups_skipped, pairs_non_finite


def _correlation_factor(n_dimensions: int, correlation: float) -> np.ndarray:
    if not -1.0 / (n_dimensions - 1) < correlation < 1.0:
        raise ValueError(f"correlation {correlation} is outside ({-1.0 / (n_dimensions - 1):.4g}, 1) for "
                         f"{n_dimensions} communities")
    matrix = np.full((n_dimensions, n_dimensions), correlation)
    np.fill_diagonal(matrix, 1.0)
    return np.linalg.cholesky(matrix)


def simulate_log_ratio_draws(n_communities: int, noise_scale: np.ndarray, rho: float, tau: float, mu: np.ndarray,
                             n_draws: int, seed) -> np.ndarray:
    """Draws of log R[j, k] = mu[j, k] + noise_scale[j] * eps[j, k] with corr(eps[j, k], eps[j, k']) = rho,
    corr(eps[j, k], eps[j', k]) = tau and rho * tau otherwise (Kronecker structure), shape (n_draws, n, n)"""
    factor_communities = _correlation_factor(n_communities, tau)
    factor_candidates = _correlation_factor(n_communities, rho)
    standard = np.random.default_rng(seed).standard_normal((n_draws, n_communities, n_communities))
    noise = np.einsum("ja,dab,kb->djk", factor_communities, standard, factor_candidates)
    return mu[None, :, :] + np.asarray(noise_scale, dtype=float)[None, :, None] * noise


def standard_effect_sizes(local_gain: float) -> list[dict]:
    """The three simulation scenarios (useless transfer, complete transfer, no local gain) as log-ratio means for a
    local MAE gain `local_gain` (a share, e.g. 0.1)."""
    log_gain = float(np.log(1.0 - local_gain))
    return [dict(name=SCENARIO_USELESS_TRANSFER, mu_local=log_gain, mu_transfer=0.0),
            dict(name=SCENARIO_COMPLETE_TRANSFER, mu_local=log_gain, mu_transfer=log_gain),
            dict(name=SCENARIO_NO_LOCAL_GAIN, mu_local=0.0, mu_transfer=0.0)]


def used_calibrated_tau(tau_calibrated: float | None) -> float | None:
    """The calibrated tau as used: below 0 clamped to 0 (a negative correlation can only lower P(supported |
    useless transfer), so 0 is the conservative value); the one definition of the clamp"""
    return None if tau_calibrated is None else max(float(tau_calibrated), 0.0)


def label_operating_characteristics(rule: dict, blocks_per_community: dict, noise_sd: float, effect_sizes: list[dict],
                                    n_draws: int, seed: int, tau_calibrated: float | None = None,
                                    stress_tau: float | None = None) -> pd.DataFrame:
    """P(label | effect) per (rho, tau, effect) for one set of communities.

    log R[j, k] = mu + s_j * eps with s_j = noise_sd / sqrt(B_j), B_j the blocks community j covers; R[j, default]
    = 1; donors by the LOCO rule on the drawn matrix; labels coded as in `loco_summary`. Each effect of one
    (rho, tau) uses the same standard draws. `effect_sizes` are dicts with name, mu_local, mu_transfer (log ratios).
    A calibrated tau below 0 is clamped to 0 (`used_calibrated_tau`); `tau_raw` carries the value before clamping,
    `tau` the one used. A calibrated tau of 1 or more raises.
    With `stress_tau` each rho gets further rows with `tau_setting == "stress"` at that fixed tau (seed index after
    the rule's taus, so the rows of the rule are unchanged). They describe a harsher dependence and enter neither
    `worst_case_by_b` nor `choose_b`.
    """
    if n_draws < 1:
        raise ValueError(f"n_draws must be at least 1, got {n_draws}")
    if noise_sd < 0:
        raise ValueError(f"noise_sd must not be negative, got {noise_sd}")
    communities = sorted(int(community) for community in blocks_per_community)
    if len(communities) < 3:
        raise ValueError(f"the label needs at least 3 communities, got {len(communities)}")
    blocks = np.array([blocks_per_community[community] for community in communities])
    if (blocks < 1).any():
        raise ValueError(f"blocks per community must be at least 1, got {dict(zip(communities, blocks))}")
    settings = rule["label_simulation"]
    noise_scale = noise_sd / np.sqrt(blocks)
    tau_entries = list(settings["tau"]) + ([] if stress_tau is None else [stress_tau])
    rows = []
    for rho_index, rho in enumerate(settings["rho"]):
        for tau_index, tau_entry in enumerate(tau_entries):
            if tau_index == len(settings["tau"]):
                tau = tau_raw = float(tau_entry)
                tau_setting = STRESS_SETTING
            elif tau_entry == "calibrated":
                if tau_calibrated is None:
                    raise ValueError("tau 'calibrated' needs tau_calibrated from the block calibration")
                tau_raw, tau_setting = float(tau_calibrated), "calibrated"
                tau = used_calibrated_tau(tau_raw)
            else:
                tau = tau_raw = float(tau_entry)
                tau_setting = format(tau_entry, "g")
            for effect in effect_sizes:
                mu = np.full((len(communities),) * 2, float(effect["mu_transfer"]))
                np.fill_diagonal(mu, float(effect["mu_local"]))
                draws = simulate_log_ratio_draws(len(communities), noise_scale, rho, tau, mu, n_draws,
                                                 [seed, rho_index, tau_index])
                codes = label_codes_for_draws(draws, rule["labels"])
                rows.append(dict(
                    rho=rho, tau=tau, tau_raw=tau_raw, tau_setting=tau_setting, scenario=effect["name"],
                    mu_local=float(effect["mu_local"]), mu_transfer=float(effect["mu_transfer"]),
                    n_communities=len(communities), min_blocks=int(blocks.min()), max_blocks=int(blocks.max()),
                    noise_sd=float(noise_sd), n_draws=n_draws,
                    p_tuning_null=float((codes == 0).mean()), p_transfer_supported=float((codes == 1).mean()),
                    p_transfer_not_supported=float((codes == 2).mean())))
    return pd.DataFrame(rows)


def _worst_rates_by_b(oc_table: pd.DataFrame, b_rule: dict, tau_settings: list[str]) -> list[dict]:
    log_gain = float(np.log(1.0 - b_rule["local_gain"]))
    oc_table = oc_table.assign(tau_setting=oc_table["tau_setting"].astype(str))
    rows = []
    for n_blocks in b_rule["candidates"]:
        worst_supported, worst_null = 0.0, 0.0
        for target, n_communities in b_rule["n_communities"].items():
            for rho in b_rule["rho"]:
                for tau_setting in tau_settings:
                    rho_matches = pd.Series(np.isclose(oc_table["rho"], rho), index=oc_table.index)
                    cell = pd.DataFrame(oc_table[(oc_table["B"] == n_blocks) & (oc_table["target"] == target)
                                                 & rho_matches & (oc_table["tau_setting"] == tau_setting)])
                    where = f"B={n_blocks}, target={target}, rho={rho}, tau={tau_setting}"
                    useless = pd.DataFrame(cell[cell["scenario"] == SCENARIO_USELESS_TRANSFER])
                    if useless.empty:
                        raise ValueError(f"oc table is missing the '{SCENARIO_USELESS_TRANSFER}' row for {where}")
                    if (cell["n_communities"] != n_communities).any():
                        raise ValueError(f"oc table n_communities {sorted(cell['n_communities'].unique())} differs "
                                         f"from the rule's {n_communities} for {where}")
                    gain_rows = pd.DataFrame(cell[pd.Series(np.isclose(cell["mu_local"], log_gain), index=cell.index)])
                    useless_row = useless.iloc[0]
                    if (not np.isclose(useless_row["mu_local"], log_gain) or useless_row["mu_transfer"] != 0.0
                            or gain_rows.empty):
                        raise ValueError(f"oc table rows for {where} do not carry the rule's local gain "
                                         f"{b_rule['local_gain']}")
                    worst_supported = max(worst_supported, float(useless_row["p_transfer_supported"]))
                    worst_null = max(worst_null, float(gain_rows["p_tuning_null"].max()))
        rows.append(dict(B=n_blocks, max_p_supported_given_useless=worst_supported,
                         max_p_null_given_local_gain=worst_null))
    return rows


def worst_case_by_b(oc_table: pd.DataFrame, b_rule: dict) -> pd.DataFrame:
    """Per candidate B the worst case over targets, rho and the rule's tau of P(supported | useless transfer) and
    P(null | local gain), and whether both thresholds hold; rows with `tau_setting == "stress"` are not read"""
    tau_settings = [tau if tau == "calibrated" else format(tau, "g") for tau in b_rule["tau"]]
    rows = _worst_rates_by_b(oc_table, b_rule, tau_settings)
    for row in rows:
        row["qualifies"] = bool(row["max_p_supported_given_useless"] <= b_rule["max_p_supported_given_useless"]
                                and row["max_p_null_given_local_gain"] <= b_rule["max_p_null_given_local_gain"])
    return pd.DataFrame(rows)


def stress_rates_by_b(oc_table: pd.DataFrame, b_rule: dict, stress_tau: float) -> pd.DataFrame:
    """Per candidate B the two error rates of the fixed stress tau (worst case over targets and rho). Descriptive:
    no threshold is applied and nothing here feeds `choose_b`"""
    rows = _worst_rates_by_b(oc_table, b_rule, [STRESS_SETTING])
    return pd.DataFrame([dict(B=row["B"], stress_tau=float(stress_tau),
                              max_p_supported_given_useless=row["max_p_supported_given_useless"],
                              max_p_null_given_local_gain=row["max_p_null_given_local_gain"]) for row in rows])


def choose_b(oc_table: pd.DataFrame, b_rule: dict) -> int:
    """The smallest candidate B whose worst-case error rates stay under the rule's thresholds, else the largest"""
    worst = worst_case_by_b(oc_table, b_rule)
    qualifying = worst.loc[worst["qualifies"], "B"]
    return int(qualifying.min()) if len(qualifying) else int(max(b_rule["candidates"]))


def _find_disallowed(node, path: tuple, found: list[str]) -> None:
    if node is None:
        if not any(path[:len(subtree)] == subtree for subtree in NULLABLE_SUBTREES):
            found.append("null at " + ".".join(str(part) for part in path))
    elif isinstance(node, float) and not np.isfinite(node):
        found.append("non-finite number at " + ".".join(str(part) for part in path))
    elif isinstance(node, dict):
        for key, child in node.items():
            _find_disallowed(child, path + (key,), found)
    elif isinstance(node, list):
        for position, child in enumerate(node):
            _find_disallowed(child, path + (position,), found)


def _check_donor_name(name, where: str) -> None:
    if not isinstance(name, str) or not (name == DEFAULT_CANDIDATE or name.isdigit()):
        raise ValueError(f"transfer record {where}: donor must be a community id string or '{DEFAULT_CANDIDATE}', "
                         f"got {name!r}")


def _check_resolved(resolved, where: str, stage: str) -> None:
    keys = set(resolved) if isinstance(resolved, dict) else set()
    if not set(RESOLVED_KEYS) <= keys <= {*RESOLVED_KEYS, *OPTIONAL_RESOLVED_KEYS}:
        raise ValueError(f"transfer record {where}: expected the keys {RESOLVED_KEYS} and optionally "
                         f"{OPTIONAL_RESOLVED_KEYS}")
    if "window" in resolved and not (isinstance(resolved["window"], str) and resolved["window"]):
        raise ValueError(f"transfer record {where}: window must be a non-empty label such as '26w'")
    features = resolved["x_features"]
    if not isinstance(features, list) or not features or not all(isinstance(name, str) and name for name in features):
        raise ValueError(f"transfer record {where}: x_features must be a non-empty list of names")
    if not isinstance(resolved["model_params"], dict):
        raise ValueError(f"transfer record {where}: model_params must be an object")
    if resolved["source"] not in RESOLVED_SOURCES:
        raise ValueError(f"transfer record {where}: source {resolved['source']!r} not in {RESOLVED_SOURCES}")
    if stage == "fs" and resolved["model_params"]:
        raise ValueError(f"transfer record {where}: an fs candidate runs at default hyperparameters, model_params "
                         "must be empty")


def _check_pair(pair, where: str) -> None:
    if not isinstance(pair, dict) or not {"fs", "hp"} <= set(pair):
        raise ValueError(f"transfer record {where}: needs an 'fs' and an 'hp' entry")
    for stage in STAGES:
        _check_resolved(pair[stage], f"{where}.{stage}", stage)
    if pair["fs"]["x_features"] != pair["hp"]["x_features"]:
        raise ValueError(f"transfer record {where}: the fs and hp features differ, one donor carries one feature set")


def _check_net_entry(entry, where: str) -> None:
    if not isinstance(entry, dict) or "hp" not in entry:
        raise ValueError(f"transfer record {where}: needs an 'hp' entry")
    if "fs" in entry:
        raise ValueError(f"transfer record {where}: a net record carries no fs entry")
    _check_resolved(entry["hp"], f"{where}.hp", "hp")


def _record_stages(record: dict) -> tuple:
    """STAGES for a tree record (no `arm_kind`), NET_STAGES for `arm_kind: "net"`; any other value is refused"""
    if "arm_kind" not in record:
        return STAGES
    if record["arm_kind"] != ARM_KIND_NET:
        raise ValueError(f"transfer record arm_kind {record['arm_kind']!r}: only {ARM_KIND_NET!r} is defined, a tree "
                         "record carries no arm_kind")
    return NET_STAGES


def _check_sha_mapping(mapping, name: str) -> None:
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(f"transfer record {name} must be a non-empty mapping path -> sha256")
    for path, sha in mapping.items():
        if not isinstance(sha, str) or not SHA256_PATTERN.fullmatch(sha):
            raise ValueError(f"transfer record {name}[{path}] is not a sha256")


def _mapping_of(parent, key: str, where: str) -> dict:
    if not isinstance(parent, dict):
        raise ValueError(f"transfer record {where} must be an object, got {type(parent).__name__}")
    child = parent.get(key, {})
    if not isinstance(child, dict):
        raise ValueError(f"transfer record {where}[{key}] must be an object, got {type(child).__name__}")
    return child


def validate_transfer_record(record: dict) -> None:
    """Checks a transfer record against `TRANSFER_RECORD_SCHEMA`.

    Checks the required keys, that no null (outside `readout`) or non-finite number occurs, the string, boolean and
    sha256 fields, `tuning_end` (ISO timestamp with UTC offset), the `transfer`, `loco` and `local` entries per
    stage (`fs` and `hp` for a tree record, `hp` only for `arm_kind: "net"`), that every donor entry equals the local
    entry of its donor (or the default for donor `default`) and no LOCO donor is its own community, the trial
    counts, the labels, and the `study_records` and `check_cells` mappings of path to sha256.

    Raises:
        ValueError: the first violation found, naming the key.
    """
    missing = [key for key in TRANSFER_RECORD_KEYS if key not in record]
    if missing:
        raise ValueError(f"transfer record lacks keys {missing}")
    if record["schema"] != TRANSFER_RECORD_SCHEMA:
        raise ValueError(f"transfer record schema {record['schema']!r}, expected {TRANSFER_RECORD_SCHEMA!r}")
    disallowed: list[str] = []
    _find_disallowed(record, (), disallowed)
    if disallowed:
        raise ValueError(f"transfer record holds values that may not be there: {disallowed}")
    if record["target"] not in TARGETS:
        raise ValueError(f"transfer record target {record['target']!r} not in {TARGETS}")
    for key in ("arm", "selection_tier", "git_commit", "written_at"):
        if not isinstance(record[key], str) or not record[key]:
            raise ValueError(f"transfer record {key} must be a non-empty string")
    if not isinstance(record["git_dirty"], bool):
        raise ValueError("transfer record git_dirty must be a boolean")
    for key in ("rule_sha256", "ratio_matrix_csv_sha256"):
        if not isinstance(record[key], str) or not SHA256_PATTERN.fullmatch(record[key]):
            raise ValueError(f"transfer record {key} must be a sha256 hex digest, got {record[key]!r}")
    tuning_end = record["tuning_end"]
    if not isinstance(tuning_end, str) or not OFFSET_PATTERN.search(tuning_end):
        raise ValueError(f"transfer record tuning_end must be an ISO timestamp with a UTC offset, got {tuning_end!r}")
    pd.Timestamp(tuning_end)

    stages = _record_stages(record)
    net = stages == NET_STAGES
    check_entry = _check_net_entry if net else _check_pair
    _check_donor_name(record["donor"], "donor")
    check_entry(record["transfer"], "transfer")
    loco, local = record["loco"], record["local"]
    if not isinstance(loco, dict) or not loco or not isinstance(local, dict) or set(loco) != set(local):
        raise ValueError("transfer record local and loco must be non-empty mappings over the same communities")
    for community, entry in loco.items():
        _check_donor_name(entry.get("donor") if isinstance(entry, dict) else None, f"loco[{community}]")
        check_entry(entry, f"loco[{community}]")
        if entry["donor"] == community:
            raise ValueError(f"transfer record loco[{community}]: donor is the community itself")
        check_entry(local[community], f"local[{community}]")
    for name, entry in [("transfer", dict(donor=record["donor"], **record["transfer"])),
                        *[(f"loco[{community}]", entry) for community, entry in loco.items()]]:
        if entry["donor"] == DEFAULT_CANDIDATE:
            if any(entry[stage]["source"] != "default" or entry[stage]["model_params"] for stage in stages):
                raise ValueError(f"transfer record {name}: donor 'default' must resolve to the default")
        elif entry["donor"] not in local:
            raise ValueError(f"transfer record {name}: donor {entry['donor']} has no local entry in {sorted(local)}")
        elif any(entry[stage] != local[entry["donor"]][stage] for stage in stages):
            raise ValueError(f"transfer record {name}: differs from the local parameters of its donor "
                             f"{entry['donor']}")

    n_trials = record["n_trials"]
    donor_trials = _mapping_of(n_trials, "donor", "n_trials")
    local_trials = _mapping_of(n_trials, "local", "n_trials")
    counts = [donor_trials.get(stage) for stage in stages]
    for community in local:
        counts += [_mapping_of(local_trials, community, "n_trials.local").get(stage) for stage in stages]
    if any(isinstance(count, bool) or not isinstance(count, int) or count < 0 for count in counts):
        raise ValueError("transfer record n_trials must hold non-negative integers for the donor and every "
                         "local community, both stages")
    if net and ("fs" in donor_trials or any("fs" in _mapping_of(local_trials, community, "n_trials.local")
                                            for community in local)):
        raise ValueError("transfer record n_trials: a net record carries no fs count")
    label = record["label"]
    if net:
        if not isinstance(label, dict) or set(label) != {"hp"} or label["hp"] not in LABELS:
            raise ValueError(f"transfer record label of a net arm must map hp (and nothing else) to one of {LABELS}")
    elif not isinstance(label, dict) or set(label) != set(STAGES) or any(label[s] not in LABELS for s in STAGES):
        raise ValueError(f"transfer record label must map fs and hp to one of {LABELS}")
    if "readout" in record:
        if not isinstance(record["readout"], dict):
            raise ValueError("transfer record readout must be an object")
        if net and "fs" in record["readout"]:
            raise ValueError("transfer record readout: a net record carries no fs read-out")
    _check_sha_mapping(record["study_records"], "study_records")
    _check_sha_mapping(record["check_cells"], "check_cells")


def build_transfer_record(parameters: dict, *, arm: str, target: str, tuning_end: str, rule_sha256: str,
                          selection_tier: str, label: dict, readout: dict, ratio_matrix_csv_sha256: str,
                          study_records: dict, check_cells: dict, git_commit: str, git_dirty: bool,
                          written_at: str | None = None, arm_kind: str | None = None) -> dict:
    """A transfer record from the output of `transfer_parameters` and the provenance of the evaluation, checked by
    `validate_transfer_record`; `write_transfer_record` and `read_transfer_record` take it from there.
    `arm_kind="net"` marks the hp-only record of a net arm; a tree record carries no `arm_kind` key."""
    record = copy.deepcopy(dict(
        schema=TRANSFER_RECORD_SCHEMA, arm=arm, target=target, tuning_end=tuning_end, rule_sha256=rule_sha256,
        selection_tier=selection_tier, donor=parameters["donor"], transfer=parameters["transfer"],
        loco=parameters["loco"], local=parameters["local"], n_trials=parameters["n_trials"], label=label,
        readout=readout, ratio_matrix_csv_sha256=ratio_matrix_csv_sha256, study_records=study_records,
        check_cells=check_cells, git_commit=git_commit, git_dirty=git_dirty,
        written_at=written_at or datetime.now(timezone.utc).isoformat(timespec="seconds")))
    if arm_kind is not None:
        record["arm_kind"] = arm_kind
    validate_transfer_record(record)
    return record


def write_transfer_record(path, record: dict) -> dict:
    """Validates a copy of `record` (setting `written_at`, UTC, when absent) and writes it atomically as JSON.

    Returns:
        The written record.
    """
    record = copy.deepcopy(dict(record))
    record.setdefault("written_at", datetime.now(timezone.utc).isoformat(timespec="seconds"))
    validate_transfer_record(record)
    text = json.dumps(record, indent=2, allow_nan=False) + "\n"
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp{uuid.uuid4().hex[:8]}")
    try:
        with open(temporary, "w") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return record


def _refuse_constant(name: str):
    raise ValueError(f"transfer record holds the non-JSON constant {name}")


def read_transfer_record(path, expected_sha256: str | None = None) -> dict:
    """Reads and validates a transfer record; the one reader the grid and the tuner use.

    Raises:
        ValueError: the file sha256 differs from `expected_sha256` (when given), the JSON holds NaN or Infinity,
            or the record fails `validate_transfer_record`.
    """
    content = pathlib.Path(path).read_bytes()
    if expected_sha256 is not None:
        actual = hashlib.sha256(content).hexdigest()
        if actual != expected_sha256:
            raise ValueError(f"{path}: sha256 {actual} differs from the expected {expected_sha256}")
    record = json.loads(content.decode("utf-8"), parse_constant=_refuse_constant)
    validate_transfer_record(record)
    return record


CHECK_CELL_COST_KEYS = ("candidate", "stage", "record_sha256", "check_block", "tuning_end", "rule_sha256")
CHECK_CELLS_DIRECTORY = "check_cells"
STUDY_REPLICATE = 1
METERS_WINDOW_HOURS = 168
ATYPICAL_REFERENCE = "all_23_admitted"
ATYPICAL_STATISTIC = "night_generation_share_or_weekly_profile_share"
ATYPICAL_COMBINATION = "any_component_outside"
ATYPICAL_COMPONENTS = ("night_generation_share", "weekly_profile_share")


def tuning_end_text(rule: dict) -> str:
    """The rule's tuning end as ISO 8601 text: local midnight of `tuning_end_local` with its UTC offset."""
    return pd.Timestamp(rule["tuning_end_local"]).tz_localize(rule["timezone"]).isoformat()


def study_record_path(tuning_dir, arm: str, target: str, stage: str, community_id: int) -> pathlib.Path:
    """`<tuning_dir>/studies/study_<study name>.json` of replicate 1."""
    from rec_forecasting_benchmark.benchmark.tuning import tuning_record

    name = tuning_record.study_name(arm, target, stage, community_id, STUDY_REPLICATE)
    return pathlib.Path(tuning_dir) / "studies" / f"study_{name}.json"


def assert_tree_arm(rule: dict, arm: str) -> None:
    """Tree arms only: a tuned net arm has no feature step; its transfer is the hp-only net transfer
    (`assert_net_transfer_rule`)"""
    if arm in rule.get("tuned_net_arms", []):
        raise ValueError(f"arm {arm!r} is a tuned net arm: no feature step, its transfer is the hp-only net transfer")
    if arm not in rule["tuned_arms"]:
        assert_tuned_arm(rule, arm)
        raise ValueError(f"arm {arm!r} is not a tuned tree arm of the rule: {rule['tuned_arms']}")


def assert_net_transfer_rule(rule: dict, arm: str) -> None:
    """The rule's `net_transfer` entry is the one implemented; a missing entry or key
    and any other value are refused with the key's name, there is no default"""
    if "net_transfer" not in rule:
        raise ValueError(f"arm {arm!r} is a tuned net arm: net transfer not specified, the rule has no key "
                         "'net_transfer'")
    entry = rule["net_transfer"]
    if not isinstance(entry, dict):
        raise ValueError(f"arm {arm!r}: the rule's 'net_transfer' must be a mapping, got {entry!r}")
    for key, implemented in NET_TRANSFER_REQUIRED.items():
        if key not in entry:
            raise ValueError(f"arm {arm!r}: net transfer not specified, the rule's net_transfer has no key {key!r} "
                             f"(implemented: {implemented!r})")
        if entry[key] != implemented:
            raise ValueError(f"arm {arm!r}: the rule's net_transfer.{key} is {entry[key]!r}, implemented: "
                             f"{implemented!r}")


def assert_transfer_arm(rule: dict, arm: str) -> None:
    """A tuned tree arm, or a tuned net arm whose rule carries the implemented `net_transfer` entry"""
    if arm in rule.get("tuned_net_arms", []):
        assert_net_transfer_rule(rule, arm)
        return
    assert_tree_arm(rule, arm)


def transfer_stages_of(rule: dict, arm: str) -> tuple:
    """The stages of an arm's transfer: hp only for a tuned net arm, fs and hp for a tree arm"""
    return NET_STAGES if arm in rule.get("tuned_net_arms", []) else STAGES


def assert_tuning_community(rule: dict, target: str, community_id: int) -> None:
    """Raises ValueError unless `community_id` is a tuning community of the rule for `target`."""
    if target not in TARGETS:
        raise ValueError(f"unknown target '{target}'")
    if community_id not in rule["tuning_communities"][target]:
        raise ValueError(f"community {community_id} is not in the rule's tuning_communities for {target}: "
                         f"{rule['tuning_communities'][target]}")


def read_study_records(tuning_dir, rule: dict, arm: str, target: str, expected_rule_sha256: str) -> dict:
    """The fs and hp study record of every tuning community of (arm, target): `records`, `shas` by path and
    `record_shas` by (stage, community). Refuses a missing record, a record of another arm, target, stage, community or
    tuning end, more than one `rule_sha256` among them and a `rule_sha256` that is not the rule file's.
    A tuned net arm has the hp record only (`transfer_stages_of`); no fs record is read for it."""
    from rec_forecasting_benchmark.benchmark.tuning import tuning_record

    assert_transfer_arm(rule, arm)
    paths = {(stage, int(community)): study_record_path(tuning_dir, arm, target, stage, int(community))
             for community in rule["tuning_communities"][target] for stage in transfer_stages_of(rule, arm)}
    missing = sorted(str(path) for path in paths.values() if not path.is_file())
    if missing:
        raise FileNotFoundError(f"{len(missing)} study records are missing, first {missing[0]}")
    records, shas, record_shas = [], {}, {}
    for (stage, community_id), path in paths.items():
        record = tuning_record.read_tuning_record(path)
        found = (record["arm"], record["target"], record["stage"], int(record["community_id"]))
        if found != (arm, target, stage, community_id):
            raise ValueError(f"{path}: record is of {found}, expected {(arm, target, stage, community_id)}")
        if record["tuning_end"] != tuning_end_text(rule):
            raise ValueError(f"{path}: tuning_end {record['tuning_end']} differs from the rule's "
                             f"{tuning_end_text(rule)}")
        records.append(record)
        shas[str(path)] = record_shas[(stage, community_id)] = file_sha256(path)
    rule_shas = sorted({record["rule_sha256"] for record in records})
    if len(rule_shas) > 1:
        raise ValueError(f"the study records of {arm} {target} carry {len(rule_shas)} different rule_sha256 "
                         f"values {rule_shas}: one tagged rule file per arm")
    if rule_shas[0] != expected_rule_sha256:
        raise ValueError(f"the study records of {arm} {target} carry rule_sha256 {rule_shas[0]}, the rule file "
                         f"passed has {expected_rule_sha256}: pass the rule file the arm's studies were tagged with")
    return dict(records=records, shas=shas, record_shas=record_shas)


def check_block_split(rule: dict, first_origin) -> dict:
    """The community's search, gap, check and excluded origins under the rule's selected B"""
    selected = rule["check_blocks"].get("selected_b")
    if selected is None:
        raise ValueError("the rule's check_blocks.selected_b is null or missing: B is fixed before the check cells")
    blocks = tuning_windows.blocks_for_b(rule, int(selected))
    return tuning_windows.validation_origin_split(
        first_origin, rule["tuning_end_local"], blocks, horizon_hours=rule["horizon_hours"],
        timezone=rule["timezone"])


def check_records_against_blocks(records: list[dict], rule: dict, first_origins: dict) -> None:
    """No study record may have scored an origin inside a check block, a gap or an excluded partial block"""
    for record in records:
        _require_offset_timestamps(record)
        origins = pd.DatetimeIndex(pd.to_datetime(record["search_origins"], utc=True)).tz_convert(rule["timezone"])
        split = check_block_split(rule, first_origins[int(record["community_id"])])
        try:
            tuning_windows.check_record_origins(origins, split)
            outside = origins.difference(split["search"])
            if len(outside):
                raise ValueError(f"{len(outside)} origins lie outside the search set S, first {outside[0]}")
        except ValueError as error:
            raise ValueError(f"study record {record['study_name']}: {error}") from error


def _require_offset_timestamps(record: dict) -> None:
    for value in record["search_origins"]:
        if not isinstance(value, str) or not OFFSET_TIMESTAMP_PATTERN.fullmatch(value):
            raise ValueError(f"study record {record['study_name']}: search origin {value!r} is not an ISO timestamp "
                             "with a UTC offset (naive and date-only origins never match a split)")


def check_blocks_of(split: dict) -> dict[int, pd.DatetimeIndex]:
    """The check origins of a `validation_origin_split` grouped by check block id."""
    labelled = split["check_block"]
    return {int(block): pd.DatetimeIndex(labelled.index[labelled.to_numpy() == block])
            for block in sorted(labelled.unique())}


def check_block_tiers(rule: dict, block_id: int, tiers) -> list[str]:
    """Analysis on every block, a diagnostic tier only on blocks that start at or after `aifs_first_origin`"""
    by_id = {int(block["id"]): block for block in rule["check_blocks"]["calendar"]}
    starts_late = pd.Timestamp(by_id[block_id]["start"]) >= pd.Timestamp(rule["aifs_first_origin"])
    return [tier for tier in tiers if tier == SELECTION_TIER or starts_late]


def check_cell_candidates(records: list[dict], rule: dict, stage: str, default_resolved: dict,
                          record_shas: dict) -> dict:
    """{candidate: (resolved, record sha256)} for 'default' and every tuning community; an fs candidate is
    (F_k, default HP), an hp candidate (F_k, H_k). The default has no record, its sha is None.
    A tuned net arm has the hp stage only: its candidates are the default and each hp winner at the control
    features (`default_resolved`); an fs record or stage is refused."""
    _check_default_resolved(default_resolved)
    by_key = {(record["stage"], int(record["community_id"])): record for record in records}
    arm = {record["arm"] for record in records}.pop()
    net = arm in rule.get("tuned_net_arms", [])
    if net:
        assert_net_transfer_rule(rule, arm)
        fs_communities = sorted(community for record_stage, community in by_key if record_stage != "hp")
        if stage != "hp" or fs_communities:
            raise ValueError(f"arm {arm!r} is a tuned net arm: no feature step, no fs check cells (stage {stage!r}, "
                             f"non-hp records of communities {fs_communities})")
    levels = window_levels_of(rule, arm)
    default = copy.deepcopy(default_resolved)
    if levels is not None:
        default["window"] = rule["training_window"]
    candidates = {DEFAULT_CANDIDATE: (default, None)}
    for community_id in sorted(community for record_stage, community in by_key if record_stage == stage):
        resolved = (_net_hp_resolved(by_key, community_id, levels, default_resolved["x_features"]) if net
                    else _resolved_of(by_key, stage, community_id, levels))
        candidates[str(community_id)] = (resolved, record_shas[(stage, community_id)])
    return candidates


def check_cell_spec_hash(resolved: dict, origins, tier: str, input_sha256: dict, rule_sha256: str,
                         record_sha256: str | None, git_commit: str) -> str:
    """First 16 hex digits of the sha256 of a check cell's parameters, origins, tier, input, rule and record hashes
    and commit."""
    payload = dict(resolved=resolved, origins=[pd.Timestamp(origin).isoformat() for origin in origins], tier=tier,
                   input_sha256=input_sha256, rule_sha256=rule_sha256, record_sha256=record_sha256,
                   git_commit=git_commit)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


def check_cell_directory_hash(arm: str, target: str, stage: str, block_id: int) -> str:
    """Subdirectory of a check cell: `<arm>_<target>_<stage>/block<b>`."""
    return f"{arm}_{target}_{stage}/block{block_id}"


def check_cell_for(community_id: int, target: str, arm: str, stage: str, candidate: str, tier: str, window: str,
                   seed: int) -> Cell:
    """The `Cell` of a check cell; its arm name is `<arm>_<stage>_<candidate>`."""
    return Cell(community_id, target, f"{arm}_{stage}_{candidate}", tier, window, seed)


def assert_check_cell_cost(cost: dict) -> None:
    """Raises ValueError unless the cost record carries every `CHECK_CELL_COST_KEYS` key, non-null (except
    `record_sha256` of the default candidate), and `record_sha256` is a sha256."""
    missing = [key for key in CHECK_CELL_COST_KEYS if key not in cost]
    if missing:
        raise ValueError(f"check cell without its cost keys {missing}")
    null = [key for key in CHECK_CELL_COST_KEYS if cost[key] is None
            and not (key == "record_sha256" and cost["candidate"] == DEFAULT_CANDIDATE)]
    if null:
        raise ValueError(f"check cell with null cost keys {null}")
    sha = cost["record_sha256"]
    if sha is not None and not (isinstance(sha, str) and SHA256_PATTERN.fullmatch(sha)):
        raise ValueError(f"check cell record_sha256 is not a sha256: {sha!r}")


class CheckCellRunner:
    """The fitting side of `run_check_cells`: truncated inputs, the context of a candidate, one cell run.
    Tests replace it; `tuning` is imported inside the methods because `tuning` imports this module."""

    def __init__(self, spec: dict, rule: dict, n_threads: int = 1, device: str | None = None):
        self.spec, self.rule, self.n_threads, self.device = spec, rule, n_threads, device

    def load_inputs(self, community_id: int, tier: str):
        """The community's inputs cut at the tuning end (with the forecast tier unless `tier` is the selection tier)."""
        cut = tuning_windows.tuning_end_utc(self.rule["tuning_end_local"], self.rule["timezone"])
        inputs = tuning_windows.load_truncated_inputs(community_id, self.spec, cut,
                                                      with_forecast=tier != SELECTION_TIER)
        tuning_windows.assert_before(inputs, cut)
        return inputs

    def base_context(self, community_id: int, target: str, arm: str, tier: str, inputs):
        """The tuner's base context of the community on the truncated inputs (`tuning.base_context`)."""
        from rec_forecasting_benchmark.benchmark.tuning import tuning

        return tuning.base_context(community_id, target, arm, self.rule, self.spec, inputs, tier, self.n_threads,
                                   self.device)

    def candidate_context(self, base, resolved: dict, cell: Cell, origins):
        """The context of one candidate: its window, features and hyperparameters applied, run as `cell` on
        `origins`."""
        from rec_forecasting_benchmark.benchmark.tuning import tuning
        from rec_forecasting_benchmark.benchmark.tuning.tuned_parameters import apply_tuned_parameters

        config = tuning.arm_config(self.spec, base.cell.arm, base.cell.target)
        if resolved.get("window") is not None:
            base = tuning.context_for_window(base, resolved["window"], self.spec)
        context = tuning.context_for_config(base, apply_tuned_parameters(config, resolved), self.spec)
        return tuning.with_origins(dataclasses.replace(context, cell=cell), origins)

    def run(self, context):
        """Runs the cell (`cell_runner.run_cell`)."""
        from rec_forecasting_benchmark.benchmark.run import cell_runner

        return cell_runner.run_cell(context)


def run_check_cells(rule: dict, arm: str, target: str, stage: str, records: list[dict], out_root, tiers,
                    *, rule_sha256: str, record_shas: dict, runner, default_resolved: dict,
                    first_origins: dict | None = None, community_ids=None) -> list[dict]:
    """One cell per (community j, candidate, check block, tier) under
    `<out_root>/<arm>_<target>_<stage>/block<b>/`, written by `persistence.write_cell`. j runs over the tuning
    communities of the target (or `community_ids`), the candidates are the default and every tuning community's
    parameters of `stage`. A cell whose spec hash is on disk is not run again. Returns one summary per cell.
    A tuned net arm runs the hp stage only, and its cost record must carry the device measured on the fitted model
    (`cell_runner.run_cell`); a cell without it is refused before the write."""
    assert_transfer_arm(rule, arm)
    net = arm in rule.get("tuned_net_arms", [])
    if net and stage != "hp":
        raise ValueError(f"arm {arm!r} is a tuned net arm: no feature step, no fs check cells, only the hp stage "
                         f"(got stage {stage!r})")
    if stage not in STAGES:
        raise ValueError(f"stage {stage!r} not in {STAGES}")
    tiers = list(tiers)
    unknown = [tier for tier in tiers if tier != SELECTION_TIER and tier not in rule["diagnostic_tiers"]]
    if SELECTION_TIER not in tiers or unknown:
        raise ValueError(f"tiers {tiers}: the selection tier '{SELECTION_TIER}' is required, other tiers must be "
                         f"in diagnostic_tiers {rule['diagnostic_tiers']} (unknown: {unknown})")
    wanted = [int(community) for community in (rule["tuning_communities"][target] if community_ids is None
                                              else community_ids)]
    for community_id in wanted:
        assert_tuning_community(rule, target, community_id)
    candidates = check_cell_candidates(records, rule, stage, default_resolved, record_shas)
    seed, summaries, environment_directories = int(rule["model_seed"]), [], set()
    code = persistence.code_state()
    persistence.assert_code_state(code)
    for community_id in wanted:
        inputs = {tier: runner.load_inputs(community_id, tier) for tier in tiers}
        first = (first_origins or {}).get(community_id)
        if first is None:
            from rec_forecasting_benchmark.benchmark.communities.community_profile import first_trainable_origin

            weeks = int(str(rule["training_window"]).rstrip("w"))
            first = first_trainable_origin(inputs[SELECTION_TIER].hourly["time"].min(), weeks,
                                           int(runner.spec["feature_lookback_hours"]))
        blocks = check_blocks_of(check_block_split(rule, first))
        bases = {}
        for candidate, (resolved, record_sha) in candidates.items():
            window = resolved.get("window") or rule["training_window"]
            for block_id, origins in blocks.items():
                for tier in check_block_tiers(rule, block_id, tiers):
                    cell = check_cell_for(community_id, target, arm, stage, candidate, tier, window, seed)
                    directory_hash = check_cell_directory_hash(arm, target, stage, block_id)
                    if directory_hash not in environment_directories:
                        persistence.write_run_environment(out_root, directory_hash, extra=dict(
                            arm=arm, target=target, stage=stage, tuning_end=tuning_end_text(rule)))
                        environment_directories.add(directory_hash)
                    cell_hash = check_cell_spec_hash(resolved, origins, tier, inputs[tier].input_sha256,
                                                     rule_sha256, record_sha, code["git_commit"])
                    summary = dict(community_id=community_id, candidate=candidate, check_block=block_id, tier=tier,
                                   cell_id=cell.cell_id)
                    if persistence.cell_is_complete(out_root, cell.cell_id, cell_hash, directory_hash):
                        summaries.append(dict(summary, status="resumed"))
                        continue
                    if tier not in bases:
                        bases[tier] = runner.base_context(community_id, target, arm, tier, inputs[tier])
                    result = runner.run(runner.candidate_context(bases[tier], resolved, cell, origins))
                    cost = {**result.cost, "candidate": candidate, "stage": stage, "record_sha256": record_sha,
                            "check_block": int(block_id), "tuning_end": tuning_end_text(rule),
                            "rule_sha256": rule_sha256, "resolved": copy.deepcopy(resolved), "window": window,
                            "input_sha256": dict(inputs[tier].input_sha256)}
                    assert_check_cell_cost(cost)
                    if net and not (isinstance(cost.get("device"), str) and cost["device"]):
                        raise ValueError(f"{cell.cell_id}: the cost record carries no measured device "
                                         f"({cost.get('device')!r}); the device is read off the fitted model")
                    path = persistence.write_cell(out_root, cell, result.predictions, cost,
                                                  result.skipped_counts(), cell_hash, result.skipped,
                                                  directory_hash=directory_hash)
                    summaries.append(dict(summary, status="written", path=str(path),
                                          n_failed_origins=cost.get("n_failed_origins"),
                                          n_origins_scored=cost.get("n_origins_scored"),
                                          device=cost.get("device")))
    return summaries


def read_check_frames(out_root, rule: dict, arm: str, target: str, stage: str, tier: str, candidates: dict,
                      blocks_of_community: dict, rule_sha256: str, *, expected_device: str | None = None
                      ) -> tuple[pd.DataFrame, dict]:
    """The check cells of one stage and tier as the `check_frames` of `ratio_matrix`, and {path: sha256}.

    `blocks_of_community` is {j: {block: origins}}. A cell that is not on disk is refused, as is one whose cost record
    names another candidate, stage, block, record, rule or tuning end, or whose rows hold an origin outside its
    block. Per matrix it also refuses more than one device (and one other than `expected_device`, the search space's,
    when given), not exactly one non-failed model class, a `resolved` that is not the candidate's current one, and
    cells of more than one `git_commit` or of a dirty tree. Nothing is fitted and no cell is recomputed."""
    seed, expected, missing = int(rule["model_seed"]), [], []
    for community_id, blocks in blocks_of_community.items():
        for block_id in blocks:
            if tier not in check_block_tiers(rule, block_id, [SELECTION_TIER, tier]):
                continue
            for candidate, (resolved, record_sha) in candidates.items():
                window = resolved.get("window") or rule["training_window"]
                cell = check_cell_for(community_id, target, arm, stage, candidate, tier, window, seed)
                path = persistence.predictions_path(
                    out_root, cell.cell_id, check_cell_directory_hash(arm, target, stage, block_id))
                expected.append((community_id, candidate, block_id, record_sha, path))
                if not path.is_file():
                    missing.append(str(path))
    if missing:
        raise FileNotFoundError(f"{len(missing)} of {len(expected)} {tier} check cells of {arm} {target} {stage} "
                                f"are missing, first {missing[0]}: run --mode check_cells")
    frames, shas, states = [], {}, {}
    resolved_of_candidate = {candidate: json.loads(json.dumps(resolved, default=str))
                             for candidate, (resolved, _) in candidates.items()}
    for community_id, candidate, block_id, record_sha, path in expected:
        table, info = persistence.read_cell(path)
        cost = info["cost"]
        assert_check_cell_cost(cost)
        wanted = dict(candidate=candidate, stage=stage, record_sha256=record_sha, check_block=block_id,
                      tuning_end=tuning_end_text(rule), rule_sha256=rule_sha256)
        wrong = {key: (cost[key], value) for key, value in wanted.items() if cost[key] != value}
        if wrong:
            raise ValueError(f"{path}: cost record differs from the records and the rule on disk "
                             f"(stored, expected): {wrong}")
        origins = blocks_of_community[community_id][block_id].tz_convert("UTC")
        foreign = pd.DatetimeIndex(table["origin"].unique()).tz_convert("UTC").difference(origins)
        if len(foreign):
            raise ValueError(f"{path}: {len(foreign)} origins lie outside check block {block_id}, first "
                             f"{foreign[0]}")
        if info["cell"]["tier"] != tier or int(info["cell"]["community_id"]) != community_id:
            raise ValueError(f"{path}: the cell is of tier {info['cell']['tier']!r}, community "
                             f"{info['cell']['community_id']}")
        _require_cell_state(path, table, info, resolved_of_candidate[candidate], states, expected_device)
        part = table.assign(community_id=community_id, candidate=candidate, check_block=block_id, tier=tier,
                            target=target)
        frames.append(part[list(CHECK_FRAME_COLUMNS)])
        shas[str(path)] = file_sha256(path)
    return pd.concat(frames, ignore_index=True), shas


def _require_cell_state(path, table: pd.DataFrame, info: dict, resolved: dict, seen: dict,
                        expected_device: str | None) -> None:
    """One device (the expected one), one non-failed model class, current `resolved`, one clean commit"""
    cost, code = info["cost"], info["code"] or {}
    devices = {str(value) for value in table["device"].dropna() if str(value)} or {str(cost.get("device"))}
    classes = {str(value) for value in table["model_class"].dropna() if str(value)} - {"failed"}
    if len(devices) != 1 or (expected_device is not None and devices != {expected_device}):
        raise ValueError(f"{path}: device {sorted(devices)}, expected exactly {expected_device or 'one device'}")
    if len(classes) != 1:
        raise ValueError(f"{path}: model classes {sorted(classes)}, expected exactly one besides 'failed'")
    if json.loads(json.dumps(cost.get("resolved"), default=str)) != resolved:
        raise ValueError(f"{path}: cost.resolved {cost.get('resolved')} is not the current resolution {resolved}")
    if code.get("git_dirty") is not False:
        raise ValueError(f"{path}: written from a tree with git_dirty={code.get('git_dirty')!r}")
    for name, value in (("device", next(iter(devices))), ("model_class", next(iter(classes))),
                        ("git_commit", code.get("git_commit"))):
        if seen.setdefault(name, (value, path))[0] != value:
            raise ValueError(f"{path}: {name} {value!r}, but {seen[name][1]} has {seen[name][0]!r}")


def hp_loco_donors(parameters: dict) -> dict[str, str]:
    """The LOCO donor of each tuning community, `{community: donor}`."""
    return {community: entry["donor"] for community, entry in parameters["loco"].items()}


def fs_stage_readout(ratios: RatioMatrix, donors: dict[str, str], rule: dict,
                     community_meters: pd.Series | None = None, community_atypical: pd.Series | None = None
                     ) -> tuple[pd.DataFrame, str]:
    """The fs-stage read-out with the hp LOCO donors: r_c = R_fs[c, k_hp(-c)] (1 for the default), l_c = R_fs[c, c].
    The donor is never chosen on this matrix (`loco_readout` and `select_candidate` refuse it); the label is
    `loco_summary` of the frame, as for the hp stage."""
    if ratios.stage != "fs" or ratios.tier != rule["selection_tier"]:
        raise ValueError(f"the fs read-out needs the fs matrix of tier '{rule['selection_tier']}', got stage "
                         f"{ratios.stage!r} tier {ratios.tier!r}")
    communities = [int(community) for community in ratios.pooled.index]
    absent = [community for community in communities if str(community) not in donors]
    if absent:
        raise ValueError(f"no hp LOCO donor for communities {absent}")
    rows = []
    for community in communities:
        donor = donors[str(community)]
        local = float(ratios.pooled.loc[community, str(community)])
        transfer = 1.0 if donor == DEFAULT_CANDIDATE else float(ratios.pooled.loc[community, donor])
        best = min(1.0, transfer, local)
        rows.append(dict(
            community_id=community, donor=donor, l_c=local, r_c=transfer,
            q_c=float(np.log(transfer) / np.log(local)) if local < 1 else float("nan"),
            regret_default=1.0 / best - 1.0, regret_transfer=transfer / best - 1.0, regret_local=local / best - 1.0,
            n_origins=int(ratios.n_origins.get(community, 0) or 0),
            log_l_block_sd=_block_log_sd(ratios, community, str(community)),
            log_r_block_sd=_block_log_sd(ratios, community, donor)))
    frame = pd.DataFrame(rows)
    if community_meters is not None:
        frame = frame.merge(_size_strata(communities, community_meters, rule), on="community_id")
    if community_atypical is not None:
        frame["atypical"] = [bool(community_atypical[community]) for community in frame["community_id"]]
    return frame, loco_summary(frame, rule)["label"]


def truncated_hourly(community_id: int, rule: dict, load_hourly=None) -> pd.DataFrame:
    """Hourly targets of the community before the tuning end, read from the community Parquet file"""
    from rec_forecasting_benchmark.benchmark.run import data_loading

    cut = tuning_windows.tuning_end_utc(rule["tuning_end_local"], rule["timezone"])
    hourly = (load_hourly or data_loading.load_community_hourly)(community_id)
    return hourly[hourly["time"] < cut].reset_index(drop=True)


def meters_mean_last_prewindow_week(hourly: pd.DataFrame, rule: dict) -> float:
    """Mean `reporting_count` over the 168 hours before the tuning end of the truncated hourly frame"""
    cut = tuning_windows.tuning_end_utc(rule["tuning_end_local"], rule["timezone"])
    week = hourly[(hourly["time"] >= cut - pd.Timedelta(hours=METERS_WINDOW_HOURS)) & (hourly["time"] < cut)]
    return float(week["reporting_count"].mean()) if len(week) else float("nan")


def community_meters_of(hourly_by_community: dict, rule: dict, communities) -> pd.Series:
    """`meters_mean_last_prewindow_week` per community, indexed by community id."""
    return pd.Series({int(community): meters_mean_last_prewindow_week(hourly_by_community[int(community)], rule)
                      for community in communities}, dtype=float)


SIZE_STRATA_VARIABLE = "meters_mean_last_prewindow_week"


def prewindow_week_hours(hourly: pd.DataFrame, rule: dict) -> int:
    """Hours with a reported `reporting_count` in the 168 hours before the tuning end (complete week: 168)"""
    cut = tuning_windows.tuning_end_utc(rule["tuning_end_local"], rule["timezone"])
    week = hourly[(hourly["time"] >= cut - pd.Timedelta(hours=METERS_WINDOW_HOURS)) & (hourly["time"] < cut)]
    return int(week["reporting_count"].notna().sum())


def size_strata_table(rule: dict, communities, load_hourly=None) -> pd.DataFrame:
    """community_id and the rule's `strata.size.variable` (mean meter count, metering points) per community, computed
    as the transfer read-out does (`truncated_hourly`, `community_meters_of`). A community whose week before the tuning
    end has fewer than 168 reported hours gets NaN (evaluate_families then refuses it); `table.attrs` carries
    `week_hours` {community: reported hours} and `incomplete_week` {community: reason}. Refuses another variable and a
    community without any hour in that week. `build_size_strata_table.py` writes it as the CSV that
    `evaluate_families.py --size_strata_csv` reads."""
    variable = ((rule.get("strata") or {}).get("size") or {}).get("variable")
    if variable != SIZE_STRATA_VARIABLE:
        raise ValueError(f"strata.size.variable is {variable!r}; only {SIZE_STRATA_VARIABLE!r} is implemented")
    community_ids = sorted({int(community) for community in communities})
    hourly_by_community = {community: truncated_hourly(community, rule, load_hourly) for community in community_ids}
    meters = community_meters_of(hourly_by_community, rule, community_ids)
    absent = [int(community) for community, value in meters.items() if not np.isfinite(value)]
    if absent:
        raise ValueError(f"no finite {variable} for communities {absent}: no hours in the week before the tuning end")
    week_hours = {community: prewindow_week_hours(hourly_by_community[community], rule) for community in community_ids}
    incomplete = {community: f"{hours} of {METERS_WINDOW_HOURS} hours reported in the week before the tuning end; no "
                       f"{variable}" for community, hours in week_hours.items() if hours < METERS_WINDOW_HOURS}
    for community in incomplete:
        meters[community] = np.nan
    table = pd.DataFrame({"community_id": [int(community) for community in meters.index],
                          variable: meters.to_numpy(dtype=float)})
    table.attrs.update(week_hours=week_hours, incomplete_week=incomplete)
    return table


def community_atypical_flags(hourly_by_community: dict, rule: dict, communities) -> pd.Series | None:
    """Boolean flag per community from `strata.atypical_profile` of the rule: any component of `components`
    outside the [q_low, q_high] quantiles of the reference communities, statistics of
    `community_profile.describe_community` over the history before the tuning end. None when the rule defines
    no such mapping; an unknown reference, statistic, combination or component raises."""
    from rec_forecasting_benchmark.benchmark.communities import community_profile

    definition = rule.get("strata", {}).get("atypical_profile")
    if not isinstance(definition, dict):
        return None
    implemented = dict(reference=ATYPICAL_REFERENCE, statistic=ATYPICAL_STATISTIC, combination=ATYPICAL_COMBINATION)
    for key, value in implemented.items():
        if definition.get(key) != value:
            raise ValueError(f"strata.atypical_profile.{key} is {definition.get(key)!r}, implemented: {value!r}")
    components = tuple(definition.get("components", ()))
    if components != ATYPICAL_COMPONENTS:
        raise ValueError(f"strata.atypical_profile.components is {list(components)}, implemented: "
                         f"{list(ATYPICAL_COMPONENTS)}")
    low, high = (float(quantile) for quantile in definition["quantiles"])
    reference = sorted({int(community) for members in rule["tuning_communities"].values() for community in members}
                       | set(tuning_windows.all_transfer_communities(rule)))
    last_day = (pd.Timestamp(rule["tuning_end_local"]) - pd.Timedelta(days=1)).date().isoformat()
    statistics = {}
    for community_id in sorted({*reference, *(int(community) for community in communities)}):
        hourly = hourly_by_community[community_id]
        first_day = hourly["time"].min().tz_convert(rule["timezone"]).date().isoformat()
        profile = community_profile.describe_community(hourly, first_day, last_day)
        statistics[community_id] = {name: float(profile[name]) for name in components}
    table = pd.DataFrame.from_dict(statistics, orient="index")
    if table.isna().any().any():
        raise ValueError(f"atypical profile statistics undefined for {sorted(table.index[table.isna().any(axis=1)])}")
    reference_table = table.loc[reference]
    outside = table.lt(reference_table.quantile(low), axis="columns") | table.gt(
        reference_table.quantile(high), axis="columns")
    return outside.any(axis=1).loc[[int(community) for community in communities]]


def _plain(node):
    """JSON-ready copy: numpy scalars to Python, every non-finite float to None"""
    if isinstance(node, dict):
        return {str(key): _plain(value) for key, value in node.items()}
    if isinstance(node, (list, tuple)):
        return [_plain(value) for value in node]
    if isinstance(node, (np.bool_, bool)):
        return bool(node)
    if isinstance(node, (np.integer, int)):
        return int(node)
    if isinstance(node, (np.floating, float)):
        return float(node) if np.isfinite(node) else None
    return node


def ratio_matrix_long(ratios: RatioMatrix) -> pd.DataFrame:
    """R and R_b of one matrix as a long table: stage, tier, kind, community_id, check_block, candidate, ratio"""
    pooled = ratios.pooled.rename_axis(index="community_id",
                                       columns="candidate").stack(future_stack=True).rename("ratio")
    parts = [pooled.reset_index().assign(kind="pooled", check_block=pd.NA)]
    if not ratios.per_block.empty:
        block = ratios.per_block.rename_axis(columns="candidate").stack(future_stack=True).rename("ratio")
        parts.append(block.reset_index().assign(kind="block"))
    long = pd.concat(parts, ignore_index=True).assign(stage=ratios.stage, tier=ratios.tier)
    return long[["stage", "tier", "kind", "community_id", "check_block", "candidate", "ratio"]]


def ratio_matrix_csv_text(matrices: list[RatioMatrix]) -> str:
    """CSV text of the matrices in long form (`ratio_matrix_long`), pooled and per block."""
    return pd.concat([ratio_matrix_long(ratios) for ratios in matrices], ignore_index=True).to_csv(index=False)


def readout_of(frame: pd.DataFrame, ratios: RatioMatrix, rule: dict) -> dict:
    """The read-out as plain JSON values: LOCO summary, per-community rows, origin counts and exclusion reasons."""
    reasons = ratios.exclusions["reason"].value_counts().to_dict() if len(ratios.exclusions) else {}
    return _plain(dict(
        summary=loco_summary(frame, rule), communities=frame.to_dict(orient="records"),
        n_origins={str(community): int(count) for community, count in ratios.n_origins.items()},
        n_origins_excluded=int(len(ratios.exclusions)), exclusion_reasons=reasons,
        n_null_truth_rows=int(ratios.n_null_truth_rows), n_failed_na_rows=int(ratios.n_failed_na_rows)))


def first_origins_of(hourly_by_community: dict, rule: dict, spec: dict) -> dict[int, pd.Timestamp]:
    """First trainable origin per community for the rule's training window and the grid's feature lookback."""
    from rec_forecasting_benchmark.benchmark.communities.community_profile import first_trainable_origin

    weeks = int(str(rule["training_window"]).rstrip("w"))
    return {int(community): first_trainable_origin(hourly["time"].min(), weeks, int(spec["feature_lookback_hours"]))
            for community, hourly in hourly_by_community.items()}


def evaluate_transfer(rule: dict, arm: str, target: str, tuning_dir, rule_sha256: str, spec: dict,
                      default_resolved: dict, code: dict, tiers=(SELECTION_TIER,), load_hourly=None, *,
                      expected_device: str | None = None) -> dict:
    """The transfer evaluation of one (arm, target) from study records and check cells on disk; fits nothing.

    Refuses missing records and cells and any rule sha mismatch (`read_study_records`, `read_check_frames`).
    The donor is chosen on the hp matrix of the selection tier only; the fs label comes from the fs matrix with
    the hp LOCO donors. Returns the transfer record (not yet written), the ratio matrix csv text, the read-out
    frame of both stages and a short account of what the strata used.
    A tuned net arm reads its hp records and hp check cells only: no fs matrix, no fs read-out, no fs label; its
    record carries `arm_kind: "net"` and the hp entries only.

    Returns:
        `record` (the transfer record), `ratio_matrix_csv` (text), `loco_frame` (read-out rows of both stages with a
        `stage` column), `atypical_defined` and `n_check_cells`.
    """
    study = read_study_records(tuning_dir, rule, arm, target, rule_sha256)
    stages = transfer_stages_of(rule, arm)
    records = study["records"]
    communities = [int(community) for community in rule["tuning_communities"][target]]
    definition = rule.get("strata", {}).get("atypical_profile")
    reference = ({int(community) for members in rule["tuning_communities"].values() for community in members}
                 | set(tuning_windows.all_transfer_communities(rule))) if isinstance(definition, dict) else set()
    hourly_by_community = {community: truncated_hourly(community, rule, load_hourly)
                           for community in sorted({*communities, *reference})}
    first_origins = first_origins_of({community: hourly_by_community[community] for community in communities}, rule,
                                     spec)
    check_records_against_blocks(records, rule, first_origins)
    blocks_of_community = {community: check_blocks_of(check_block_split(rule, first_origins[community]))
                           for community in communities}
    root = pathlib.Path(tuning_dir) / CHECK_CELLS_DIRECTORY
    tiers = list(tiers)
    if SELECTION_TIER not in tiers:
        raise ValueError(f"tiers {tiers} must hold the selection tier '{SELECTION_TIER}'")
    matrices, cell_shas = {}, {}
    for stage in stages:
        candidates = check_cell_candidates(records, rule, stage, default_resolved, study["record_shas"])
        for tier in tiers:
            frame, shas = read_check_frames(root, rule, arm, target, stage, tier, candidates, blocks_of_community,
                                            rule_sha256, expected_device=expected_device)
            tier_blocks = {(community, block): origins for community, blocks in blocks_of_community.items()
                           for block, origins in blocks.items()
                           if tier in check_block_tiers(rule, block, [SELECTION_TIER, tier])}
            matrices[(stage, tier)] = ratio_matrix(frame, tier, stage, block_origins=tier_blocks)
            cell_shas.update(shas)
    hp_ratios = matrices[("hp", SELECTION_TIER)]
    parameters = transfer_parameters(records, hp_ratios, rule, default_resolved, stages=stages)
    meters = community_meters_of(hourly_by_community, rule, communities)
    atypical = community_atypical_flags(hourly_by_community, rule, communities)
    hp_frame, hp_label = loco_readout(hp_ratios, rule, meters, atypical)
    donors = hp_loco_donors(parameters)
    if {str(community): donor for community, donor in zip(hp_frame["community_id"], hp_frame["donor"])} != donors:
        raise ValueError("the LOCO donors of the hp read-out differ from those of the transfer parameters")
    if stages == NET_STAGES:
        csv_text = ratio_matrix_csv_text(list(matrices.values()))
        readout = dict(hp=readout_of(hp_frame, hp_ratios, rule), tiers=tiers, atypical_defined=atypical is not None)
        record = build_transfer_record(
            parameters, arm=arm, target=target, tuning_end=tuning_end_text(rule), rule_sha256=rule_sha256,
            selection_tier=rule["selection_tier"], label=dict(hp=hp_label), readout=readout,
            ratio_matrix_csv_sha256=hashlib.sha256(csv_text.encode()).hexdigest(), study_records=study["shas"],
            check_cells=cell_shas, git_commit=code["git_commit"], git_dirty=code["git_dirty"],
            arm_kind=ARM_KIND_NET)
        return dict(record=record, ratio_matrix_csv=csv_text, loco_frame=hp_frame.assign(stage="hp"),
                    atypical_defined=atypical is not None, n_check_cells=len(cell_shas))
    fs_ratios = matrices[("fs", SELECTION_TIER)]
    fs_frame, fs_label = fs_stage_readout(fs_ratios, donors, rule, meters, atypical)
    csv_text = ratio_matrix_csv_text(list(matrices.values()))
    readout = dict(hp=readout_of(hp_frame, hp_ratios, rule), fs=readout_of(fs_frame, fs_ratios, rule),
                   tiers=tiers, atypical_defined=atypical is not None)
    record = build_transfer_record(
        parameters, arm=arm, target=target, tuning_end=tuning_end_text(rule), rule_sha256=rule_sha256,
        selection_tier=rule["selection_tier"], label=dict(fs=fs_label, hp=hp_label), readout=readout,
        ratio_matrix_csv_sha256=hashlib.sha256(csv_text.encode()).hexdigest(), study_records=study["shas"],
        check_cells=cell_shas, git_commit=code["git_commit"], git_dirty=code["git_dirty"])
    loco_frame = pd.concat([fs_frame.assign(stage="fs"), hp_frame.assign(stage="hp")], ignore_index=True)
    return dict(record=record, ratio_matrix_csv=csv_text, loco_frame=loco_frame,
                atypical_defined=atypical is not None, n_check_cells=len(cell_shas))

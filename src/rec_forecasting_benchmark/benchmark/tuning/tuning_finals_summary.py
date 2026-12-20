"""One-row-per-unit summary of the final tuning studies (feature selection `fs`, then hyperparameters `hp`).

A unit is (arm, target, community_id). All objectives here are search objectives on the pre-window search origins, the
handoff chain is default row -> fs winner -> hp winner. They are NOT test results and must not be reported as such.

`failed_origin_share` is the sum of `n_failed_origins` over all fs and hp trials divided by
(number of trials x number of search origins).
"""

import pandas as pd

NOTE = "search objective on pre-window search origins, not a test result"
HANDOFF_TOLERANCE = 1e-9


def _trial_seconds(record: dict) -> float:
    return float(sum((trial.get("fit_seconds") or 0.0) + (trial.get("predict_seconds") or 0.0)
                     for trial in record["trials"]))


def _check_arm_homogeneity(records: list[dict]) -> None:
    for arm in sorted({record["arm"] for record in records}):
        arm_records = [record for record in records if record["arm"] == arm]
        for key in ("device", "git_commit"):
            values = sorted({str(record[key]) for record in arm_records})
            if len(values) > 1:
                raise ValueError(f"arm {arm}: mixed {key} {values}")


def _unit_row(arm: str, target: str, community_id: int, fs: dict, hp: dict) -> dict:
    unit = f"{arm}/{target}/community{community_id}"
    if list(fs["search_origins"]) != list(hp["search_origins"]):
        raise ValueError(f"unit {unit}: search_origins differ between fs and hp")
    fs_objective = fs["winner"]["objective"]
    hp_default = hp["winner"]["default_objective"]
    if abs(hp_default - fs_objective) > HANDOFF_TOLERANCE * max(1.0, abs(fs_objective)):
        raise ValueError(f"unit {unit}: broken handoff, hp default_objective {hp_default} != fs winner {fs_objective}")
    default_objective = fs["winner"]["default_objective"]
    hp_objective = hp["winner"]["objective"]
    n_search_origins = len(fs["search_origins"])
    n_trials = len(fs["trials"]) + len(hp["trials"])
    failed_origins = sum(trial.get("n_failed_origins") or 0 for record in (fs, hp) for trial in record["trials"])
    share = failed_origins / (n_trials * n_search_origins) if n_trials and n_search_origins else float("nan")
    return dict(
        arm=arm, target=target, community_id=community_id, n_search_origins=n_search_origins,
        fs_trials=fs["n_trials_completed"], hp_trials=hp["n_trials_completed"],
        failed_trials=fs["n_trials_failed"] + hp["n_trials_failed"], failed_origin_share=share,
        devices=",".join(sorted({fs["device"], hp["device"]})),
        git_commit=fs["git_commit"] if fs["git_commit"] == hp["git_commit"] else f"{fs['git_commit']},{hp['git_commit']}",
        git_tag=fs["git_tag"] if fs["git_tag"] == hp["git_tag"] else f"{fs['git_tag']},{hp['git_tag']}",
        default_objective=default_objective, fs_objective=fs_objective, hp_objective=hp_objective,
        ratio_hp_to_default=hp_objective / default_objective,
        ratio_fs_to_default=fs_objective / default_objective,
        n_fs_features_selected=len(fs["winner"]["x_features"]),
        study_wall_seconds=_trial_seconds(fs) + _trial_seconds(hp), note=NOTE)


def finals_summary_table(records: list[dict]) -> pd.DataFrame:
    """Join the fs and hp record of each (arm, target, community_id); raises ValueError on an incomplete or
    inconsistent unit"""
    _check_arm_homogeneity(records)
    units: dict[tuple, dict[str, dict]] = {}
    for record in records:
        key = (record["arm"], record["target"], int(record["community_id"]))
        if record["stage"] in units.setdefault(key, {}):
            raise ValueError(f"unit {key}: duplicate {record['stage']} record")
        units[key][record["stage"]] = record
    rows = []
    for (arm, target, community_id), stages in sorted(units.items()):
        missing = {"fs", "hp"} - set(stages)
        if missing:
            raise ValueError(f"unit {arm}/{target}/community{community_id}: missing stage {sorted(missing)}")
        rows.append(_unit_row(arm, target, community_id, stages["fs"], stages["hp"]))
    return pd.DataFrame(rows)

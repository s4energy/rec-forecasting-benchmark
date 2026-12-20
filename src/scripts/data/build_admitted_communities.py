"""Which communities enter the benchmark, decided by fixed criteria.

Writes `admitted_communities.csv` (`--output_csv`), `admission_log.md` beside it and `generation_strata.csv`
(`--generation_strata_csv`) from the community files under `<data root>/communities`. Every criterion is its
own `passes_<name>` column; the two `admitted_*` columns are the conjunctions, so the sample can be audited. This
script is the only source of that file. Targets are coerced to numeric before any check, so a
community whose targets are entirely null cannot pass the completeness check on dtype grounds.

Criteria, per community:

- `min_history`      at least `--min_months` of data before the evaluation window
- `min_meters`       median hourly reporting meter count of at least `--min_meters`
- `outage`           share of hours where the reporting meter count falls below half its trailing
                     168 h median is at most `--max_outage_share`
- `*_null_share`     share of null hours of the target, after numeric coercion, at most `--max_null_share`
- `generation_nonzero`  the community generated anything at all
- `coordinates`      a row in `sites.csv`; coordinates are never computed here
- `min_origins_*`    at least `--min_origins` issue days in the evaluation window whose 72 h horizon
                     holds no outage hour and no null target hour

Consumption is `consumption_kwh`, generation (feed-in) is `generation_kwh`, both summed to hours.
`generation_stratum` ('mixed' or 'pv') is
applied here from an input table: one row per community with `community_id` and `night_producing_generation_share`,
the share of the community's generation supplied by night-producing generating metering points
(see docs/data_schema.md, section Night-producing generation share). A
community is 'mixed' from `MIXED_NIGHT_PRODUCING_SHARE_THRESHOLD` upwards, otherwise 'pv'. The input is
required for every admitted community. `night_generation_share` is the aggregate diagnostic of the
generation in local hours 23-02 and does not enter the stratum. `weather_block` groups communities
whose coordinates in `sites.csv` lie within `--block_diameter_km`.

The defaults are the paper's admission: evaluation window 2025-03-01 to 2026-08-29 in issue days (origins
2025-02-28 to 2026-08-28) and `--min_months 3` (data from 2024-12-01 or earlier).
"""

import argparse
import datetime
import hashlib
import logging
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

from rec_forecasting_benchmark.benchmark.run import data_loading

LOGGER = logging.getLogger("build_admitted_communities")

SITES_SOURCE = "sites.csv"
OUTPUT_CSV = pathlib.Path("outputs/admitted_communities.csv")
GENERATION_STRATA_CSV = pathlib.Path("outputs/generation_strata.csv")
CONSUMPTION_COLUMN = data_loading.CONSUMPTION_COLUMN
GENERATION_COLUMN = data_loading.GENERATION_COLUMN
METER_COUNT_COLUMN = data_loading.METER_COUNT_COLUMN
INTERVALS_PER_HOUR = 4
OUTAGE_MEDIAN_WINDOW_HOURS = 168
OUTAGE_MEDIAN_MIN_PERIODS = 24
OUTAGE_REPORTING_SHARE = 0.5
LOCAL_TIMEZONE = "Europe/Vienna"
NIGHT_LOCAL_HOURS = (23, 0, 1, 2)
MIXED_NIGHT_PRODUCING_SHARE_THRESHOLD = 0.05
HORIZON_START_DAYS = -1
HORIZON_END_DAYS = 2
DAYS_PER_MONTH = 365.25 / 12
KM_PER_DEGREE = 111.32
TARGETS = ("consumption", "generation")
CONSUMPTION_CRITERIA = ["min_history", "min_meters", "outage", "consumption_null_share", "coordinates",
                        "min_origins_consumption"]
GENERATION_CRITERIA = ["min_history", "min_meters", "outage", "generation_null_share",
                       "generation_nonzero", "coordinates", "min_origins_generation"]
SENSITIVITY_EVALUATION_STARTS = ("2025-03-01", "2025-06-01")
SENSITIVITY_MIN_MONTHS = (12, 9, 6, 3)


def list_aggregate_files(sites: pd.DataFrame) -> dict[int, pathlib.Path]:
    """Community file per `community_id` of the sites table, for those that exist; raises FileNotFoundError when none
    does."""
    files = {}
    for community_id in sites.community_id:
        path = data_loading.community_file(int(community_id))
        if path.exists():
            files[int(community_id)] = path
    if not files:
        raise FileNotFoundError(f"no community files under {data_loading.data_root() / data_loading.COMMUNITIES_DIRECTORY}")
    LOGGER.info("%d community files under %s", len(files), data_loading.data_root() / data_loading.COMMUNITIES_DIRECTORY)
    return files


def load_aggregate(path: pathlib.Path) -> pd.DataFrame:
    """The quarter hourly aggregate with the targets and the meter count forced to numeric.

    A community whose targets never carried a value arrives with null-typed object columns; without
    the coercion they would pass a null check on dtype grounds alone.
    """
    columns = ["time", CONSUMPTION_COLUMN, GENERATION_COLUMN, METER_COUNT_COLUMN]
    frame = pd.read_parquet(path, columns=columns)
    frame["time"] = pd.to_datetime(frame["time"], utc=True)
    frame = frame.drop_duplicates("time").sort_values("time").set_index("time")
    for column in columns[1:]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def hourly_frame(quarter_hours: pd.DataFrame) -> pd.DataFrame:
    """Hourly targets and meter count over the full first-to-last range, gaps included as null hours.

    An hourly target is the sum of its four quarter hours and is null unless all four are present;
    a partial hour is an underestimate, not a measurement. The meter count is the mean over the
    quarter hours that exist.
    """
    hours = pd.date_range(quarter_hours.index.min().floor("h"), quarter_hours.index.max().floor("h"),
                          freq="h", tz="UTC")
    resampled = quarter_hours.resample("h")
    return pd.DataFrame({
        "consumption": resampled[CONSUMPTION_COLUMN].sum(min_count=INTERVALS_PER_HOUR),
        "generation": resampled[GENERATION_COLUMN].sum(min_count=INTERVALS_PER_HOUR),
        "meter_count": resampled[METER_COUNT_COLUMN].mean(),
    }).reindex(hours)


def outage_hours(meter_count: pd.Series) -> pd.Series:
    """Hours whose reporting meter count fell below half its trailing week median.

    An outage does not make the aggregate row missing, it makes it smaller, and no forecast can hit
    that. The first hours without a full median are
    treated as not being an outage, as are hours with no count at all — those are null hours and
    are charged to the null share instead.
    """
    trailing_median = meter_count.rolling(OUTAGE_MEDIAN_WINDOW_HOURS, min_periods=OUTAGE_MEDIAN_MIN_PERIODS).median()
    return ((meter_count / trailing_median) < OUTAGE_REPORTING_SHARE).fillna(False)


def night_generation_share(quarter_hours: pd.DataFrame) -> float:
    """Generation in the local night hours over all generation; PV alone gives close to zero."""
    generation = quarter_hours[GENERATION_COLUMN]
    total = generation.sum(min_count=1)
    if not total or pd.isna(total):
        return float("nan")
    local_hour = quarter_hours.index.tz_convert(LOCAL_TIMEZONE).hour
    return float(generation[local_hour.isin(NIGHT_LOCAL_HOURS)].sum() / total)


def valid_origin_count(unusable_hours: pd.Series, evaluation_start: pd.Timestamp,
                       evaluation_end: pd.Timestamp) -> int:
    """Issue days whose 72 h horizon, local midnight D-1 to local midnight D+2, is fully usable.

    A horizon that reaches outside the community's record counts as unusable. AIFS gaps are not
    checked here; the grid driver does that against the forecast archive.
    """
    issue_days = pd.date_range(evaluation_start, evaluation_end, freq="D", tz=LOCAL_TIMEZONE)
    unusable_cumulative = unusable_hours.astype(int).cumsum()
    valid = 0
    for issue_day in issue_days:
        horizon_start = (issue_day + pd.Timedelta(days=HORIZON_START_DAYS)).tz_convert("UTC")
        horizon_end = (issue_day + pd.Timedelta(days=HORIZON_END_DAYS)).tz_convert("UTC")
        if horizon_start < unusable_hours.index[0] or horizon_end > unusable_hours.index[-1] + pd.Timedelta(hours=1):
            continue
        before = unusable_cumulative.loc[:horizon_start - pd.Timedelta(hours=1)]
        unusable_in_horizon = unusable_cumulative.loc[horizon_end - pd.Timedelta(hours=1)] - (before.iloc[-1] if len(before) else 0)
        valid += int(unusable_in_horizon == 0)
    return valid


def months_between(start: pd.Timestamp, end: pd.Timestamp) -> float:
    """Calendar months from `start` to `end`, the day difference as a fraction, never negative.

    Day arithmetic alone makes 2024-12-01 to 2025-06-01 come out at 5.98 months and fail a six
    month bar it plainly meets.
    """
    start, end = start.tz_convert(LOCAL_TIMEZONE), end.tz_convert(LOCAL_TIMEZONE)
    months = (end.year - start.year) * 12 + (end.month - start.month) + (end.day - start.day) / DAYS_PER_MONTH
    return round(max(months, 0.0), 1)


def describe_community(community_id: int, path: pathlib.Path, arguments) -> dict:
    """The admission quantities of one community: span, row counts, months before the evaluation window, median
    meters, null and outage shares, target totals, night generation share and the valid origin count per target
    (null for a target without any value). The window bounds are issue days in Europe/Vienna."""
    evaluation_start = pd.Timestamp(arguments.evaluation_start, tz=LOCAL_TIMEZONE)
    evaluation_end = pd.Timestamp(arguments.evaluation_end, tz=LOCAL_TIMEZONE)
    quarter_hours = load_aggregate(path)
    hourly = hourly_frame(quarter_hours)
    outage = outage_hours(hourly["meter_count"])
    start, end = quarter_hours.index.min(), quarter_hours.index.max()
    night_share = night_generation_share(quarter_hours)
    row = dict(
        community_id=community_id,
        start=start.date().isoformat(),
        end=end.date().isoformat(),
        row_count_15min=len(quarter_hours),
        hours_in_window=len(hourly),
        months_before_window=months_between(start, evaluation_start),
        median_reporting_meters=float(hourly["meter_count"].median()),
        consumption_null_share=float(hourly["consumption"].isna().mean()),
        generation_null_share=float(hourly["generation"].isna().mean()),
        outage_hour_share=float(outage.mean()),
        consumption_kwh_total=float(quarter_hours[CONSUMPTION_COLUMN].sum()),
        generation_kwh_total=float(quarter_hours[GENERATION_COLUMN].sum()),
        night_generation_share=night_share,
    )
    for target in TARGETS:
        # a target that never carried a value has no origins to count, so the column stays null
        row[f"valid_origins_{target}"] = (
            pd.NA if hourly[target].isna().all()
            else valid_origin_count(hourly[target].isna() | outage, evaluation_start, evaluation_end))
    LOGGER.info("community %s: %s to %s, %d hours, median meters %.0f, null cons %.4f gen %.4f, outage %.4f, "
                "night share %s, valid origins cons %s gen %s",
                community_id, row["start"], row["end"], row["hours_in_window"], row["median_reporting_meters"],
                row["consumption_null_share"], row["generation_null_share"], row["outage_hour_share"],
                "nan" if pd.isna(night_share) else f"{night_share:.3f}",
                row["valid_origins_consumption"], row["valid_origins_generation"])
    return row


def snapshot_sha256(communities: pd.DataFrame) -> str:
    """Hash of every community's (community_id, start, end, row count), so a re-run on changed data shows."""
    digest = hashlib.sha256()
    for record in sorted(communities[["community_id", "start", "end", "row_count_15min"]].itertuples(index=False)):
        digest.update(repr(tuple(record)).encode())
    return digest.hexdigest()


def weather_blocks(communities: pd.DataFrame, block_diameter_km: float) -> pd.Series:
    """Complete-linkage blocks of the coordinates of sites.csv, so no block spans more than the diameter.

    Computed over every community with a coordinate, not only the admitted ones, so the block ids
    do not move when a threshold does. Ids are numbered by block size, largest first, ties by the
    smallest community id in the block.
    """
    sited = communities[communities.passes_coordinates]
    mean_lat = np.radians(sited.weather_lat.mean())
    planar_km = np.column_stack([
        (sited.weather_lon - sited.weather_lon.mean()) * KM_PER_DEGREE * np.cos(mean_lat),
        (sited.weather_lat - sited.weather_lat.mean()) * KM_PER_DEGREE,
    ])
    labels = fcluster(linkage(pdist(planar_km), method="complete"), t=block_diameter_km, criterion="distance")
    raw = pd.Series(labels, index=sited.community_id)
    order = sorted(raw.unique(), key=lambda label: (-(raw == label).sum(), raw[raw == label].index.min()))
    blocks = raw.map({label: position + 1 for position, label in enumerate(order)})
    sizes = blocks.value_counts().sort_index()
    LOGGER.info("%d weather blocks at %.0f km diameter over %d sited communities, sizes %s",
                len(sizes), block_diameter_km, len(sited), sizes.tolist())
    for block, members in blocks.groupby(blocks):
        LOGGER.info("block %d: communities %s", block, " ".join(str(community) for community in sorted(members.index)))
    return communities.community_id.map(blocks).astype("Int64")


def apply_criteria(communities: pd.DataFrame, sites: pd.DataFrame, arguments) -> pd.DataFrame:
    """Joins the site coordinates, adds one `passes_<criterion>` column per criterion, the two `admitted_<target>`
    conjunctions and the weather block."""
    communities = communities.merge(
        sites.rename(columns={"lat": "weather_lat", "lon": "weather_lon", "source": "weather_source"}),
        on="community_id", how="left")
    communities["passes_min_history"] = communities.months_before_window >= arguments.min_months
    communities["passes_min_meters"] = communities.median_reporting_meters >= arguments.min_meters
    communities["passes_outage"] = communities.outage_hour_share <= arguments.max_outage_share
    communities["passes_consumption_null_share"] = communities.consumption_null_share <= arguments.max_null_share
    communities["passes_generation_null_share"] = communities.generation_null_share <= arguments.max_null_share
    communities["passes_generation_nonzero"] = communities.generation_kwh_total > 0
    communities["passes_coordinates"] = communities.weather_lat.notna() & communities.weather_lon.notna()
    for target in TARGETS:
        communities[f"valid_origins_{target}"] = communities[f"valid_origins_{target}"].astype("Int64")
        communities[f"passes_min_origins_{target}"] = (
            (communities[f"valid_origins_{target}"] >= arguments.min_origins).fillna(False).astype(bool))
    communities["admitted_consumption"] = communities[[f"passes_{name}" for name in CONSUMPTION_CRITERIA]].all(axis=1)
    communities["admitted_generation"] = communities[[f"passes_{name}" for name in GENERATION_CRITERIA]].all(axis=1)
    communities["weather_block"] = weather_blocks(communities, arguments.block_diameter_km)
    for community_id in communities.community_id[~communities.passes_coordinates]:
        LOGGER.warning("community %s: no row in the sites table, not admitted", community_id)
    return communities


def attach_generation_stratum(communities: pd.DataFrame, share_csv: pathlib.Path) -> pd.DataFrame:
    """Applies the stratum rule to the per community night-producing generation share of the input table.

    A community without an input row gets no stratum, and an admitted one without a stratum is an error:
    no stratum is substituted from another quantity.
    """
    shares = pd.read_csv(share_csv, usecols=["community_id", "night_producing_generation_share"])
    if shares.community_id.duplicated().any():
        raise ValueError(f"{share_csv} holds more than one row for a community_id")
    communities = communities.merge(shares, on="community_id", how="left")
    mixed = communities.night_producing_generation_share >= MIXED_NIGHT_PRODUCING_SHARE_THRESHOLD
    communities["generation_stratum"] = np.where(mixed, "mixed", "pv")
    communities.loc[communities.night_producing_generation_share.isna(), "generation_stratum"] = None
    admitted = communities.admitted_consumption | communities.admitted_generation
    missing = communities.community_id[admitted & communities.generation_stratum.isna()]
    if len(missing):
        raise ValueError(f"admitted communities {sorted(missing)} have no row in {share_csv}")
    LOGGER.info("strata: %s", communities.generation_stratum.value_counts().to_dict())
    return communities


def removal_table(communities: pd.DataFrame) -> pd.DataFrame:
    """Per target and criterion: how many communities fail it, and how many it removes on its own."""
    rows = []
    for target, criteria in (("consumption", CONSUMPTION_CRITERIA), ("generation", GENERATION_CRITERIA)):
        failures = ~communities[[f"passes_{name}" for name in criteria]]
        failures.columns = criteria
        for name in criteria:
            rows.append(dict(
                target=target, criterion=name,
                fails=int(failures[name].sum()),
                sole_failure=int((failures[name] & (failures.sum(axis=1) == 1)).sum()),
                failing_community_ids=" ".join(str(community)
                                               for community in communities.community_id[failures[name]]),
            ))
        rows.append(dict(target=target, criterion="admitted", fails=int(communities[f"admitted_{target}"].sum()),
                         sole_failure=None, failing_community_ids=" ".join(
                             str(community)
                             for community in communities.community_id[communities[f"admitted_{target}"]])))
    table = pd.DataFrame(rows)
    table["sole_failure"] = table.sole_failure.astype("Int64")
    return table


def history_sensitivity(communities: pd.DataFrame, arguments) -> list[str]:
    """Admitted count per target for other history thresholds, every other criterion as computed.

    Only `min_history` is re-evaluated; the origin counts stay those of the run's own window, so the lines
    show how the history threshold alone moves the sample.
    """
    starts = pd.to_datetime(communities.start, utc=True)
    lines = []
    for evaluation_start in SENSITIVITY_EVALUATION_STARTS:
        months = starts.map(lambda start: months_between(start, pd.Timestamp(evaluation_start, tz=LOCAL_TIMEZONE)))
        cells = []
        for min_months in SENSITIVITY_MIN_MONTHS:
            counts = []
            for target, criteria in (("consumption", CONSUMPTION_CRITERIA), ("generation", GENERATION_CRITERIA)):
                others = communities[[f"passes_{name}" for name in criteria if name != "min_history"]].all(axis=1)
                counts.append(int((others & (months >= min_months)).sum()))
            cells.append(f"{min_months} months -> {counts[0]}/{counts[1]}")
        lines.append(f"evaluation start {evaluation_start}: " + ", ".join(cells))
    return lines


def write_admission_log(path: pathlib.Path, table: pd.DataFrame, communities: pd.DataFrame,
                        sensitivity: list[str], arguments) -> None:
    """Writes `admission_log.md`: command, snapshot hash, thresholds, the removal table, the history sensitivity and
    the weather blocks."""
    lines = [
        f"# Admission log, {communities.frozen_on.iloc[0]}",
        "",
        "Command:",
        "",
        "    " + " ".join([sys.executable, *sys.argv]),
        "",
        f"Snapshot `{communities.snapshot_sha256.iloc[0]}` over {len(communities)} community aggregates.",
        "",
        f"Thresholds: min_months {arguments.min_months}, min_meters {arguments.min_meters}, "
        f"max_null_share {arguments.max_null_share}, max_outage_share {arguments.max_outage_share}, "
        f"evaluation window {arguments.evaluation_start} to {arguments.evaluation_end}, "
        f"min_origins {arguments.min_origins}, block_diameter_km {arguments.block_diameter_km}. "
        f"Generation stratum 'mixed' from a night-producing generation share of "
        f"{MIXED_NIGHT_PRODUCING_SHARE_THRESHOLD} of the community's generation, otherwise 'pv'.",
        "",
        "`fails` counts communities failing the criterion; `sole_failure` those the criterion alone removes. "
        "The `admitted` row carries the admitted count and community ids instead.",
        "",
        "| target | criterion | fails | sole_failure | community ids |",
        "|---|---|---|---|---|",
    ]
    for record in table.itertuples(index=False):
        sole = "" if pd.isna(record.sole_failure) else record.sole_failure
        lines.append(f"| {record.target} | {record.criterion} | {record.fails} | {sole} | "
                     f"{record.failing_community_ids} |")
    lines += ["", "Admitted consumption/generation for other history thresholds, every other criterion as computed:", ""]
    lines += [f"- {line}" for line in sensitivity]
    blocks = communities[communities.weather_block.notna()].groupby("weather_block").community_id.apply(
        lambda members: " ".join(str(community) for community in sorted(members)))
    lines += ["", f"Weather blocks at {arguments.block_diameter_km} km, over the {int(communities.passes_coordinates.sum())} "
              "communities with a coordinate:", ""]
    lines += [f"- block {block}: {members}" for block, members in blocks.items()]
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    """Admits the communities and writes table, strata and log; exit code 1 when a target has none admitted."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--evaluation_start", default="2025-03-01",
                        help="first issue day of the evaluation window, inclusive (the origin day is the day before)")
    parser.add_argument("--evaluation_end", default="2026-08-29", help="last issue day of the evaluation window, "
                                                                       "inclusive")
    parser.add_argument("--min_months", type=float, default=3, help="months of data before the evaluation window")
    parser.add_argument("--min_meters", type=float, default=5, help="median hourly reporting meter count")
    parser.add_argument("--max_null_share", type=float, default=0.05, help="share of null hours of the target")
    parser.add_argument("--max_outage_share", type=float, default=0.05,
                        help="share of hours with the meter count below half its trailing 168 h median")
    parser.add_argument("--min_origins", type=int, default=250,
                        help="issue days in the window whose 72 h horizon has no outage and no null target hour")
    parser.add_argument("--block_diameter_km", type=float, default=20,
                        help="complete-linkage cut for the weather blocks of the coordinates of sites.csv")
    parser.add_argument("--night_producing_share_csv", default=None,
                        help="input table: community_id, night_producing_generation_share"
                             " (default: <data_root>/night_producing_generation_share.csv,"
                             " or data/night_producing_generation_share.csv without --data_root)")
    parser.add_argument("--generation_strata_csv", default=str(GENERATION_STRATA_CSV),
                        help="output table: community_id, night_producing_generation_share, generation_stratum")
    parser.add_argument("--output_csv", default=str(OUTPUT_CSV),
                        help="admission table, one row per community and target")
    parser.add_argument("--data_root", default=None, help="data root of docs/data_schema.md")
    parser.add_argument("--sites_csv", default=None, help="sites table; default <data root>/sites.csv")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    pd.set_option("display.width", 220)
    if arguments.data_root:
        data_loading.set_data_root(arguments.data_root)
    arguments.night_producing_share_csv = arguments.night_producing_share_csv or str(
        pathlib.Path(arguments.data_root or "data") / "night_producing_generation_share.csv")

    sites = data_loading.read_sites(arguments.sites_csv).rename(columns={"latitude": "lat", "longitude": "lon"})
    sites = sites.assign(source=SITES_SOURCE)[["community_id", "lat", "lon", "source"]]
    LOGGER.info("%d sites in the sites table", len(sites))

    communities = pd.DataFrame([describe_community(community_id, path, arguments)
                                for community_id, path in list_aggregate_files(sites).items()])
    communities["snapshot_sha256"] = snapshot_sha256(communities)
    communities["frozen_on"] = datetime.date.today().isoformat()
    communities = apply_criteria(communities, sites, arguments)
    communities = attach_generation_stratum(communities, pathlib.Path(arguments.night_producing_share_csv))

    columns = [
        "community_id", "admitted_consumption", "admitted_generation", "start", "end", "months_before_window",
        "row_count_15min", "hours_in_window", "median_reporting_meters", "consumption_null_share",
        "generation_null_share", "outage_hour_share", "valid_origins_consumption", "valid_origins_generation",
        "consumption_kwh_total", "generation_kwh_total", "night_generation_share",
        "night_producing_generation_share", "generation_stratum", "weather_block",
        *[f"passes_{name}" for name in dict.fromkeys(CONSUMPTION_CRITERIA + GENERATION_CRITERIA)],
        "weather_lat", "weather_lon", "weather_source", "snapshot_sha256", "frozen_on",
    ]
    communities = (communities[columns]
                   .sort_values(["admitted_consumption", "admitted_generation", "median_reporting_meters"],
                                ascending=[False, False, False])
                   .reset_index(drop=True))

    table = removal_table(communities)
    sensitivity = history_sensitivity(communities, arguments)
    print("\n" + table.drop(columns="failing_community_ids").to_string(index=False) + "\n")
    print("\n".join(sensitivity) + "\n")
    output_csv = pathlib.Path(arguments.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    communities.to_csv(output_csv, index=False)
    strata_csv = pathlib.Path(arguments.generation_strata_csv)
    strata_csv.parent.mkdir(parents=True, exist_ok=True)
    communities.loc[communities.generation_stratum.notna(),
                    ["community_id", "night_producing_generation_share", "generation_stratum"]].to_csv(strata_csv, index=False)
    write_admission_log(output_csv.with_name("admission_log.md"), table, communities, sensitivity, arguments)
    LOGGER.info("written %s and admission_log.md, snapshot %s", output_csv, communities.snapshot_sha256.iloc[0])

    admitted_consumption = int(communities.admitted_consumption.sum())
    admitted_generation = int(communities.admitted_generation.sum())
    LOGGER.info("admitted: %d for consumption, %d for generation", admitted_consumption, admitted_generation)
    if admitted_consumption == 0 or admitted_generation == 0:
        LOGGER.error("a target has no admitted community")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

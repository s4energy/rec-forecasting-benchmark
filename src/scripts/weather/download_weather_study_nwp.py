"""Downloads point values of one NWP product at the fixed sites, one parquet per run, with provenance.

Writes `<output_dir>/<product>/<YYYYMMDD>_<cycle>.parquet` (columns `nwp_raw.RUN_COLUMNS`, values in the native
unit of the GRIB message) and its `.provenance.json`. A run the bucket does not list is recorded as
`<run>.absent.json`; a run with a field absent from an index (other than radiation at step 0, which has no window)
is not written and `<run>.missing.json` lists every absent (step, channel, member). Requeue-safe and idempotent: a
run with parquet + sidecar, or an absent record, is skipped; parquet files are written atomically.

`--max_seconds` (default 6000) is a time budget, checked before each run: the call then stops with exit code 2
("time budget reached, call again to continue"); rerunning the same command resumes with the pending runs.

Reuses the bucket GET with retry and backoff of `download_nwp_provider_archives.py` (ECMWF answers 503 SlowDown on
cold prefixes). Plain anonymous GET requests, no account, no header beyond the byte range, no identity.
"""
import argparse
import datetime
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.weather import download_nwp_provider_archives as provider_archives
from rec_forecasting_benchmark.benchmark.run.data_loading import set_data_root, sites_csv_path
from rec_forecasting_benchmark.benchmark.run.provenance_writer import write_sidecar
from rec_forecasting_benchmark.weather_study import nwp_raw
from rec_forecasting_benchmark.weather_study.common import (ECMWF_LICENCE, NOAA_LICENCE, has_valid_sidecar, load_sites,
                                                            write_file_sidecar, write_parquet_atomically)
from rec_forecasting_benchmark.utils.cli_lists import joined_list

ABSENT_SUFFIX = ".absent.json"
MISSING_SUFFIX = ".missing.json"


def licence_of(product: str) -> tuple[dict, str]:
    """Licence record and attribution text of the product's provider (ECMWF or NOAA)."""
    spec = nwp_raw.PRODUCTS[product]
    if spec["family"] == "ecmwf":
        return ECMWF_LICENCE, ECMWF_LICENCE["attribution_text"]
    return NOAA_LICENCE, NOAA_LICENCE["attribution_text"].format(model=spec["model"])


def bucket_listing(product: str, day: pd.Timestamp, cycle: str) -> tuple[dict[str, pd.Timestamp], str | None]:
    """LastModified per key of the run, and the AIFS path it was found under (the default path first, then the
    other one: 2025-02-25 00z exists only under `experimental/oper`)"""
    spec = nwp_raw.PRODUCTS[product]
    streams = nwp_raw.aifs_streams_to_try(day) if product == "aifs_single" else [None]
    for stream in streams:
        prefix = spec["listing_prefix"].format(date=day.strftime("%Y%m%d"), cycle=cycle,
                                               stream=stream or nwp_raw.aifs_stream(day))
        modified, token = {}, None
        while True:
            page, token = nwp_raw.parse_listing(
                provider_archives.get(nwp_raw.listing_url(spec["base"], prefix, token)).text)
            modified.update(page)
            if token is None:
                break
        if modified:
            return modified, stream
    return {}, None


def member_list(product: str, members_argument: str | None) -> list[int | None]:
    """Ensemble members to fetch: `[None]` for a deterministic product, all members for None or `all`, else the
    comma separated numbers (an unknown member exits)."""
    spec_members = nwp_raw.PRODUCTS[product]["members"]
    if spec_members is None:
        return [None]
    if members_argument in (None, "all"):
        return spec_members
    chosen = [int(m) for m in members_argument.split(",")]
    unknown = sorted(set(chosen) - set(spec_members))
    if unknown:
        raise SystemExit(f"{product} has no members {unknown}")
    return chosen


def fetch_step(product: str, day: pd.Timestamp, cycle: str, step: int, members: list[int | None],
               sites: pd.DataFrame, listing: dict[str, pd.Timestamp],
               stream: str | None = None) -> tuple[list[dict], list[dict], list[int]]:
    """Rows of one step (all channels, all requested members), the absent fields, and the step if its ECMWF
    `.index` object was absent and the whole GRIB file was read instead"""
    spec = nwp_raw.PRODUCTS[product]
    rows, missing, whole_file = [], [], []
    init = day.tz_localize("UTC") + pd.Timedelta(hours=int(cycle))
    files = [None] if product != "gefs" else members
    for file_member in files:
        key = nwp_raw.object_key(product, day, cycle, step, file_member, stream)
        grib_key = key + nwp_raw.grib_suffix(product)
        index_listed = key + nwp_raw.index_suffix(product) in listing
        if grib_key in listing and not index_listed and spec["index"] == "json":
            content = provider_archives.get(f"{spec['base']}/{grib_key}").content
            whole_file.append(step)
            for channel, param in spec["params"].items():
                wanted = members if spec["members"] else None
                found = nwp_raw.messages_by_parameter(content, param, wanted)
                found_members = {member for member, _ in found}
                absent_members = sorted((m for m in set(wanted or [None]) - found_members
                                         if not nwp_raw.expected_absent_member(product, init, m)),
                                        key=lambda m: -1 if m is None else m)
                if absent_members and not nwp_raw.expected_absent(product, channel, step):
                    missing.extend(dict(step=step, channel=channel, member=m, reason="not in the whole file")
                                   for m in absent_members)
                for member, message in found:
                    rows.extend(nwp_raw.message_rows(message, sites, product, day, cycle, step, channel, member,
                                                     None, listing[grib_key], grib_key))
            continue
        if grib_key not in listing or not index_listed:
            for channel in nwp_raw.CHANNELS:
                if not nwp_raw.expected_absent(product, channel, step):
                    missing.append(dict(step=step, channel=channel, member=file_member, reason="object not listed"))
            continue
        index_text = provider_archives.get(f"{spec['base']}/{key}{nwp_raw.index_suffix(product)}").text
        for channel, param in spec["params"].items():
            if spec["index"] == "json":
                fields = nwp_raw.locate_json_fields(index_text, param, spec["members"] and members)
                found_members = {member for member, _, _ in fields}
                wanted = set(members) if spec["members"] else {None}
                absent_members = sorted((m for m in wanted - found_members
                                         if not nwp_raw.expected_absent_member(product, init, m)),
                                        key=lambda m: -1 if m is None else m)
                ranges = [(member, offset, length, None) for member, offset, length in fields]
            else:
                located = nwp_raw.locate_wgrib_field(index_text, param)
                absent_members = [] if located is not None else [file_member]
                ranges = [] if located is None else [(file_member, located[0], located[1], located[2])]
            if absent_members and not nwp_raw.expected_absent(product, channel, step):
                missing.extend(dict(step=step, channel=channel, member=m, reason="not in index")
                               for m in absent_members)
            for member, offset, length, description in ranges:
                byte_range = f"bytes={offset}-{offset + length - 1}" if length else f"bytes={offset}-"
                content = provider_archives.get(f"{spec['base']}/{grib_key}", headers={"Range": byte_range}).content
                rows.extend(nwp_raw.message_rows(content, sites, product, day, cycle, step, channel, member,
                                                 description, listing[grib_key], grib_key))
    return rows, missing, whole_file


def select_runs(runs: list[tuple[pd.Timestamp, str]], chunk: str | None) -> list[tuple[pd.Timestamp, str]]:
    """The `i/n` contiguous part of the run list (all runs without `chunk`)"""
    if chunk:
        index, parts = (int(part) for part in chunk.split("/"))
        size = -(-len(runs) // parts)
        runs = runs[index * size:(index + 1) * size]
    return runs


def main() -> int:
    """Downloads the pending runs and returns the exit code: 0 complete, 1 a run failed, 2 time budget used up."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--product", required=True, choices=sorted(nwp_raw.PRODUCTS), help="NWP product")
    parser.add_argument("--start", required=True, help="first run day (UTC), inclusive")
    parser.add_argument("--end", required=True, help="last run day (UTC), exclusive")
    parser.add_argument("--cycles", nargs="+", default=None, help="two-digit cycle hours UTC, for example --cycles 00 "
                                                                  "18; default: all cycles of the product")
    parser.add_argument("--members", nargs="+", default=None,
                        help="ensembles: space or comma separated member numbers or `all`")
    parser.add_argument("--steps", nargs="+", default=None,
                        help="restrict to these steps: `first:last:step` (both ends included) or space or comma "
                             "separated; default: all steps of the product and cycle")
    parser.add_argument("--chunk", default=None, help="`i/n`: the i-th of n contiguous parts of the run list")
    parser.add_argument("--sites_csv", default=None, help="sites table; default <data root>/sites.csv")
    parser.add_argument("--data_root", default=None, help="data root of docs/data_schema.md")
    parser.add_argument("--only_sites", nargs="+", default=None, help="site names <lat>_<lon> (four decimals; the site "
                                                                      "column of weather_sites.csv with _ for the "
                                                                      "comma), "
                             "for smoke runs")
    parser.add_argument("--output_dir", default=None,
                        help="archive root; the files go to <output_dir>/<product>/"
                             " (default: <data_root>/weather_downloads/raw,"
                             " or data/weather_downloads/raw without --data_root)")
    parser.add_argument("--n_workers", type=int, default=8, help="parallel requests")
    parser.add_argument("--max_seconds", type=int, default=6000,
                        help="time budget; the run stops before the next run once it is used up")
    parser.add_argument("--tries", type=int, default=provider_archives.MAX_TRIES, help="attempts per object")
    parser.add_argument("--recheck_absent", action="store_true",
                        help="list runs with an absent record again; the record is removed when the run is written")
    args = parser.parse_args()
    args.cycles = joined_list(args.cycles)
    args.members = joined_list(args.members)
    args.steps = joined_list(args.steps)
    args.only_sites = joined_list(args.only_sites)
    provider_archives.MAX_TRIES = args.tries

    spec = nwp_raw.PRODUCTS[args.product]
    cycles = args.cycles.split(",") if args.cycles else list(spec["cycles"])
    members = member_list(args.product, args.members)
    if args.data_root:
        set_data_root(args.data_root)
    args.output_dir = args.output_dir or str(Path(args.data_root or "data") / "weather_downloads/raw")
    sites_file = Path(args.sites_csv) if args.sites_csv else sites_csv_path()
    sites = load_sites(sites_file)
    if args.only_sites:
        unknown = sorted(set(args.only_sites.split(",")) - set(sites["site"]))
        if unknown:
            raise SystemExit(f"--only_sites names no site of {sites_file}: {unknown}")
        sites = sites[sites["site"].isin(args.only_sites.split(","))].reset_index(drop=True)
    output_dir = Path(args.output_dir) / args.product
    output_dir.mkdir(parents=True, exist_ok=True)
    first_day = pd.Timestamp(spec["first_day"])
    days = [d for d in pd.date_range(args.start, args.end, freq="D", inclusive="left") if d >= first_day]
    runs = [(day, cycle) for day in days for cycle in cycles]
    runs = select_runs(runs, args.chunk)
    stem = lambda day, cycle: f"{day.strftime('%Y%m%d')}_{cycle}"  # noqa: E731
    pending = [(day, cycle) for day, cycle in runs
               if not has_valid_sidecar(output_dir / f"{stem(day, cycle)}.parquet")
               and (args.recheck_absent or not (output_dir / f"{stem(day, cycle)}{ABSENT_SUFFIX}").exists())]
    print(f"{args.product}: {len(pending)} of {len(runs)} runs pending, cycles {cycles}, members "
          f"{'-' if members == [None] else len(members)}, sites {len(sites)}", flush=True)
    licence, attribution = licence_of(args.product)
    stop_at = time.time() + args.max_seconds
    started = time.time()
    written = absent = incomplete = failed = 0
    finished = True

    for day, cycle in pending:
        if time.time() > stop_at:
            print("time budget reached, call again to continue", flush=True)
            finished = False
            break
        target = output_dir / f"{stem(day, cycle)}.parquet"
        run_started = time.time()
        try:
            listing, stream = bucket_listing(args.product, day, cycle)
        except Exception as error:  # noqa: BLE001 - one run must not stop the sweep
            print(f"  {stem(day, cycle)}: listing failed {type(error).__name__}: {str(error)[:120]}", flush=True)
            failed += 1
            continue
        if not listing:
            (output_dir / f"{stem(day, cycle)}{ABSENT_SUFFIX}").write_text(json.dumps(
                dict(reason="bucket lists no object for the run", checked_at_utc=datetime.datetime.now(
                    datetime.timezone.utc).isoformat(timespec="seconds"))) + "\n")
            absent += 1
            continue
        rows, missing, broken, whole_file = [], [], None, []
        steps = nwp_raw.steps_of(args.product, cycle)
        if args.steps:
            steps = nwp_raw.parse_steps(args.steps)
            unknown = sorted(set(steps) - set(nwp_raw.steps_of(args.product, cycle)))
            if unknown:
                raise SystemExit(f"{args.product} {cycle}z has no steps {unknown}")
        with ThreadPoolExecutor(max_workers=args.n_workers) as pool:
            futures = {pool.submit(fetch_step, args.product, day, cycle, step, members, sites, listing, stream): step
                       for step in steps}
            for future in as_completed(futures):
                try:
                    step_rows, step_missing, step_whole = future.result()
                    whole_file.extend(step_whole)
                    rows.extend(step_rows)
                    missing.extend(step_missing)
                except Exception as error:  # noqa: BLE001
                    broken = f"step {futures[future]}: {type(error).__name__}: {str(error)[:200]}"
        if broken:
            print(f"  {stem(day, cycle)}: {broken}", flush=True)
            failed += 1
            continue
        if missing:
            record = sorted(missing, key=lambda m: (m["step"], m["channel"], -1 if m["member"] is None else m["member"]))
            (output_dir / f"{stem(day, cycle)}{MISSING_SUFFIX}").write_text(json.dumps(record) + "\n")
            print(f"  {stem(day, cycle)}: {len(record)} fields absent, run not written", flush=True)
            incomplete += 1
            continue
        (output_dir / f"{stem(day, cycle)}{MISSING_SUFFIX}").unlink(missing_ok=True)
        absent_record = output_dir / f"{stem(day, cycle)}{ABSENT_SUFFIX}"
        if absent_record.exists():
            absent_record.replace(output_dir / f"{stem(day, cycle)}.absent_superseded.json")
        frame = nwp_raw.run_frame(rows)
        write_parquet_atomically(frame, target)
        published = frame["published_utc"]
        write_file_sidecar(target, licence=licence, attribution_text=attribution,
                           source=dict(bucket=spec["base"], key_pattern=spec["key"], index=spec["index"],
                                       model=spec["model"], objects=int(frame["object_key"].nunique())),
                           sites_file=sites_file, product=args.product, init_utc=str(frame["init_utc"].iloc[0]),
                           cycle=cycle, steps=steps, members=None if members == [None] else members,
                           members_present=sorted(frame["member"].dropna().unique().tolist()),
                           sites=sites["site"].tolist(), rows=len(frame),
                           published_utc_min=str(published.min()), published_utc_max=str(published.max()),
                           expected_absent="radiation at step 0 (no accumulation/averaging window)",
                           aifs_path=stream, steps_read_whole_file_without_index=sorted(whole_file),
                           sampling=["bilinear", "nearest"], argv=sys.argv,
                           seconds=round(time.time() - run_started, 1))
        written += 1
        if written % 10 == 0:
            rate = written / max(time.time() - started, 1e-9) * 3600
            print(f"  {written} runs written, {rate:.0f} runs/h, at {stem(day, cycle)}", flush=True)
    print(f"done: {written} written, {absent} absent, {incomplete} incomplete, {failed} failed, "
          f"{time.time() - started:.0f} s", flush=True)
    write_sidecar(output_dir / f"download_provenance_{args.start}_{args.end}.json", device=None, model_class=None,
                  seed=None, argv=sys.argv, product=args.product, cycles=cycles,
                  finished_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                  last_invocation=dict(written=written, absent=absent, incomplete=incomplete, failed=failed,
                                       finished=finished))
    if failed:
        return 1
    return 0 if finished else 2


if __name__ == "__main__":
    sys.exit(main())

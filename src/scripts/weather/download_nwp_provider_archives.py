"""Extracts point time series from the open forecast archives of several providers.

Three products are reachable without an account and may be used commercially:

- `ifs`  ECMWF operational, 0.25 deg, 3 hourly to 144 h, CC BY 4.0, archive from 2023-01
- `aifs` ECMWF machine learning, 0.25 deg, 6 hourly, CC BY 4.0, archive from about 2025-03
- `gfs`  NOAA, 0.25 deg, hourly to 120 h, US public domain, archive from 2021-02

A run day the archive does not hold (for example before its start) answers HTTP 404 and is recorded as
`<day>.absent` in the output directory, not retried.

GRIB2 messages are addressable by byte range and every file ships an index of the offsets, so one
field is pulled without touching the rest. The global field is decoded, the configured sites are
sampled out of it and the field is discarded, which keeps the disk cost at the size of the point
series rather than the size of the archive.

Radiation is never an instantaneous value. ECMWF accumulates it in J m^-2 since the start of the
run, NOAA averages it in W m^-2 over a period that restarts every six hours. Both are stored here
as they come, together with the step range they belong to, and converted to a common mean flux in
the processing step, because doing it here would bake one provider's convention into the archive.

`--channels` picks the fields (default `grad,temp`, the archive the tiers are built from). AIFS also
serves dew point, the 10 m wind components, mean sea-level pressure and total precipitation under
the channel names of the INCA columns they correspond to. Every row carries the GRIB `paramId`,
`shortName`, `units` and `stepRange` read from the message itself, next to the `step_range` the
downloader assumes, so a field that changed its encoding is visible in the archive. A field that is
not in the index of a step is never skipped: the day is not written and `<day>.missing.json` lists
every (step, channel, param) that was absent.

`--max_seconds` (default 1800) is a time budget, checked before each batch of run days: the run then stops with exit
code 2 ("time budget reached, call again to continue"). Days already written (or recorded as `.absent` or
`.missing.json`) are skipped on the next call, so rerunning the same command resumes; for a long span pass a larger
`--max_seconds` or rerun until the exit code is 0.

Plain anonymous GET requests, no account, no header beyond the byte range.
"""
import argparse
import hashlib
import json
import random
import os
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import eccodes
import requests
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rec_forecasting_benchmark.benchmark.run.provenance_writer import write_sidecar
from rec_forecasting_benchmark.utils.cli_lists import joined_list

PRODUCTS = {
    "ifs": {
        "base": "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com",
        "index_format": "json",
        "step_hours": 3,
        "channels": {"grad": "ssrd", "temp": "2t"},
        "key": "{date}/{cycle}z/ifs/0p25/oper/{date}{cycle}0000-{step}h-oper-fc",
    },
    "aifs": {
        "base": "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com",
        "index_format": "json",
        "step_hours": 6,
        "channels": {"grad": "ssrd", "temp": "2t", "dew_point_temp": "2d", "uu": "10u", "vv": "10v",
                     "sea_level_pressure": "msl", "precipitation": "tp"},
        "key": "{date}/{cycle}z/aifs-single/0p25/oper/{date}{cycle}0000-{step}h-oper-fc",
    },
    "gfs": {
        "base": "https://noaa-gfs-bdp-pds.s3.amazonaws.com",
        "index_format": "wgrib",
        "step_hours": 3,
        "channels": {"grad": "DSWRF:surface", "temp": "TMP:2 m above ground"},
        "key": "gfs.{date}/{cycle}/atmos/gfs.t{cycle}z.pgrb2.0p25.f{step:03d}",
    },
}

DEFAULT_CHANNELS = ["grad", "temp"]
GRIB_MESSAGE_KEYS = {"param_id": "paramId", "short_name": "shortName", "grib_units": "units",
                     "grib_step_range": "stepRange"}
MISSING_SUFFIX = ".missing.json"

local = threading.local()


class MissingField(RuntimeError):
    """A requested field is not in the index of a step; `missing` lists (step, channel, param)"""

    def __init__(self, missing: list[dict]):
        super().__init__(f"fields absent from the index: {missing}")
        self.missing = missing

# the bucket answers 503 SlowDown on prefixes nobody has touched in a while; the key is there and a
# patient sequential retry gets it, so the ladder has to outlast the throttle rather than give up
MAX_TRIES = 8
MAX_BACKOFF_SECONDS = 12.0
PROVENANCE_FILE = "download_provenance.json"


def session() -> requests.Session:
    """The `requests.Session` of the current thread, created on first use."""
    if not hasattr(local, "session"):
        local.session = requests.Session()
    return local.session


def get(url: str, headers: dict | None = None, tries: int | None = None) -> requests.Response:
    """The buckets return 503 under load often enough that a retry is not optional."""
    last = None
    for attempt in range(tries or MAX_TRIES):
        try:
            response = session().get(url, headers=headers, timeout=120)
            if response.status_code in (200, 206):
                return response
            if response.status_code == 404:
                # a run day the archive never had, retrying it only wastes the budget
                raise RuntimeError(f"{url} -> HTTP 404")
            last = f"HTTP {response.status_code}"
        except requests.RequestException as error:
            last = f"{type(error).__name__}"
        time.sleep(min(2.0*(attempt + 1), MAX_BACKOFF_SECONDS) * (1 + 0.3*random.random()))
    raise RuntimeError(f"{url} -> {last}")


def locate_json(index_text: str, param: str) -> tuple[int, int] | None:
    """Byte offset and length of `param` in an ECMWF JSON-lines index, or None when the index does not list it."""
    for line in index_text.splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        if entry.get("param") == param:
            return entry["_offset"], entry["_length"]
    return None


def locate_wgrib(index_text: str, needle: str) -> tuple[int, int, str] | None:
    """The wgrib index also carries the averaging window, which the GRIB attributes do not."""
    lines = [line for line in index_text.splitlines() if line.strip()]
    offsets = [int(line.split(":")[1]) for line in lines]
    for position, line in enumerate(lines):
        if f":{needle}:" in line:
            start = offsets[position]
            following = [o for o in offsets if o > start]
            end = min(following) if following else None
            description = line.split(":")[5] if len(line.split(":")) > 5 else ""
            return start, (end - start) if end else 4_000_000, description
    return None


def grib_message_keys(content: bytes) -> dict:
    """paramId, shortName, units and stepRange as the message states them"""
    message = eccodes.codes_new_from_message(content)
    try:
        return {column: eccodes.codes_get(message, key) for column, key in GRIB_MESSAGE_KEYS.items()}
    finally:
        eccodes.codes_release(message)


def resolve_channels(product: str, requested: list[str]) -> dict[str, str]:
    """Maps the requested channel names to the product's parameter names; raises ValueError on an unknown channel."""
    known = PRODUCTS[product]["channels"]
    unknown = [channel for channel in requested if channel not in known]
    if unknown:
        raise ValueError(f"{product} has no channels {unknown}; known: {list(known)}")
    return {channel: known[channel] for channel in requested}


def sample(content: bytes, sites: pd.DataFrame) -> tuple[pd.Series, dict]:
    """Decodes one GRIB message and reads the configured points out of the global field."""
    handle, path = tempfile.mkstemp(suffix=".grib2")
    try:
        with os.fdopen(handle, "wb") as raw:
            raw.write(content)
        dataset = xr.open_dataset(path, engine="cfgrib",
                                  backend_kwargs={"indexpath": ""})
        name = list(dataset.data_vars)[0]
        field = dataset[name]
        longitudes = sites["lon"] % 360 if float(field.longitude.max()) > 180 else sites["lon"]
        values = field.sel(latitude=xr.DataArray(sites["lat"].to_numpy(), dims="site"),
                           longitude=xr.DataArray(longitudes.to_numpy(), dims="site"),
                           method="nearest").to_numpy()
        units = field.attrs.get("units")
        if units == "K":
            values = values - 273.15
            units = "degree_Celsius"
        meta = {
            "units": units,
            "step_type": field.attrs.get("GRIB_stepType"),
            "valid_time": pd.Timestamp(dataset.valid_time.values).tz_localize("UTC"),
            **grib_message_keys(content),
        }
        dataset.close()
        return pd.Series(values, index=sites["site"].to_numpy()), meta
    finally:
        Path(path).unlink(missing_ok=True)


def fetch_step(product: str, run_date: pd.Timestamp, cycle: str, step: int,
               sites: pd.DataFrame, channels: list[str] = DEFAULT_CHANNELS) -> list[dict]:
    """Fetches the requested channels of one forecast step of one run and samples them at the sites.

    Args:
        run_date: run day (UTC midnight); `cycle` adds the run hour.
        sites: rows with `site`, `lat`, `lon`.

    Returns:
        One row per site and channel: run and valid time (UTC), step, value as stored by the provider (temperature
        converted from K to degree Celsius), units and the GRIB keys of the message.

    Raises:
        MissingField: a requested channel is not in the step's index (the other channels are still fetched first).
    """
    spec = PRODUCTS[product]
    key = spec["key"].format(date=run_date.strftime("%Y%m%d"), cycle=cycle, step=step)
    base = spec["base"]
    suffix = ".index" if spec["index_format"] == "json" else ".idx"
    grib_suffix = ".grib2" if spec["index_format"] == "json" else ""
    index_text = get(f"{base}/{key}{suffix}").text

    rows, missing = [], []
    for channel, param in resolve_channels(product, channels).items():
        found = (locate_json(index_text, param) if spec["index_format"] == "json"
                 else locate_wgrib(index_text, param))
        if found is None:
            missing.append(dict(step=step, channel=channel, param=param))
            continue
        if spec["index_format"] == "json":
            offset, length = found
            # ECMWF accumulates every flux from the start of the run, so the window is implicit
            step_range = f"0-{step}"
        else:
            offset, length, step_range = found
        content = get(f"{base}/{key}{grib_suffix}",
                      headers={"Range": f"bytes={offset}-{offset+length-1}"}).content
        values, meta = sample(content, sites)
        for site, value in values.items():
            rows.append({"product": product, "run_time": run_date.tz_localize("UTC")
                         + pd.Timedelta(hours=int(cycle)),
                         "step_hours": step, "valid_time": meta["valid_time"],
                         "site": site, "channel": channel, "value": float(value),
                         "units": meta["units"], "step_type": meta["step_type"],
                         "step_range": step_range,
                         **{column: meta[column] for column in GRIB_MESSAGE_KEYS}})
    if missing:
        raise MissingField(missing)
    return rows


def main() -> int:
    """Downloads the pending run days; exit code 0 complete, 1 failed or incomplete days, 2 time budget used up."""
    global MAX_TRIES, MAX_BACKOFF_SECONDS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--product", required=True, choices=sorted(PRODUCTS), help="NWP product of the open archive")
    parser.add_argument("--weather_sites_csv", default=None,
                        help="site table of build_weather_sites.py (site, lat, lon)"
                             " (default: <data_root>/weather_downloads/weather_sites.csv,"
                             " or data/weather_downloads/weather_sites.csv without --data_root)")
    parser.add_argument("--output_dir", default=None,
                        help="archive root; the files go to <output_dir>/<product>/"
                             " (default: <data_root>/weather_downloads/raw,"
                             " or data/weather_downloads/raw without --data_root)")
    parser.add_argument("--start", default="2024-12-01", help="first run day (UTC), inclusive")
    parser.add_argument("--end", default="2026-06-01", help="last run day (UTC), exclusive")
    parser.add_argument("--cycle", default="00", help="run cycle hour UTC, two digits (for example --cycle 12)")
    parser.add_argument("--max_lead", type=int, default=48, help="last forecast step in hours")
    parser.add_argument("--n_workers", type=int, default=12, help="parallel requests")
    parser.add_argument("--max_seconds", type=int, default=1800,
                        help="time budget; the run stops before the next batch once it is used up")
    parser.add_argument("--tries", type=int, default=MAX_TRIES,
                        help="attempts per object; raise it when backfilling a cold prefix that answers SlowDown")
    parser.add_argument("--max_backoff_seconds", type=float, default=MAX_BACKOFF_SECONDS,
                        help="largest wait between two attempts of one object")
    parser.add_argument("--channels", nargs="+", default=",".join(DEFAULT_CHANNELS),
                        help="space or comma separated channel names, see PRODUCTS[product]['channels']")
    parser.add_argument("--data_root", default=None,
                        help="data root of docs/data_schema.md; only sets the default paths of this entry point")
    arguments = parser.parse_args()
    arguments.weather_sites_csv = arguments.weather_sites_csv or str(
        Path(arguments.data_root or "data") / "weather_downloads/weather_sites.csv")
    arguments.output_dir = arguments.output_dir or str(Path(arguments.data_root or "data") / "weather_downloads/raw")
    arguments.channels = joined_list(arguments.channels)
    channels = [channel.strip() for channel in arguments.channels.split(",") if channel.strip()]
    resolve_channels(arguments.product, channels)

    MAX_TRIES = arguments.tries
    MAX_BACKOFF_SECONDS = arguments.max_backoff_seconds

    spec = PRODUCTS[arguments.product]
    steps = list(range(0, arguments.max_lead + 1, spec["step_hours"]))
    sites = pd.read_csv(arguments.weather_sites_csv)
    output_dir = Path(arguments.output_dir)/arguments.product
    output_dir.mkdir(parents=True, exist_ok=True)

    days = pd.date_range(arguments.start, arguments.end, freq="D", inclusive="left")
    pending = [d for d in days if not (output_dir/f"{d.strftime('%Y%m%d')}.parquet").exists()
               and not (output_dir/f"{d.strftime('%Y%m%d')}.absent").exists()
               and not (output_dir/f"{d.strftime('%Y%m%d')}{MISSING_SUFFIX}").exists()]
    print(f"{arguments.product}: {len(pending)} of {len(days)} run days pending, "
          f"{len(steps)} steps each")

    stop_at = time.time() + arguments.max_seconds
    started = time.time()
    done = failed = absent = incomplete = 0
    finished = True

    # the buckets answer 503 when one date prefix is hit by every step at once, so the work is
    # spread over a batch of days and the steps of a single day are never all in flight together
    batch_size = max(1, arguments.n_workers)
    for position in range(0, len(pending), batch_size):
        if time.time() > stop_at:
            print("time budget reached, call again to continue")
            finished = False
            break
        batch = pending[position:position + batch_size]
        collected: dict[pd.Timestamp, list] = {day: [] for day in batch}
        broken: dict[pd.Timestamp, str] = {}
        absent_fields: dict[pd.Timestamp, list] = {}
        tasks = [(day, step) for step in steps for day in batch]
        with ThreadPoolExecutor(max_workers=arguments.n_workers) as pool:
            futures = {pool.submit(fetch_step, arguments.product, day, arguments.cycle,
                                   step, sites, channels): (day, step) for day, step in tasks}
            for future in as_completed(futures):
                day, step = futures[future]
                try:
                    collected[day].extend(future.result())
                except MissingField as error:
                    absent_fields.setdefault(day, []).extend(error.missing)
                except Exception as error:  # noqa: BLE001 - one day must not stop the sweep
                    broken[day] = f"{type(error).__name__}: {error}"
        for day in batch:
            if day in broken:
                if "404" in broken[day]:
                    (output_dir/f"{day.strftime('%Y%m%d')}.absent").write_text(broken[day][:200])
                    absent += 1
                else:
                    print(f"  {day.date()}: {broken[day][:150]}")
                    failed += 1
                continue
            if day in absent_fields:
                record = sorted(absent_fields[day], key=lambda entry: (entry["step"], entry["channel"]))
                (output_dir/f"{day.strftime('%Y%m%d')}{MISSING_SUFFIX}").write_text(json.dumps(record) + "\n")
                print(f"  {day.date()}: {len(record)} fields absent from the index, day not written")
                incomplete += 1
                continue
            pd.DataFrame(collected[day]).to_parquet(
                output_dir/f"{day.strftime('%Y%m%d')}.parquet", index=False)
            done += 1
        if done and position % (batch_size*5) == 0:
            rate = done/max(time.time() - started, 1e-9)
            print(f"  {done} days written, {rate*3600:.0f} days/h, at {batch[-1].date()}")
    print(f"done: {done} written, {absent} absent, {incomplete} incomplete, {failed} failed")
    write_sidecar(output_dir/PROVENANCE_FILE, device=None, model_class=None, seed=None,
                  config=dict(argv=sys.argv, product=arguments.product,
                              channels=resolve_channels(arguments.product, channels),
                              cycle=arguments.cycle, steps=steps, start=arguments.start, end_exclusive=arguments.end,
                              sites=arguments.weather_sites_csv, base=spec["base"], key=spec["key"]),
                  sites_sha256=hashlib.sha256(Path(arguments.weather_sites_csv).read_bytes()).hexdigest(),
                  finished_at_utc=pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
                  last_invocation=dict(written=done, absent=absent, incomplete=incomplete, failed=failed,
                                       finished=finished),
                  files=dict(parquet=len(list(output_dir.glob("*.parquet"))),
                             absent=len(list(output_dir.glob("*.absent"))),
                             missing=len(list(output_dir.glob(f"*{MISSING_SUFFIX}")))))
    if failed or incomplete:
        return 1
    return 0 if finished else 2


if __name__ == "__main__":
    sys.exit(main())

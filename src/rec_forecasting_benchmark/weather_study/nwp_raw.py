"""Raw archive of the weather study: point values of the global NWP products below at the study sites, one parquet
per run.

Products (open buckets, anonymous GET, GRIB2 byte ranges via the bucket index; the global field is decoded and
discarded, only the site values are kept):

| product | bucket | grid | steps | members | radiation as stored |
|---|---|---|---|---|---|
| ifs_hres | ECMWF open data (AWS eu-central-1) `ifs/0p25/oper` | 0.25° | 3 h | - | ssrd J m-2 accumulated from init |
| aifs_single | ECMWF open data `aifs-single/0p25/oper` (2025-02-10..24 `experimental/oper`) | 0.25° | 6 h | - | ssrd J m-2 accumulated |
| ifs_ens | ECMWF open data `ifs/0p25/enfo` (`-ef`) | 0.25° | 3 h | cf + 50 pf | ssrd accumulated |
| gfs | NOAA `noaa-gfs-bdp-pds` `pgrb2.0p25` | 0.25° | 1 h | - | DSWRF W m-2 mean since the last 6-h reset |
| gefs_mean | NOAA `noaa-gefs-pds` `pgrb2sp25/geavg` | 0.25° | 3 h | ensemble mean | DSWRF mean since the last reset |
| gefs | NOAA `noaa-gefs-pds` `pgrb2sp25/gec00, gep01..30` | 0.25° | 3 h | 31 | DSWRF mean since the last reset |

Cycles: 00 UTC plus the cycle that is the latest one published by a 02:00 UTC issue:
12 UTC of the previous day for IFS/ENS (00z appears ~08:30-09:00), 18 UTC for AIFS/GFS/GEFS. Each cycle runs to
the lead that covers 72 h after a 02:00 UTC issue on the next day.

Every row is written twice: `sampling = bilinear` (point score) and `sampling = nearest` (the grid box the site
lies in, with its centre `grid_lat`, `grid_lon`, for the areal score). `published_utc` is the
LastModified time of the GRIB object in the bucket listing, an upper bound of availability.
The message itself is checked: its run date/time, step range end and parameter must be the ones requested.
"""

import json
import math
import xml.etree.ElementTree as ElementTree

import eccodes
import numpy as np
import pandas as pd

ECMWF_BASE = "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com"
GFS_BASE = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
GEFS_BASE = "https://noaa-gefs-pds.s3.amazonaws.com"
S3_NAMESPACE = "{http://s3.amazonaws.com/doc/2006-03-01/}"
CHANNELS = ("ghi", "t2m")
AIFS_OPERATIONAL_PATH_FROM = pd.Timestamp("2025-02-25")

PRODUCTS = {
    "ifs_hres": dict(base=ECMWF_BASE, index="json", step_hours=3, cycles={"00": 72, "12": 90}, family="ecmwf",
                     params={"ghi": "ssrd", "t2m": "2t"}, first_day="2024-11-30",
                     key="{date}/{cycle}z/ifs/0p25/oper/{date}{cycle}0000-{step}h-oper-fc",
                     listing_prefix="{date}/{cycle}z/ifs/0p25/oper/", members=None,
                     model="ECMWF IFS HRES"),
    "aifs_single": dict(base=ECMWF_BASE, index="json", step_hours=6, cycles={"00": 72, "18": 84}, family="ecmwf",
                        params={"ghi": "ssrd", "t2m": "2t"}, first_day="2025-02-10",
                        key="{date}/{cycle}z/aifs-single/0p25/{stream}/{date}{cycle}0000-{step}h-oper-fc",
                        listing_prefix="{date}/{cycle}z/aifs-single/0p25/{stream}/", members=None,
                        model="ECMWF AIFS Single"),
    "ifs_ens": dict(base=ECMWF_BASE, index="json", step_hours=3, cycles={"00": 72, "12": 90}, family="ecmwf",
                    params={"ghi": "ssrd", "t2m": "2t"}, first_day="2024-11-30",
                    key="{date}/{cycle}z/ifs/0p25/enfo/{date}{cycle}0000-{step}h-enfo-ef",
                    listing_prefix="{date}/{cycle}z/ifs/0p25/enfo/", members=list(range(51)),
                    model="ECMWF IFS ENS"),
    "gfs": dict(base=GFS_BASE, index="wgrib", step_hours=1, cycles={"00": 72, "18": 80}, family="noaa",
                params={"ghi": "DSWRF:surface", "t2m": "TMP:2 m above ground"}, first_day="2024-11-30",
                key="gfs.{date}/{cycle}/atmos/gfs.t{cycle}z.pgrb2.0p25.f{step:03d}",
                listing_prefix="gfs.{date}/{cycle}/atmos/gfs.t{cycle}z.pgrb2.0p25.f", members=None,
                model="GFS"),
    "gefs_mean": dict(base=GEFS_BASE, index="wgrib", step_hours=3, cycles={"00": 72, "18": 81}, family="noaa",
                      params={"ghi": "DSWRF:surface", "t2m": "TMP:2 m above ground"}, first_day="2024-11-30",
                      key="gefs.{date}/{cycle}/atmos/pgrb2sp25/geavg.t{cycle}z.pgrb2s.0p25.f{step:03d}",
                      listing_prefix="gefs.{date}/{cycle}/atmos/pgrb2sp25/geavg.t{cycle}z.pgrb2s.0p25.f",
                      members=None, model="GEFS (ensemble mean, geavg)"),
    "gefs": dict(base=GEFS_BASE, index="wgrib", step_hours=3, cycles={"00": 72, "18": 81}, family="noaa",
                 params={"ghi": "DSWRF:surface", "t2m": "TMP:2 m above ground"}, first_day="2024-11-30",
                 key="gefs.{date}/{cycle}/atmos/pgrb2sp25/{member_file}.t{cycle}z.pgrb2s.0p25.f{step:03d}",
                 listing_prefix="gefs.{date}/{cycle}/atmos/pgrb2sp25/ge",
                 members=list(range(31)), model="GEFS (members)"),
}

RUN_COLUMNS = ["site", "init_utc", "valid_utc", "lead_h", "var", "value", "units", "member", "sampling", "grid_lat",
               "grid_lon", "step_range", "step_type", "param_id", "short_name", "published_utc", "object_key"]


def gefs_member_file(member: int) -> str:
    """GEFS file stem of a member: `gec00` for the control, `gepNN` for perturbed member NN."""
    return "gec00" if member == 0 else f"gep{member:02d}"


AIFS_STREAMS = ("oper", "experimental/oper")


def aifs_stream(day: pd.Timestamp) -> str:
    """Default path of a day; the bucket still serves 2025-02-25 00z under `experimental/oper` (`oper` lists nothing
    for it), so the downloader falls back to the other path when one is empty"""
    return "oper" if day >= AIFS_OPERATIONAL_PATH_FROM else "experimental/oper"


def aifs_streams_to_try(day: pd.Timestamp) -> list[str]:
    """Both AIFS bucket paths, the day's default path (`aifs_stream`) first."""
    first = aifs_stream(day)
    return [first, *[s for s in AIFS_STREAMS if s != first]]


IFS_ENS_CONTROL_ABSENT_FROM = pd.Timestamp("2026-05-12 12:00", tz="UTC")


def expected_absent_member(product: str, init_utc: pd.Timestamp, member: int | None) -> bool:
    """The ECMWF open-data `enfo-ef` files carry the control (`type cf`, member 0) up to the 2026-05-12 00z run
    and only `type pf` from the 2026-05-12 12z run on (IFS 50r1). The control is not replaced by anything."""
    return product == "ifs_ens" and member == 0 and init_utc >= IFS_ENS_CONTROL_ABSENT_FROM


def parse_steps(text: str) -> list[int]:
    """`12:39:3` (first:last:step, both ends included) or `12,15,18`"""
    if ":" in text:
        first, last, width = (int(part) for part in text.split(":"))
        return list(range(first, last + 1, width))
    return [int(part) for part in text.split(",")]


def steps_of(product: str, cycle: str) -> list[int]:
    """Forecast steps in hours from 0 to the cycle's last lead, at the product's step width."""
    spec = PRODUCTS[product]
    return list(range(0, spec["cycles"][cycle] + 1, spec["step_hours"]))


def object_key(product: str, day: pd.Timestamp, cycle: str, step: int, member: int | None = None,
               stream: str | None = None) -> str:
    """Bucket key of one step of one run (without the index or GRIB suffix); `member` selects the GEFS member file,
    `stream` the AIFS path (default `aifs_stream(day)`)."""
    spec = PRODUCTS[product]
    fields = dict(date=day.strftime("%Y%m%d"), cycle=cycle, step=step, stream=stream or aifs_stream(day))
    if product == "gefs":
        fields["member_file"] = gefs_member_file(member)
    return spec["key"].format(**fields)


def index_suffix(product: str) -> str:
    """Suffix of the product's index object: `.index` (ECMWF JSON lines) or `.idx` (NOAA wgrib)."""
    return ".index" if PRODUCTS[product]["index"] == "json" else ".idx"


def grib_suffix(product: str) -> str:
    """Suffix of the product's GRIB object: `.grib2` for ECMWF, none for NOAA."""
    return ".grib2" if PRODUCTS[product]["index"] == "json" else ""


def expected_absent(product: str, channel: str, step: int) -> bool:
    """Radiation is a window quantity: at step 0 NOAA has no window at all and ECMWF may omit the zero field"""
    return channel == "ghi" and step == 0


def locate_json_fields(index_text: str, param: str, members: list[int] | None) -> list[tuple[int | None, int, int]]:
    """(member, offset, length) for a parameter; ENS: cf = member 0, pf = its number"""
    found = []
    for line in index_text.splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        if entry.get("param") != param:
            continue
        if members is None:
            if entry.get("type", "fc") not in ("fc",):
                continue
            found.append((None, entry["_offset"], entry["_length"]))
        else:
            member = 0 if entry.get("type") == "cf" else int(entry.get("number", -1))
            if entry.get("type") in ("cf", "pf") and member in members:
                found.append((member, entry["_offset"], entry["_length"]))
    return found


def messages_by_parameter(content: bytes, short_name: str, members: list[int] | None) -> list[tuple[int | None, bytes]]:
    """Whole GRIB file -> (member, message bytes) of one ECMWF parameter, for a step whose `.index` object is
    absent from the bucket while the GRIB object is there.
    Deterministic files carry `type` fc; ENS cf = member 0, pf = its number."""
    import tempfile

    found = []
    with tempfile.TemporaryFile() as stream:
        stream.write(content)
        stream.seek(0)
        while True:
            handle = eccodes.codes_grib_new_from_file(stream)
            if handle is None:
                break
            try:
                message = eccodes.codes_get_message(handle)
                name = eccodes.codes_get(handle, "shortName")
                kind = eccodes.codes_get(handle, "dataType") if eccodes.codes_is_defined(handle, "dataType") \
                    else "fc"
                number = eccodes.codes_get(handle, "number") if eccodes.codes_is_defined(handle, "number") else 0
            finally:
                eccodes.codes_release(handle)
            if name != short_name:
                continue
            if members is None and kind == "fc":
                found.append((None, message))
            elif members is not None and kind in ("cf", "pf"):
                member = 0 if kind == "cf" else int(number)
                if member in members:
                    found.append((member, message))
    return found


def locate_wgrib_field(index_text: str, needle: str) -> tuple[int, int | None, str] | None:
    """(offset, length or None for 'to the end', description of the time window)"""
    lines = [line for line in index_text.splitlines() if line.strip()]
    offsets = [int(line.split(":")[1]) for line in lines]
    for position, line in enumerate(lines):
        if f":{needle}:" in line:
            start = offsets[position]
            following = [o for o in offsets if o > start]
            parts = line.split(":")
            return start, (min(following) - start) if following else None, parts[5] if len(parts) > 5 else ""
    return None


def parse_listing(xml_text: str) -> tuple[dict[str, pd.Timestamp], str | None]:
    """S3 ListObjectsV2 page -> {key: LastModified (UTC)}, continuation token or None"""
    root = ElementTree.fromstring(xml_text)
    modified = {}
    for content in root.findall(f"{S3_NAMESPACE}Contents"):
        key = content.find(f"{S3_NAMESPACE}Key").text
        modified[key] = pd.Timestamp(content.find(f"{S3_NAMESPACE}LastModified").text).tz_convert("UTC")
    truncated = root.find(f"{S3_NAMESPACE}IsTruncated")
    token = root.find(f"{S3_NAMESPACE}NextContinuationToken")
    return modified, (token.text if truncated is not None and truncated.text == "true" and token is not None
                      else None)


def listing_url(base: str, prefix: str, token: str | None = None) -> str:
    """S3 ListObjectsV2 URL of `prefix` (up to 1000 keys), continued at `token` if given."""
    from urllib.parse import quote

    url = f"{base}/?list-type=2&prefix={quote(prefix)}&max-keys=1000"
    return url + (f"&continuation-token={quote(token)}" if token else "")


class GridGeometry:
    """Regular lat-lon grid of a GRIB message (scanning as stated in the message)"""

    def __init__(self, ni: int, nj: int, lat_first: float, lon_first: float, di: float, dj: float,
                 j_positive: bool, i_negative: bool):
        if i_negative:
            raise ValueError("i scanning negatively is not handled")
        self.ni, self.nj, self.lat_first, self.lon_first = ni, nj, lat_first, lon_first
        self.di, self.dj, self.j_positive = di, dj, j_positive

    @classmethod
    def from_message(cls, handle) -> "GridGeometry":
        """Geometry of an eccodes message handle; raises ValueError unless the grid is `regular_ll`."""
        get = lambda key: eccodes.codes_get(handle, key)  # noqa: E731
        if get("gridType") != "regular_ll":
            raise ValueError(f"grid type {get('gridType')}")
        return cls(get("Ni"), get("Nj"), get("latitudeOfFirstGridPointInDegrees"),
                   get("longitudeOfFirstGridPointInDegrees"), get("iDirectionIncrementInDegrees"),
                   get("jDirectionIncrementInDegrees"), bool(get("jScansPositively")),
                   bool(get("iScansNegatively")))

    def fractional_index(self, lat: float, lon: float) -> tuple[float, float]:
        """Fractional (row, column) of a coordinate in the field; longitudes wrap at 360 degrees."""
        row = (lat - self.lat_first) / self.dj if self.j_positive else (self.lat_first - lat) / self.dj
        column = ((lon - self.lon_first) % 360.0) / self.di
        return row, column

    def latitude(self, row: int) -> float:
        """Latitude of grid row `row`."""
        return self.lat_first + row * self.dj if self.j_positive else self.lat_first - row * self.dj

    def longitude(self, column: int) -> float:
        """Longitude of grid column `column`, in (-180, 180]."""
        value = (self.lon_first + column * self.di) % 360.0
        return value - 360.0 if value > 180.0 else value


def sample_points(values: np.ndarray, geometry: GridGeometry, lats, lons) -> dict[str, np.ndarray]:
    """Bilinear value, nearest-grid-point value and that grid point's centre for each (lat, lon)"""
    field = np.asarray(values, dtype=float).reshape(geometry.nj, geometry.ni)
    bilinear, nearest, grid_lat, grid_lon = [], [], [], []
    for lat, lon in zip(lats, lons):
        row, column = geometry.fractional_index(lat, lon)
        r0, c0 = int(math.floor(row)), int(math.floor(column))
        fr, fc = row - r0, column - c0
        c1 = (c0 + 1) % geometry.ni
        r1 = min(r0 + 1, geometry.nj - 1)
        bilinear.append((1 - fr) * (1 - fc) * field[r0, c0] + (1 - fr) * fc * field[r0, c1]
                        + fr * (1 - fc) * field[r1, c0] + fr * fc * field[r1, c1])
        rn, cn = int(round(row)), int(round(column)) % geometry.ni
        nearest.append(field[rn, cn])
        grid_lat.append(geometry.latitude(rn))
        grid_lon.append(geometry.longitude(cn))
    return dict(bilinear=np.array(bilinear), nearest=np.array(nearest), grid_lat=np.array(grid_lat),
                grid_lon=np.array(grid_lon))


MESSAGE_KEYS = ("dataDate", "dataTime", "endStep", "stepRange", "stepType", "paramId", "shortName", "units")


def decode_message(content: bytes) -> tuple[np.ndarray, GridGeometry, dict]:
    """Values, grid geometry and the `MESSAGE_KEYS` (plus the ensemble `number`, if defined) of one GRIB message."""
    handle = eccodes.codes_new_from_message(content)
    try:
        meta = {key: eccodes.codes_get(handle, key) for key in MESSAGE_KEYS}
        meta["number"] = eccodes.codes_get(handle, "number") if eccodes.codes_is_defined(handle, "number") else None
        return eccodes.codes_get_values(handle), GridGeometry.from_message(handle), meta
    finally:
        eccodes.codes_release(handle)


def check_message(meta: dict, day: pd.Timestamp, cycle: str, step: int, member: int | None, product: str) -> None:
    """The bytes must be the requested run, step and member; a misaligned byte range would decode silently"""
    problems = []
    if int(meta["dataDate"]) != int(day.strftime("%Y%m%d")) or int(meta["dataTime"]) != int(cycle) * 100:
        problems.append(f"run {meta['dataDate']} {meta['dataTime']}")
    if int(meta["endStep"]) != step:
        problems.append(f"endStep {meta['endStep']}")
    if member is not None and product == "ifs_ens" and meta["number"] is not None and int(meta["number"]) != member:
        problems.append(f"member {meta['number']}")
    if problems:
        raise ValueError(f"{product} {day.date()} {cycle}z step {step} member {member}: message is {problems}")


def message_rows(content: bytes, sites: pd.DataFrame, product: str, day: pd.Timestamp, cycle: str, step: int,
                 channel: str, member: int | None, step_range: str | None, published: pd.Timestamp | None,
                 key: str) -> list[dict]:
    """Rows of one GRIB message at the sites: two per site (`sampling` bilinear and nearest, with the nearest grid
    point's centre), init and valid time in UTC, value in the message's native unit. Raises ValueError when the
    message is not the requested run, step or member (`check_message`)."""
    values, geometry, meta = decode_message(content)
    check_message(meta, day, cycle, step, member, product)
    sampled = sample_points(values, geometry, sites["lat"].to_numpy(), sites["lon"].to_numpy())
    init = day.tz_localize("UTC") + pd.Timedelta(hours=int(cycle))
    base = dict(init_utc=init, valid_utc=init + pd.Timedelta(hours=step), lead_h=step, var=channel,
                units=meta["units"], member=member, step_range=step_range or meta["stepRange"],
                step_type=meta["stepType"], param_id=int(meta["paramId"]), short_name=meta["shortName"],
                published_utc=published, object_key=key)
    rows = []
    for position, site in enumerate(sites["site"]):
        for sampling in ("bilinear", "nearest"):
            rows.append(dict(base, site=site, value=float(sampled[sampling][position]), sampling=sampling,
                             grid_lat=float(sampled["grid_lat"][position]),
                             grid_lon=float(sampled["grid_lon"][position])))
    return rows


def run_frame(rows: list[dict]) -> pd.DataFrame:
    """Rows of one run as a frame with the `RUN_COLUMNS`, sorted by channel, member, lead, site and sampling."""
    frame = pd.DataFrame(rows, columns=RUN_COLUMNS)
    frame["member"] = frame["member"].astype("Int16")
    frame["lead_h"] = frame["lead_h"].astype("int16")
    return frame.sort_values(["var", "member", "lead_h", "site", "sampling"], na_position="first",
                             ignore_index=True)

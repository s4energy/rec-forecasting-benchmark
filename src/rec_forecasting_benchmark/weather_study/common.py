"""Shared pieces of the weather study: the site list, atomic writes and the per-file provenance sidecar.

A site is one distinct coordinate of the sites table, named like the INCA history files (`<lat>_<lon>`, four
decimals), so every product, reference and score joins on the same key.
"""

import datetime
import hashlib
import pathlib

import numpy as np
import pandas as pd

from rec_forecasting_benchmark.benchmark.run.data_loading import read_sites
from rec_forecasting_benchmark.benchmark.run.provenance_writer import write_sidecar

SIDECAR_SUFFIX = ".provenance.json"
EARTH_RADIUS_KM = 6371.0088

GEOSPHERE_LICENCE = dict(
    licence_id="CC-BY-4.0",
    licence_source=("GeoSphere dataset API documentation, section License: data publicly accessible without "
                    "authentication is licensed under Creative Commons Attribution 4.0 "
                    "(https://dataset.api.hub.geosphere.at/v1/docs)"),
)
ECMWF_LICENCE = dict(
    licence_id="CC-BY-4.0",
    licence_source=("ECMWF open data, released under the Creative Commons CC BY 4.0 licence and the ECMWF Terms of "
                    "Use (https://www.ecmwf.int/en/forecasts/datasets/open-data)"),
    attribution_text=("This service is based on data and products of the European Centre for Medium-Range Weather "
                      "Forecasts (ECMWF). Modified: point values sampled from the open-data GRIB fields (bilinear "
                      "and nearest grid point), otherwise unaltered."),
)
NOAA_LICENCE = dict(
    licence_id="NOAA-NODD-open-data",
    licence_source=("NOAA Open Data Dissemination (NODD): data open to the public without restriction of use "
                    "(https://registry.opendata.aws/noaa-gfs-bdp-pds/, https://registry.opendata.aws/noaa-gefs/)"),
    attribution_text=("Source: NOAA/NCEP {model}, NOAA Open Data Dissemination (AWS). Point values sampled from the "
                      "GRIB fields (bilinear and nearest grid point); NOAA does not endorse this use."),
)


def site_name(lat: float, lon: float) -> str:
    """Site key `<lat>_<lon>` with four decimals."""
    return f"{lat:.4f}_{lon:.4f}"


def sha256_of(path: pathlib.Path) -> str:
    """Hex sha256 of the file's bytes."""
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def load_sites(sites_file: pathlib.Path | None = None) -> pd.DataFrame:
    """One row per distinct coordinate: site, lat, lon, community_ids (sorted, comma separated); reads the sites table
    (`sites.csv` of the data root unless a path is given)"""
    sites = read_sites(sites_file).rename(columns={"latitude": "lat", "longitude": "lon"})
    sites["site"] = [site_name(lat, lon) for lat, lon in zip(sites["lat"], sites["lon"])]
    grouped = sites.groupby("site", sort=True).agg(lat=("lat", "first"), lon=("lon", "first"),
                                                    community_ids=("community_id",
                                                                   lambda ids: ",".join(map(str, sorted(ids)))))
    return grouped.reset_index()


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km between coordinates in decimal degrees (scalars or arrays)."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def write_parquet_atomically(frame: pd.DataFrame, target: pathlib.Path) -> None:
    """Writes `frame` as zstd parquet to a temporary sibling file and renames it onto `target`."""
    target = pathlib.Path(target)
    temporary = target.with_name(target.name + ".tmp")
    frame.to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(target)


def sidecar_path(target: pathlib.Path) -> pathlib.Path:
    """Path of the `<file>.provenance.json` sidecar of `target`."""
    target = pathlib.Path(target)
    return target.with_name(target.name + SIDECAR_SUFFIX)


def write_file_sidecar(target: pathlib.Path, *, licence: dict, attribution_text: str, source: dict,
                       sites_file: pathlib.Path, **fields) -> dict:
    """Sidecar of one data file: source, licence id + attribution, retrieval time, code state, sha256 of the file"""
    target = pathlib.Path(target)
    return write_sidecar(sidecar_path(target), device=None, model_class=None, seed=None,
                         file=target.name, file_sha256=sha256_of(target), source=source,
                         licence_id=licence["licence_id"], licence_source=licence["licence_source"],
                         attribution_text=attribution_text,
                         retrieved_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                         sites_file=str(sites_file), sites_sha256=sha256_of(sites_file), **fields)


def has_valid_sidecar(target: pathlib.Path) -> bool:
    """A file counts as done only with its sidecar (an interrupted job leaves neither or the file alone)"""
    target = pathlib.Path(target)
    return target.exists() and sidecar_path(target).exists()

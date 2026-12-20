"""Derives the site tables the weather and community-table entry points read from the sites table.

    PYTHONPATH=src python src/scripts/weather/build_weather_sites.py --data_root data

Run it from the repository root before the weather entry points: they read its tables from
`data/weather_downloads/` by default.

Writes `weather_sites.csv` (site, lat, lon: one row per distinct coordinate, `site` is `<lat>,<lon>` with four
decimals), `community_sites.csv` (community_id, community_code, site, lat, lon) and `community_code_map.csv`
(community_id, community_code, lat, lon). The internal `community_id` is the 1-based row position in `sites.csv`.
"""

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from rec_forecasting_benchmark.benchmark.run import data_loading


def main(argv=None) -> int:
    """Writes the three site tables from the sites table of the data root."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_root", default=None, help="data root of docs/data_schema.md")
    parser.add_argument("--output_dir", default=None,
                        help="directory of weather_sites.csv, community_sites.csv and community_code_map.csv "
                             "(default <data_root>/weather_downloads, or data/weather_downloads without --data_root"
                             "; the weather entry points read them there)")
    arguments = parser.parse_args(argv)
    if arguments.data_root:
        data_loading.set_data_root(arguments.data_root)
    arguments.output_dir = arguments.output_dir or str(
        pathlib.Path(arguments.data_root or "data") / "weather_downloads")
    sites = data_loading.read_sites().rename(columns={"latitude": "lat", "longitude": "lon"})
    sites["site"] = [f"{lat:.4f},{lon:.4f}" for lat, lon in zip(sites["lat"], sites["lon"])]
    out_dir = pathlib.Path(arguments.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sites.drop_duplicates("site")[["site", "lat", "lon"]].to_csv(out_dir / "weather_sites.csv", index=False)
    sites[["community_id", "community_code", "site", "lat", "lon"]].to_csv(out_dir / "community_sites.csv", index=False)
    sites[["community_id", "community_code", "lat", "lon"]].to_csv(out_dir / "community_code_map.csv", index=False)
    print(f"{len(sites)} communities, {sites['site'].nunique()} distinct coordinates in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

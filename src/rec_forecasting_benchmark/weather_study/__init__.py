"""Weather study: download of the open NWP products at the sites, their comparison against the INCA analysis
(`forecast_weather_choice`), and the TAWES station series behind the check of the INCA radiation convention
(`tawes`, `references`).

Every data file has a `<file>.provenance.json` sidecar with licence id and attribution text. Coordinates come only
from the sites table (`sites.csv`).
"""

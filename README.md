# EV Charging Stations Analysis

An exploratory analysis of public EV charging station data in India, with a focus on **Andhra Pradesh, Karnataka, Kerala, Tamil Nadu, and Telangana**. The project compares official counts published by the Press Information Bureau (PIB) with station records from Open Charge Map (OCM) and OpenStreetMap (OSM).

[Open the live dashboard](https://ev-charging-stations-analysis.onrender.com)

## What this project does

- Collects and cleans OCM and OSM station records.
- Compares crowd-sourced station coverage with PIB state totals.
- Combines nearby OCM and OSM records for a complementary view of mapped locations.
- Explores missing connector attributes and documents imputation and outlier review.
- Serves interactive maps and charts through a Dash application.

The sources have different collection methods, update schedules, and definitions. Comparisons are descriptive; a match or coverage percentage should not be read as a definitive census of operating chargers.

## Project layout

| Path | Contents |
| --- | --- |
| `app.py` | Dash dashboard and its in-memory SQLite query layer |
| `Notebooks/` | Source collection, cleaning, comparison, and boundary notebooks |
| `data/raw/` | Source snapshots and original PIB PDFs |
| `data/intermediate/` | Reproducible intermediate tables used between notebook stages |
| `data/clean/` | Dashboard-ready tables, cleaning log, and state boundaries |
| `data/data_dict/` | Data dictionaries for selected outputs |

## Data collection and the manual download step

The PIB notebook searches the official advance-search page and collects relevant release links. The link discovery is automated; downloading and extracting the report PDFs is a **manual handoff** because the releases can serve PDFs or pages whose layout is not reliably exposed as an HTML table. Open the useful PIB links printed by the notebook, download the report files, and place them in `data/raw/PIB/` using the names referenced in `Notebooks/official_releases_scraping.ipynb`. The notebook then reads the saved PDF locally and extracts the state table. Keep the source URL and retrieval date with any replacement or newer report.

The OCM extraction notebook expects the upstream JSON export under `data/raw/ocm-export/data/IN/`. That source folder is not included in this checkout; the derived OCM CSV snapshots needed by the downstream cleaning notebooks are included under `data/raw/`. The OSM notebook queries Overpass directly; its service availability and results can vary over time.

## Storage choices

The committed tabular snapshots are small, so CSV is retained for easy inspection and compatibility with pandas and the dashboard. GeoJSON is kept for the map boundary. The dashboard builds typed tables in an in-memory SQLite database at startup for filtering; it does not need a separate database file. Keeping CSV and GeoJSON avoids maintaining duplicate copies in Parquet or SQLite without a meaningful storage benefit for this project.

## Run locally

Use Python 3.10 or newer. From the project root, install the dashboard dependencies and start the app:

```bash
pip install -r requirements.txt
python app.py
```

For notebook work, install the additional analysis dependencies as well:

```bash
pip install -r requirements-notebooks.txt
```

Open each notebook with its saved folder as the working directory so its relative data paths resolve. Start with source collection where needed, then run the relevant cleaning notebooks, `Notebooks/ocm_osm_combined.ipynb`, and finally the dashboard. The PIB and OCM source download steps described above require the listed source files to be present.

## Data and attribution

- PIB: Government of India Press Information Bureau releases (source PDFs are retained in `data/raw/PIB/`).
- OCM: Open Charge Map export snapshots.
- OSM: OpenStreetMap and the Overpass API.
- State boundaries: GeoJSON boundary source cleaned for the dashboard.

Respect the source terms and attribution requirements when reusing the data.

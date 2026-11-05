import os
from pathlib import Path
import json
import re
import sqlite3
from threading import RLock

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio
from plotly.colors import sample_colorscale
import dash_bootstrap_components as dbc
from dash import ALL, MATCH, Dash, Input, Output, State, ctx, dcc, html, no_update
from dash import dash_table
from dash.exceptions import PreventUpdate

PROJECT = {
    "title": "How complete is crowd-sourced EV charger data?",
    "subtitle": "How much of India’s public charging network appears in OCM and OSM, and which states are missing?",
    "region": "Southern India sample · five states",
    "last_updated": "October 2026",
}

BASE_DIR = Path(__file__).resolve().parent
DATA_CLEAN = BASE_DIR / "data" / "clean"
DATA_RAW = BASE_DIR / "data" / "raw"
DATA_INTERMEDIATE = BASE_DIR / "data" / "intermediate"
FILES = {
    "official": DATA_CLEAN / "pib_official_clean_2026-10-24.csv",
    "ocm": DATA_CLEAN / "ocm_export_stations_clean_2026-10-23.csv",
    "osm": DATA_CLEAN / "osm_clean_2026-10-23.csv",
    "combined": DATA_CLEAN / "osm_ocm_cleaned_2026-10-23.csv",
    "ocm_raw": DATA_RAW / "ocm_export_stations_raw_2026-10-20.csv",
    "osm_raw": DATA_RAW / "osm_stations_raw_2026-10-20.csv",
    "cleaning_log": DATA_CLEAN / "cleaning_log.csv",
    "geo": DATA_CLEAN / "india_states_dashboard.geojson",
    "ocm_total": DATA_CLEAN / "ocm_export_total_cleaned_2026-10-27.csv",
    "ocm_connections_raw": DATA_INTERMEDIATE / "ocm_export_total_intermid_2026-10-23.csv",
}

official = pd.read_csv(FILES["official"])
ocm = pd.read_csv(FILES["ocm"])
osm = pd.read_csv(FILES["osm"])
combined = pd.read_csv(FILES["combined"])
ocm_raw = pd.read_csv(FILES["ocm_raw"], low_memory=False)
osm_raw = pd.read_csv(FILES["osm_raw"], encoding="utf-8-sig", low_memory=False)
cleaning_log = pd.read_csv(FILES["cleaning_log"]).copy()
cleaning_log = cleaning_log.loc[~((cleaning_log["cleaning_step"].astype(str).str.contains("Impossible Quantity", case=False)) & (pd.to_numeric(cleaning_log["rows_affected"], errors="coerce") == 1465))].copy()
ocm_total = pd.read_csv(FILES["ocm_total"], low_memory=False)
ocm_connections_raw = pd.read_csv(FILES["ocm_connections_raw"], low_memory=False)
with FILES["geo"].open(encoding="utf-8") as fh:
    geojson = json.load(fh)


def state_key(value):
    return re.sub(r"\s+", " ", str(value).strip()).casefold()

OFFICIAL_STATE = {state_key(s): str(s).strip() for s in official["state"].dropna()}

def canonical_state(values):
    labels = values.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
    return labels.str.casefold().map(OFFICIAL_STATE).fillna(labels)


SOUTHERN_STATES = {
    "Andhra Pradesh",
    "Karnataka",
    "Kerala",
    "Tamil Nadu",
    "Telangana",
}
SOUTHERN_STATE_KEYS = {state_key(state) for state in SOUTHERN_STATES}

official_national = official.copy()

for frame_name in ("official", "ocm", "osm", "combined"):
    frame = globals()[frame_name]
    globals()[frame_name] = frame.loc[frame["state"].isin(SOUTHERN_STATES)].copy()

ocm_total["state"] = canonical_state(ocm_total["state"])
ocm_total = ocm_total.loc[ocm_total["state"].isin(SOUTHERN_STATES)].copy()
ocm_connections_raw = ocm_connections_raw.loc[ocm_connections_raw["state"].isin(SOUTHERN_STATES)].copy()

southern_ocm_state_names = {
    "andhra pradesh", "karnataka", "karnatak", "ka", "bangalore urban",
    "kerala", "keraka", "keral", "lerala", "tamil nadu", "tamilnadu",
    "tamil nasdu", "chennai", "villupuram", "telangana",
}
raw_ocm_state_column = "AddressInfo_StateOrProvince"
if raw_ocm_state_column in ocm_raw.columns:
    raw_ocm_state_keys = ocm_raw[raw_ocm_state_column].map(state_key)
    ocm_raw = ocm_raw.loc[raw_ocm_state_keys.isin(southern_ocm_state_names)].copy()

osm_raw_id = "osm_id" if "osm_id" in osm_raw.columns else "uid"
def station_key(values):
    values = values.astype("string")
    return values.str.extract(r"(\d+)$", expand=False).fillna(values.str.strip())

southern_osm_ids = set(station_key(osm["uid"]).dropna())
osm_raw_keys = station_key(osm_raw[osm_raw_id])
osm_raw = osm_raw.loc[osm_raw_keys.isin(southern_osm_ids)].copy()

geojson["features"] = [
    feature for feature in geojson["features"]
    if state_key(feature["properties"].get("state", "")) in SOUTHERN_STATE_KEYS
]

# The cleaned CSV exports remain the auditable project files; SQLite is the
# dashboard's typed runtime store for filtering and parameterized queries.
STATE_DB = sqlite3.connect(":memory:", check_same_thread=False)
STATE_DB_LOCK = RLock()
CLEANED_SELECT_SQL = {
    "official": "SELECT * FROM official WHERE 1 = ?",
    "ocm": "SELECT * FROM ocm WHERE 1 = ?",
    "osm": "SELECT * FROM osm WHERE 1 = ?",
    "combined": "SELECT * FROM combined WHERE 1 = ?",
}

def store_and_check_cleaned(table_name, frame):
    with STATE_DB_LOCK:
        frame.to_sql(table_name, STATE_DB, if_exists="replace", index=False)
        restored = pd.read_sql_query(CLEANED_SELECT_SQL[table_name], STATE_DB, params=(1,))
    for column, dtype in frame.dtypes.items():
        restored[column] = restored[column].astype(dtype)
    if not restored.dtypes.equals(frame.dtypes):
        raise TypeError(f"SQLite dtype round-trip failed for {table_name}")
    return restored

official = store_and_check_cleaned("official", official)
ocm = store_and_check_cleaned("ocm", ocm)
osm = store_and_check_cleaned("osm", osm)
combined = store_and_check_cleaned("combined", combined)

cleaning_log = cleaning_log.loc[:, [c for c in cleaning_log.columns
                                    if c != "" and not str(c).startswith("Unnamed:")]]

for frame in (official, ocm, osm, combined):
    if "state" in frame.columns:
        frame["state"] = canonical_state(frame["state"])

state_counts = official[["state", "total"]].copy()
state_counts["Official"] = pd.to_numeric(state_counts.pop("total"), errors="coerce").fillna(0)
state_counts = state_counts.set_index("state")
for label, frame in [("OCM", ocm), ("OSM", osm), ("Combined", combined)]:
    state_counts[label] = frame["state"].value_counts().reindex(state_counts.index).fillna(0).astype(int)
state_counts["Coverage_pct"] = np.where(
    state_counts["Official"] > 0, state_counts["Combined"] / state_counts["Official"] * 100, 0
)
state_counts = state_counts.reset_index()
STATE_OPTIONS = ["All southern states"] + state_counts["state"].tolist()

# Keep the dashboard's cleaned state summary in a typed SQLite table. SQLite is
# used here because the state selector can filter with bound parameters, and a
# round-trip check catches accidental dtype changes before figures are built.
state_counts.to_sql("state_counts", STATE_DB, if_exists="replace", index=False)
with STATE_DB_LOCK:
    state_counts = pd.read_sql_query(
        "SELECT * FROM state_counts WHERE 1 = ?", STATE_DB, params=(1,)
    )
    state_counts["state"] = state_counts["state"].astype("string")
    for column in ["Official", "OCM", "OSM", "Combined", "Coverage_pct"]:
        state_counts[column] = pd.to_numeric(state_counts[column], errors="raise")
if not state_counts["state"].notna().all() or state_counts[["Official", "OCM", "OSM", "Combined"]].isna().any().any():
    raise TypeError("SQLite round-trip changed required state-count values or types")

def query_state_counts(state=None):
    """Fetch state totals with bound SQL parameters; never interpolate form data."""
    with STATE_DB_LOCK:
        if state and state != "All southern states":
            return pd.read_sql_query(
                "SELECT * FROM state_counts WHERE state = ?", STATE_DB, params=(state,)
            )
        return pd.read_sql_query(
            "SELECT * FROM state_counts WHERE 1 = ?", STATE_DB, params=(1,)
        )

INDIA_BOX = {"lat": (6, 38), "lon": (68, 98)}
def valid_coords(frame):
    out = frame.copy()
    out["lat"] = pd.to_numeric(out["lat"], errors="coerce")
    lon_col = "long" if "long" in out.columns else "lon"
    out["long"] = pd.to_numeric(out[lon_col], errors="coerce")
    mask = out["lat"].between(*INDIA_BOX["lat"]) & out["long"].between(*INDIA_BOX["lon"])
    return out.loc[mask].copy()

ocm_points, osm_points, combined_points = map(valid_coords, (ocm, osm, combined))

def ring_area(ring):
    return sum(ring[i][0] * ring[i + 1][1] - ring[i + 1][0] * ring[i][1]
               for i in range(len(ring) - 1)) / 2

def thin_ring(ring, max_points=220):
    ring = list(ring)
    step = max(1, int(np.ceil((len(ring) - 1) / max_points)))
    points = [[round(x, 4), round(y, 4)] for x, y in ring[::step]]
    if points[-1] != [round(ring[-1][0], 4), round(ring[-1][1], 4)]:
        points.append([round(ring[-1][0], 4), round(ring[-1][1], 4)])
    if points[0] != points[-1]:
        points.append(points[0])
    if len(points) < 4 or abs(ring_area(points)) < 1e-8:
        return None
    return points

def thin_polygon(polygon):
    outer = thin_ring(polygon[0])
    if outer is None:
        return None
    holes = [r for r in (thin_ring(h) for h in polygon[1:]) if r is not None]
    return [outer] + holes

for feature in geojson["features"]:
    geometry = feature["geometry"]
    polygons = [geometry["coordinates"]] if geometry["type"] == "Polygon" else geometry["coordinates"]
    polygons = [p for p in (thin_polygon(poly) for poly in polygons) if p is not None]
    feature["geometry"] = {"type": "MultiPolygon", "coordinates": polygons}

print("Rows — OCM:", len(ocm), "OSM:", len(osm), "combined:", len(combined))

# Colour language (used consistently on every chart):
#   cyan = OCM · neon green = OSM · violet = combined · gold = official/PIB
#   red = missing / zero / problem · hot pink = "look here" highlight
#   grey-blue = "before", bright = "after" · sequential data uses one neon heat scale
COLORS = {
    "background": "#050811", "surface": "#0F1218", "plot": "#0B0E13",
    "ink": "#F2F7FF", "muted": "#A9B8D0", "line": "#27314A",
    "grid": "rgba(169,184,208,0.13)",
    "ocm": "#00E5FF", "osm": "#39FF88", "combined": "#B26BFF",
    "official": "#FFC400", "accent": "#00D4FF", "warning": "#FF9100",
    "bad": "#FF3D3D", "highlight": "#FF2E93", "gold": "#FFE600",
    "before": "#5B6B8C",
}
NEON_COLORS = ["#1A2C66", "#1F4FD6", "#00B4FF", "#00F0D0", "#7CFF4F", "#FFE600"]
NEON_SCALE = [[i / (len(NEON_COLORS) - 1), c] for i, c in enumerate(NEON_COLORS)]

def hex_rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"

SOURCE_COLORS = {"OCM": COLORS["ocm"], "OSM": COLORS["osm"],
                 "Combined": COLORS["combined"], "Official": COLORS["official"]}

plot_template = pio.templates["plotly_dark"]
plot_template.layout.update(
    font=dict(family="Arial, sans-serif", color=COLORS["ink"], size=12),
    title=dict(font=dict(color=COLORS["ink"], size=18)),
    paper_bgcolor=COLORS["surface"], plot_bgcolor=COLORS["plot"],
    colorway=[COLORS["ocm"], COLORS["osm"], COLORS["combined"], COLORS["accent"], COLORS["warning"]],
    margin=dict(l=45, r=24, t=64, b=48),
    legend=dict(orientation="h", y=-0.18, x=0, bgcolor="rgba(0,0,0,0)", font=dict(color=COLORS["ink"])),
    xaxis=dict(color=COLORS["muted"], gridcolor=COLORS["line"], zerolinecolor=COLORS["line"], showline=False),
    yaxis=dict(color=COLORS["muted"], gridcolor=COLORS["line"], zerolinecolor=COLORS["line"], showline=False),
)
pio.templates["ev_atlas"] = plot_template

MAP_NEW = hasattr(go, "Scattermap")
ScatterMap = go.Scattermap if MAP_NEW else go.Scattermapbox
DensityMap = go.Densitymap if MAP_NEW else go.Densitymapbox
MAP_LAYOUT_KEY = "map" if MAP_NEW else "mapbox"

MATCH_M = 100

def haversine_km(lat1, lon1, lat2, lon2):
    radians = np.pi / 180
    a = (np.sin((lat2 - lat1) * radians / 2) ** 2
         + np.cos(lat1 * radians) * np.cos(lat2 * radians)
         * np.sin((lon2 - lon1) * radians / 2) ** 2)
    return 12742 * np.arcsin(np.sqrt(a))

distance_matrix = haversine_km(
    osm_points["lat"].to_numpy()[:, None], osm_points["long"].to_numpy()[:, None],
    ocm_points["lat"].to_numpy()[None, :], ocm_points["long"].to_numpy()[None, :],
)
osm_points["nearest_ocm_m"] = distance_matrix.min(axis=1) * 1000
osm_points["nearest_ocm_idx"] = distance_matrix.argmin(axis=1)
osm_points["matched"] = osm_points["nearest_ocm_m"] <= MATCH_M

def to_kw(value):
    if pd.isna(value):
        return np.nan
    match = re.search(r"\d+(?:\.\d+)?", str(value))
    return float(match.group()) if match else np.nan

ocm_total["station_id"] = pd.to_numeric(ocm_total["id"], errors="coerce")
ocm_total["power_kw"] = pd.to_numeric(ocm_total["power_kw"], errors="coerce")
ocm_total.loc[(ocm_total["power_kw"] <= 0) | (ocm_total["power_kw"] > 450), "power_kw"] = np.nan
ocm_power = ocm_total.groupby("station_id")["power_kw"].max()
ocm["power_kw"] = pd.to_numeric(ocm["id"], errors="coerce").map(ocm_power)

osm_raw_id = "osm_id" if "osm_id" in osm_raw.columns else "uid"
osm_raw["_station_key"] = osm_raw[osm_raw_id].astype("string").str.extract(r"(\d+)$", expand=False).fillna(osm_raw[osm_raw_id].astype("string").str.strip())
osm["_station_key"] = osm["uid"].astype("string").str.extract(r"(\d+)$", expand=False).fillna(osm["uid"].astype("string").str.strip())

if "capacity" in osm_raw.columns:
    capacity_numeric = pd.to_numeric(osm_raw["capacity"], errors="coerce")
    capacity_lookup = pd.DataFrame({
        "station_key": osm_raw["_station_key"],
        "capacity_numeric": capacity_numeric,
    }).drop_duplicates("station_key").set_index("station_key")["capacity_numeric"]
    osm["points"] = osm["_station_key"].map(capacity_lookup)
else:
    osm["points"] = np.nan

# OSM's `capacity` is a count of vehicles/positions, not a power rating.
# Rated power is only derived from explicit output tags, never from capacity.
power_columns = [c for c in osm_raw.columns
                 if c == "power" or c.endswith(":output") or c == "charging_station:output"]
if power_columns:
    raw_power = osm_raw[power_columns].apply(lambda col: col.map(to_kw)).max(axis=1)
    raw_power = raw_power.where(raw_power.gt(0) & raw_power.le(450))
    power_lookup = pd.DataFrame({
        "station_key": osm_raw["_station_key"],
        "power_kw": raw_power,
    }).drop_duplicates("station_key").set_index("station_key")["power_kw"]
    osm["power_kw"] = osm["_station_key"].map(power_lookup)
else:
    osm["power_kw"] = np.nan

osm_raw.drop(columns="_station_key", inplace=True)
osm.drop(columns="_station_key", inplace=True)
def charger_level(power):
    if pd.isna(power):
        return "Not recorded"
    if power <= 3.7:
        return "Level 1 (≤3.7 kW)"
    if power <= 22:
        return "Level 2 AC (3.7–22 kW)"
    return "DC fast (>22 kW)"

ocm["charger_level"] = ocm["power_kw"].map(charger_level)
osm["charger_level"] = osm["power_kw"].map(charger_level)
LEVELS = ["Level 1 (≤3.7 kW)", "Level 2 AC (3.7–22 kW)", "DC fast (>22 kW)", "Not recorded"]
LEVEL_COLORS = ["#4C7DFF", COLORS["ocm"], COLORS["gold"], COLORS["bad"]]

ocm_state_map = ocm.drop_duplicates("id").set_index("id")["state"]
raw_ocm_state = pd.to_numeric(ocm_raw["ID"], errors="coerce").map(ocm_state_map)
raw_ocm_state = raw_ocm_state.fillna(ocm_raw["AddressInfo_StateOrProvince"])
osm_state_map = osm.drop_duplicates("uid").set_index("uid")["state"]
osm_raw_id = "osm_id" if "osm_id" in osm_raw.columns else "uid"
osm_state_lookup = osm_state_map.copy()
state_lookup_keys = pd.Series(osm_state_lookup.index.astype("string"), dtype="string")
osm_state_lookup.index = state_lookup_keys.str.extract(r"(\d+)$", expand=False).fillna(state_lookup_keys.str.strip()).to_numpy()
raw_state_keys = osm_raw[osm_raw_id].astype("string").str.extract(r"(\d+)$", expand=False).fillna(osm_raw[osm_raw_id].astype("string").str.strip())
raw_osm_state = raw_state_keys.map(osm_state_lookup)
raw_state_column = "state" if "state" in osm_raw.columns else "addr:state"
if raw_state_column in osm_raw.columns:
    raw_osm_state = raw_osm_state.fillna(osm_raw[raw_state_column])

def normalized_counts(values):
    labels = canonical_state(values).fillna("Unmapped state")
    return labels.value_counts(dropna=False)

state_before = normalized_counts(raw_ocm_state).add(normalized_counts(raw_osm_state), fill_value=0)
state_after = normalized_counts(ocm["state"]).add(normalized_counts(osm["state"]), fill_value=0)

print("Stations within 100 m:", int(osm_points["matched"].sum()))
print("Power data — OCM stations:", int(ocm["power_kw"].notna().sum()),
      "OSM stations:", int(osm["power_kw"].notna().sum()))

def finish_figure(fig, title, height=400):
    fig.update_layout(
        template="ev_atlas", title=dict(text="", x=0.02, xanchor="left", pad=dict(t=0, b=0)),
        height=height, autosize=True, hoverlabel=dict(bgcolor="#151A22", bordercolor=COLORS["line"], font_color=COLORS["ink"]),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.018)",
        transition=dict(duration=500, easing="cubic-in-out"),
        margin=dict(l=52, r=24, t=58, b=54),
    )
    fig.update_xaxes(gridcolor=COLORS["grid"], zerolinecolor=COLORS["line"], title_font_color=COLORS["muted"], title_font=dict(size=12), showline=False, mirror=False, ticks="outside", tickcolor=COLORS["line"], automargin=True)
    fig.update_yaxes(gridcolor=COLORS["grid"], zerolinecolor=COLORS["line"], title_font_color=COLORS["muted"], title_font=dict(size=12), showline=False, mirror=False, ticks="outside", tickcolor=COLORS["line"], automargin=True)
    return fig


def add_map_layout(fig, zoom=5.0, center=(13.3, 78.5)):
    fig.update_layout(**{MAP_LAYOUT_KEY: dict(style="carto-darkmatter", zoom=zoom,
                                              center=dict(lat=center[0], lon=center[1]))})
    return fig


def add_plot_buttons(fig, buttons, y=1.18):
    meta = dict(fig.layout.meta) if isinstance(fig.layout.meta, dict) else {}
    meta["chart_buttons"] = buttons
    fig.update_layout(meta=meta, margin=dict(l=45, r=24, t=100, b=48))
    return fig

def visibility_button(label, visibility):
    return dict(label=label, method="update", args=[{"visible": visibility}])

def selected_rows(frame, state):
    if state and state != "All southern states":
        return frame.loc[frame["state"] == state]
    return frame

# Dash page components use inline style dictionaries; no CSS file or injected CSS is used.
CARD_STYLE = {
    "background": "linear-gradient(150deg, rgba(24,28,36,0.94) 0%, rgba(13,15,20,0.96) 100%)",
    "border": "1px solid rgba(255,255,255,0.07)",
    "borderRadius": "18px", "padding": "16px", "minWidth": 0, "flex": "1 1 420px",
    "boxShadow": "0 1px 0 rgba(255,255,255,0.04) inset, 0 18px 44px rgba(0, 0, 0, 0.45)",
}
WIDE_CARD_STYLE = {**CARD_STYLE, "flex": "1 1 100%"}
GRID_STYLE = {"display": "flex", "flexWrap": "wrap", "gap": "18px", "alignItems": "stretch"}

def chart_button_style(selected=False):
    return {
        "background": f"linear-gradient(135deg, {COLORS['accent']}, {COLORS['osm']})" if selected
                      else "rgba(255,255,255,0.04)",
        "color": "#04101A" if selected else COLORS["muted"],
        "border": "1px solid transparent" if selected else "1px solid rgba(255,255,255,0.09)",
        "borderRadius": "999px", "padding": "7px 16px", "fontSize": "12.5px",
        "fontWeight": 700 if selected else 500, "cursor": "pointer",
        "boxShadow": "0 6px 18px rgba(0,229,255,0.30)" if selected else "none",
    }


CHART_FINDINGS = {
    "overview-source-counts": "Compare the source bars with the official total: shorter OCM/OSM bars indicate fewer crowd-sourced records captured for that state. This view ranks record volume, not completeness by itself, and is limited to the five selected southern states.",
    "overview-station-map": "Points cluster around the main urban corridors in the five-state view, showing where mapped records are concentrated. Sparse areas may mean fewer chargers or less mapping; this is a map of recorded locations, not a verified inventory.",
    "overview-treemap": "Tile area shows combined OCM + OSM record volume by state, while color compares that volume with the official count. A large tile can still have low relative coverage; the view is limited to the five southern states.",
    "geo-state-map": "The state map contrasts absolute station counts across sources. A state can have many mapped chargers yet still have weak coverage if its official network is much larger; use the coverage chart for that relative comparison.",
    "geo-state-geography": "Centroid bubbles make regional imbalance visible: large bubbles show where mapped records concentrate, while color compares them with official totals. Centroids summarize whole states and do not show station locations.",
    "geo-coverage": "This is the clearest relative-completeness view: each bar is OCM, OSM, or combined records as a share of the official state total. Higher percentages mean closer count-level coverage; zero markers identify states with no records in that source. It covers the five southern states.",
    "geo-density": "Hotspots show where mapped points are geographically clustered, usually around dense urban areas. They reveal spatial concentration within states, but cannot establish that low-density regions have no chargers.",
    "compare-overlap": "Nearby OCM and OSM points suggest the sources often describe the same places, while unmatched counts indicate records unique to one map or locations needing review. The 100 m rule is a proximity proxy, not proof of duplicate identity.",
    "compare-distance": "A concentration below 100 m supports substantial spatial agreement between the maps; a long tail beyond the threshold points to unmatched records, coordinate differences, or distinct stations.",
    "compare-ecdf": "The curve shows how quickly OSM records find an OCM point as the allowed distance grows. A steep early rise means close agreement; a slower rise means more records are far apart or have no nearby counterpart.",
    "compare-state-gap": "Positive gaps mean OCM has more records in that state; negative gaps mean OSM has more. Large gaps highlight uneven source participation, while a small gap does not guarantee the shared records are complete or identical.",
    "compare-south": "The paired OCM and OSM bars compare record volumes across states/UTs. The underlying cleaned tables cover five southern states, not all of India. Similar bars also do not prove completeness; compare with official totals.",
    "quality-missing": "Missing metadata limits how useful a mapped record is even when its location is present. Fields with the most missing values are the best targets for better community contribution and validation.",
    "quality-heatmap": "Red cells show that missingness is concentrated in particular records or fields rather than being uniform. Treat comparisons cautiously when one source lacks key details more often.",
    "quality-cleaning-log": "The largest cleaning actions show which raw-data issues most changed the analysis. They explain why cleaned totals can differ from downloaded record counts.",
    "quality-state-counts": "This compares raw and cleaned record counts by state; the raw series combines OCM and OSM. Drops reflect filtering and cleaning, while unresolved state names may appear as Unmapped. The display is limited to the selected southern-state data.",
    "quality-record-totals": "Raw-to-cleaned reductions quantify how much filtering changed each dataset. The cleaned counts are the basis for comparisons, but cleaning can remove noisy records as well as genuine stations.",
    "infra-power-levels": "The category mix describes the kinds of chargers each source records, and the ‘not recorded’ share shows where power metadata is absent. Differences may reflect reporting completeness as well as actual infrastructure mix.",
    "infra-power-ratings": "Power ratings reveal the range of recorded charger capacity, but extreme values and missing data can skew source comparisons. Interpret the distribution alongside the completeness chart.",
    "infra-power-completeness": "This compares how often each source provides a usable power value. Lower completeness means charger-speed analysis is less representative for that source, even when station locations are mapped.",
}

def card(title, description, graph_id, figure, height=420, wide=False):
    style = dict(WIDE_CARD_STYLE if wide else CARD_STYLE)
    meta = figure.layout.meta if isinstance(figure.layout.meta, dict) else {}
    options = meta.get("chart_buttons", [])
    caption = STORIES.get(graph_id) or CHART_FINDINGS.get(graph_id)
    controls = html.Div([
        html.Button(
            option.get("label", f"Option {index + 1}"),
            className="neon-button",
            id={"type": "chart-button", "graph": graph_id, "index": index},
            n_clicks=0,
            style=chart_button_style(selected=(index == 0)),
        )
        for index, option in enumerate(options)
    ], style={"display": "flex", "flexWrap": "wrap", "gap": "8px", "margin": "2px 0 12px"})
    body = html.Div([
        html.Div([
            html.H3(title, style={"fontSize": "17px", "fontWeight": 600, "margin": "0", "color": COLORS["ink"]}),
            html.P(description, style={"fontSize": "12px", "margin": "6px 0 0", "color": COLORS["muted"]})
                if description else None,
        ], style={"padding": "2px 2px 6px"}),
        controls if options else None,
        dcc.Graph(id={"type": "chart-graph", "graph": graph_id}, figure=figure, responsive=True,
                  config={"displaylogo": False, "scrollZoom": False},
                  style={"height": f"{height}px", "width": "100%", "minWidth": 0, "maxWidth": "100%"}),
        (html.P([html.Strong("What this shows: ", style={"color": COLORS["accent"]}), caption],
                style={"fontSize": "12px", "lineHeight": "1.5", "margin": "8px 2px 0", "color": COLORS["muted"]})
         if caption else None),
    ], className="glass-card", style={**style, "width": "100%", "height": "100%"})
    return dbc.Col(body, xs=12, md=12 if wide else 6, className="dashboard-grid-col")

def section_title(title, note=None):
    return html.Div([
        html.H2(title, style={"fontSize": "21px", "margin": "24px 0 0", "color": COLORS["ink"]}),
        html.P(note, style={"fontSize": "13px", "margin": "4px 0 0", "color": COLORS["muted"]}) if note else None,
    ], style={"width": "100%", "borderBottom": f"1px solid {COLORS['line']}", "paddingBottom": "10px"})

def page_heading(title, subtitle):
    return html.Div([
        html.Div([
            html.H1(title, className="page-title", style={"fontSize": "30px", "lineHeight": 1.15, "margin": 0, "color": COLORS["ink"]}),
            html.P(subtitle, style={"fontSize": "14px", "margin": "8px 0 0", "maxWidth": "70ch", "color": COLORS["muted"]}),
        ]),
    ], style={"display": "flex", "flexWrap": "wrap", "justifyContent": "space-between",
              "alignItems": "end", "gap": "18px", "marginBottom": "22px"})

def kpi(label, value, note, accent):
    body = html.Div([
        html.P(label, style={"fontSize": "12px", "margin": 0, "color": COLORS["muted"]}),
        html.Div(value, className="kpi-value", style={"fontSize": "30px", "fontWeight": 750, "marginTop": "8px", "color": accent}),
        html.P(note, style={"fontSize": "11px", "margin": "4px 0 0", "color": COLORS["muted"]}),
    ], className="kpi-card glass-card", style={**CARD_STYLE, "height": "100%", "padding": "17px 18px",
              "--kpi-accent": accent,
              "border": f"1px solid {accent}",
              "boxShadow": f"0 0 20px {accent}20, 0 12px 28px rgba(0,0,0,0.30)"})
    return dbc.Col(body, xs=12, sm=6, md=4, lg=2, className="dashboard-grid-col")

def page_wrap(title, subtitle, children):
    grid_children = [item if isinstance(item, dbc.Col) else dbc.Col(item, xs=12, className="dashboard-grid-col")
                     for item in children]
    return html.Div([page_heading(title, subtitle), dbc.Row(grid_children, className="dashboard-grid-row")],
                    className="page-enter")

def make_source_counts(state="All southern states"):
    available = query_state_counts()
    d = available.nlargest(12, "Combined").sort_values("Combined")
    if state and state != "All southern states":
        d = query_state_counts(state)
    fig = go.Figure()
    for label in ["Official", "OCM", "OSM", "Combined"]:
        fig.add_bar(x=d["state"], y=d[label], name=label, marker_color=SOURCE_COLORS[label],
                    hovertemplate="<b>%{x}</b><br>" + label + ": %{y:,}<extra></extra>")
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.12, x=0), xaxis_tickangle=-35)
    fig.update_xaxes(title="State / UT")
    fig.update_yaxes(title="Station count (stations)")
    add_plot_buttons(fig, [
        visibility_button("All", [True, True, True, True]),
        visibility_button("OCM + OSM", [False, True, True, False]),
        visibility_button("OCM", [False, True, False, False]),
        visibility_button("OSM", [False, False, True, False]),
        visibility_button("Official", [True, False, False, False]),
    ])
    return finish_figure(fig, "Stations by state: official, OCM, OSM, and combined", 430)


def make_station_map(source="both", state="All southern states"):
    frames = [
        ("OCM", ocm_points, COLORS["ocm"], "title"),
        ("OSM", osm_points, COLORS["osm"], "uid"),
    ]
    fig = go.Figure()
    for label, frame, color, name_col in frames:
        hover = (frame[name_col].fillna("").astype(str) + " · " + frame["state"].astype(str)
                 + " · " + frame["lat"].map(lambda value: f"{value:.3f}°N")
                 + ", " + frame["long"].map(lambda value: f"{value:.3f}°E"))
        fig.add_trace(ScatterMap(lat=frame["lat"], lon=frame["long"], mode="markers", showlegend=False,
                                 visible=True, marker=dict(size=17, color=color, opacity=0.18), hoverinfo="skip"))
        fig.add_trace(ScatterMap(lat=frame["lat"], lon=frame["long"], mode="markers", name=label,
                                 visible=True, marker=dict(size=7, color=color, opacity=0.95), text=hover, hoverinfo="text"))
    add_map_layout(fig)
    fig.update_layout(legend=dict(orientation="h", y=1.02, x=0.02))
    add_plot_buttons(fig, [
        visibility_button("Total (OCM + OSM)", [True, True, True, True]),
        visibility_button("OCM", [True, True, False, False]),
        visibility_button("OSM", [False, False, True, True]),
    ])
    return finish_figure(fig, "Station locations: click a button to choose a source", 560)


def make_treemap():
    frame = state_counts.loc[state_counts["Combined"] > 0]
    ids = ["India"] + frame["state"].tolist()
    labels = ids
    parents = [""] + ["India"] * len(frame)
    combined_values = [frame["Combined"].sum()] + frame["Combined"].tolist()
    official_values = [frame["Official"].sum()] + frame["Official"].tolist()
    custom = [[None, None, None]] + frame[["Coverage_pct", "Official", "Combined"]].values.tolist()
    fig = go.Figure()
    for mode, colors, values, visible, suffix, hover in [
        ("Coverage", [None] + frame["Coverage_pct"].tolist(), combined_values, True, "%",
         "<b>%{label}</b><br>Stations: %{value:,}<br>Coverage: %{customdata[0]:.1f}%<br>Official: %{customdata[1]:,}<extra></extra>"),
        ("Stations", [None] + frame["Combined"].tolist(), combined_values, False, "",
         "<b>%{label}</b><br>Stations: %{value:,}<br>Coverage: %{customdata[0]:.1f}%<br>Official: %{customdata[1]:,}<extra></extra>"),
        ("Official", [None] + frame["Official"].tolist(), official_values, False, "",
         "<b>%{label}</b><br>Official stations: %{value:,}<br>Mapped (OCM + OSM): %{customdata[2]:,}<br>Coverage: %{customdata[0]:.1f}%<extra></extra>"),
    ]:
        fig.add_trace(go.Treemap(
            ids=ids, labels=labels, parents=parents, values=values, branchvalues="total",
            marker=dict(colors=colors,
              colorscale=NEON_SCALE, line=dict(color=COLORS["background"], width=1.5),
              showscale=True, colorbar=dict(outlinewidth=0, title=dict(text=mode, font=dict(color=COLORS["ink"])),
                                           ticksuffix=suffix,
                                           tickfont=dict(color=COLORS["muted"]))),
            customdata=custom, texttemplate="<b>%{label}</b><br>%{value:,}", visible=visible,
            hovertemplate=hover))
    add_plot_buttons(fig, [visibility_button("Color by coverage", [True, False, False]),
                           visibility_button("Color by stations", [False, True, False]),
                           visibility_button("Official totals", [False, False, True])])
    return finish_figure(fig, "State distribution · tile size = combined stations (or official total)", 500)

def polygon_xy(feature):
    xs, ys = [], []
    geometry = feature["geometry"]
    for polygon in geometry["coordinates"]:
        for ring_index, ring in enumerate(polygon):
            ring = [(round(x, 3), round(y, 3)) for x, y in ring]
            if (ring_area(ring) > 0) != (ring_index == 0):
                ring = ring[::-1]
            xs += [point[0] for point in ring] + [None]
            ys += [point[1] for point in ring] + [None]
    return xs, ys


def make_state_map(source="both", metric="stations", focus_state="All southern states"):
    names = [feature["properties"]["state"] for feature in geojson["features"]]
    source_columns = [("Total", "Combined"), ("OCM", "OCM"), ("OSM", "OSM"), ("Official", "Official")]
    max_count = max(float(state_counts[[col for _, col in source_columns]].to_numpy().max()), 1)
    fig = go.Figure()
    trace_groups = {}
    default_source = "Total"
    for source_label, value_col in source_columns:
        values = state_counts.set_index("state")[value_col]
        start = len(fig.data)
        has_zero = False
        for feature in geojson["features"]:
            name = feature["properties"]["state"]
            value = float(values.get(name, 0))
            is_zero = value == 0
            has_zero = has_zero or is_zero
            color = COLORS["bad"] if is_zero else sample_colorscale(
                NEON_COLORS,
                [np.log10(value + 1) / np.log10(max_count + 1)],
            )[0]
            xs, ys = polygon_xy(feature)
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="lines", fill="toself", fillcolor=color,
                line=dict(color=COLORS["line"], width=0.8), hoveron="fills", hoverinfo="text",
                text=f"<b>{name}</b><br>{source_label}: {value:,.0f} stations",
                legendgroup=f"zero_{source_label}" if is_zero else f"{source_label}_{name}",
                showlegend=False, visible=(source_label == default_source),
            ))
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode="markers", name="No stations found",
            legendgroup=f"zero_{source_label}",
            marker=dict(size=12, symbol="square", color=COLORS["bad"]),
            visible=(source_label == default_source), showlegend=has_zero,
        ))
        trace_groups[source_label] = list(range(start, len(fig.data)))
    fig.update_xaxes(visible=True, title="Longitude (°)", range=[73.0, 83.5], constrain="domain",
                     showgrid=False, zeroline=False)
    fig.update_yaxes(visible=True, title="Latitude (°)", range=[6.5, 20.5],
                     scaleanchor="x", scaleratio=np.cos(np.radians(13.5)), showgrid=False, zeroline=False)
    fig.update_layout(legend=dict(x=0.02, y=0.02, bgcolor="rgba(0,0,0,0)", groupclick="togglegroup"))
    n_traces = len(fig.data)
    buttons = []
    for label, source_label in [("Total (OCM + OSM)", "Total"), ("OCM", "OCM"),
                                ("OSM", "OSM"), ("Official", "Official")]:
        visible = [False] * n_traces
        for trace_index in trace_groups[source_label]:
            visible[trace_index] = True
        buttons.append(visibility_button(label, visible))
    add_plot_buttons(fig, buttons)
    return finish_figure(fig, "State station totals · Total (OCM + OSM)", 610)


def make_geographic_scatter(state="All southern states"):
    """Bubble map of state-level station totals at approximate state centroids."""
    totals = state_counts.copy()
    if state and state != "All southern states":
        totals = totals.loc[totals["state"] == state].copy()
    centroids = []
    for feature in geojson["features"]:
        name = feature["properties"]["state"]
        geometry = feature["geometry"]
        coords = []
        for polygon in geometry["coordinates"]:
            coords.extend(polygon[0][:-1])
        if coords:
            centroids.append({"state": name, "lon": float(np.mean([pt[0] for pt in coords])),
                              "lat": float(np.mean([pt[1] for pt in coords]))})
    points = pd.DataFrame(centroids).merge(totals, on="state", how="inner")
    fig = go.Figure(go.Scatter(
        x=points["lon"], y=points["lat"], mode="markers+text", text=points["state"],
        textposition="top center", name="State totals",
        marker={"size": np.maximum(12, np.sqrt(points["Combined"].clip(lower=0)) * 1.7),
                "color": points["Coverage_pct"], "colorscale":[[0,"#FF5A36"],[0.5,"#FFD447"],[1,"#39FF88"]],
                "cmin":0,"cmax":max(100, float(points["Coverage_pct"].max()) if not points.empty else 100),
                "showscale":True,"colorbar":{"title":"Coverage %"},
                "line":{"color":COLORS["ink"],"width":1},"opacity":0.88},
        customdata=points[["Official","OCM","OSM","Combined","Coverage_pct"]],
        hovertemplate="<b>%{text}</b><br>Longitude: %{x:.2f}°<br>Latitude: %{y:.2f}°<br>"
                      "Combined stations: %{customdata[3]:,.0f}<br>Official: %{customdata[0]:,.0f}<br>"
                      "OCM: %{customdata[1]:,.0f} · OSM: %{customdata[2]:,.0f}<br>"
                      "Coverage: %{customdata[4]:.1f}%<extra></extra>"))
    fig.update_xaxes(title="Longitude (°)", range=[73,83.5], dtick=2, constrain="domain")
    fig.update_yaxes(title="Latitude (°)", range=[6.5,20.5], dtick=2,
                     scaleanchor="x", scaleratio=np.cos(np.radians(13.5)))
    return finish_figure(fig, "Geographic footprint by state · bubble size = combined stations", 540)


def make_coverage_figure():
    fig = go.Figure()
    sources = [("OCM", "OCM", COLORS["ocm"]), ("OSM", "OSM", COLORS["osm"]),
               ("Total", "Combined", COLORS["combined"])]
    for label, value_col, color in sources:
        frame = state_counts[["state", "Official", value_col]].copy()
        frame["coverage"] = np.where(frame["Official"] > 0, frame[value_col] / frame["Official"] * 100, 0)
        top = frame.nlargest(10, "coverage").sort_values("coverage", ascending=True)
        zero = frame.loc[frame["coverage"] == 0].sort_values("Official", ascending=False)
        visible = label == "Total"
        fig.add_trace(go.Bar(y=top["state"], x=top["coverage"], orientation="h", name=f"{label} · leaders",
                             marker_color=color, visible=visible, showlegend=False,
                             customdata=top[[value_col, "Official"]].values,
                             hovertemplate="<b>%{y}</b><br>Coverage: %{x:.1f}%<br>Source stations: %{customdata[0]:,}"
                                           "<br>Official: %{customdata[1]:,}<extra></extra>"))
        fig.add_trace(go.Scatter(x=zero["coverage"], y=zero["state"], mode="markers", name=f"{label} · zero",
                                 marker=dict(color=COLORS["bad"], size=12, line=dict(color=COLORS["ink"], width=1)), visible=visible, showlegend=False,
                                 hovertemplate="<b>%{y}</b><br>0% coverage · no stations found<extra></extra>"))
    fig.update_xaxes(ticksuffix="%", title="Share of official station count")
    add_plot_buttons(fig, [visibility_button("Total (OCM + OSM)", [False, False, False, False, True, True]),
                           visibility_button("OCM", [True, True, False, False, False, False]),
                           visibility_button("OSM", [False, False, True, True, False, False])])
    return finish_figure(fig, "Coverage leaders and zero-coverage states · Total (OCM + OSM)", 560)


def make_bivariate_scatter():
    """Compare official totals with records found in each source for the five-state sample."""
    frame = state_counts[["state", "Official", "OCM", "OSM", "Combined"]].copy()
    axis_max = float(frame[["Official", "OCM", "OSM", "Combined"]].to_numpy().max()) * 1.08
    axis_max = max(axis_max, 1.0)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[0, axis_max], y=[0, axis_max], mode="lines", name="Parity (equal counts)",
        line=dict(color=COLORS["official"], width=2, dash="dash"), hoverinfo="skip", visible=True))

    sources = [("Combined", "Total (OCM + OSM)", COLORS["combined"]),
               ("OCM", "OCM", COLORS["ocm"]),
               ("OSM", "OSM", COLORS["osm"])]
    max_gap = max(float((frame["Official"] - frame["Combined"]).clip(lower=0).max()), 1.0)
    for value_col, label, color in sources:
        visible = value_col == "Combined"
        x = frame["Official"].to_numpy(dtype=float)
        y = frame[value_col].to_numpy(dtype=float)
        gap = np.maximum(x - y, 0)
        pct = np.where(x > 0, y / np.where(x > 0, x, 1) * 100, 0)
        sizes = 12 + 15 * np.sqrt(gap / max_gap)
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="markers+text", text=frame["state"], textposition="top center",
            name=label, visible=visible,
            marker=dict(size=sizes, color=color, line=dict(color=COLORS["ink"], width=1), opacity=0.9),
            customdata=np.column_stack([pct, gap]),
            hovertemplate="<b>%{text}</b><br>Official: %{x:,.0f}<br>" + label + ": %{y:,.0f}"
                          "<br>Record-count ratio: %{customdata[0]:.1f}%"
                          "<br>Difference from official count: %{customdata[1]:,.0f}<extra></extra>"))

    x_off = frame["Official"].to_numpy(dtype=float)
    fig.add_trace(go.Scatter(
        x=x_off, y=x_off, mode="markers+text", text=frame["state"], textposition="top center",
        name="Official", visible=False,
        marker=dict(size=12 + 15 * np.sqrt(x_off / max(float(x_off.max()), 1.0)), color=COLORS["official"],
                    line=dict(color=COLORS["ink"], width=1), opacity=0.9),
        hovertemplate="<b>%{text}</b><br>Official: %{x:,.0f}<extra></extra>"))

    fig.update_xaxes(title="Official station count (PIB)", range=[0, axis_max], rangemode="tozero")
    fig.update_yaxes(title="Records in selected crowd source", range=[0, axis_max],
                     scaleanchor="x", scaleratio=1)
    fig.update_layout(legend=dict(orientation="h", y=1.12, x=0))
    add_plot_buttons(fig, [
        visibility_button("Total (OCM + OSM)", [True, True, False, False, False]),
        visibility_button("OCM", [True, False, True, False, False]),
        visibility_button("OSM", [True, False, False, True, False]),
        visibility_button("Official", [True, False, False, False, True]),
    ])
    return finish_figure(fig, "Official counts vs crowd-sourced records · bubble size = record-count gap", 560)


def make_density_map():
    frames = [("Total", combined_points), ("OCM", ocm_points), ("OSM", osm_points)]
    lon_range, lat_range = (73, 83.5), (6.5, 20.5)
    bins_x, bins_y = 48, 48
    range_2d = [lon_range, lat_range]
    common_max = max(
        int(np.histogram2d(frame["long"], frame["lat"], bins=(bins_x, bins_y),
                           range=range_2d)[0].max())
        for _, frame in frames
    )
    common_max = max(common_max, 1)
    fig = go.Figure()

    # State outlines retain geographic context without loading an OSM tile layer.
    boundary_lon, boundary_lat = [], []
    for feature in geojson["features"]:
        for polygon in feature["geometry"]["coordinates"]:
            for ring_index, ring in enumerate(polygon):
                if ring_index != 0:
                    continue
                boundary_lon.extend([point[0] for point in ring] + [None])
                boundary_lat.extend([point[1] for point in ring] + [None])
    fig.add_trace(go.Scatter(
        x=boundary_lon, y=boundary_lat, mode="lines", name="State boundaries",
        line=dict(color="rgba(190,205,235,0.38)", width=0.8), hoverinfo="skip", showlegend=False,
        visible=True,
    ))

    for label, frame in frames:
        fig.add_trace(go.Histogram2dContour(
            x=frame["long"], y=frame["lat"], name=label,
            nbinsx=bins_x, nbinsy=bins_y, ncontours=12,
            xbins=dict(start=lon_range[0], end=lon_range[1],
                       size=(lon_range[1] - lon_range[0]) / bins_x),
            ybins=dict(start=lat_range[0], end=lat_range[1],
                       size=(lat_range[1] - lat_range[0]) / bins_y),
            autocontour=False, zmin=0, zmax=common_max,
            contours=dict(start=1, end=common_max,
                          size=max(1, common_max / 12), coloring="fill"),
            colorscale=[[0,"#3B1717"],[0.20,"#8F241D"],[0.45,"#E84A27"],[0.72,"#FF9B32"],[1,"#FFE66D"]],
            colorbar=dict(outlinewidth=0, title="Stations / grid cell", tickmode="linear",
                          tick0=0, dtick=max(1, round(common_max / 5))),
            line_smoothing=0.75, line_width=0, showscale=(label == "Total"),
            hovertemplate="Longitude: %{x:.2f}<br>Latitude: %{y:.2f}<br>"
                          "Stations in local grid: %{z:.0f}<extra></extra>",
            visible=(label == "Total"),
        ))
    add_plot_buttons(fig, [
        visibility_button("Total (OCM + OSM)", [True, True, False, False]),
        visibility_button("OCM", [True, False, True, False]),
        visibility_button("OSM", [True, False, False, True]),
    ])
    fig.update_xaxes(title="Longitude (°)", range=lon_range, dtick=5, gridcolor=COLORS["line"])
    fig.update_yaxes(title="Latitude (°)", range=lat_range, dtick=5, gridcolor=COLORS["line"],
                     scaleanchor="x", scaleratio=np.cos(np.radians(13.5)))
    fig.update_layout(plot_bgcolor="#171312", paper_bgcolor="#0F1218")
    return finish_figure(fig, "Southern India station density · shared scale across sources", 560)

def make_state_gap(state="All southern states"):
    frame = state_counts.copy()
    frame["Gap"] = frame["OCM"] - frame["OSM"]
    frame["Gap_pct"] = np.where(frame[["OCM", "OSM"]].max(axis=1) > 0,
                                frame["Gap"] / frame[["OCM", "OSM"]].max(axis=1) * 100, 0)
    if state and state != "All southern states":
        frame = frame.loc[frame["state"] == state]
    else:
        frame = frame.reindex(frame["Gap"].abs().sort_values(ascending=False).index).head(18)
    fig = go.Figure()
    for label, column, visible in [("Record gap", "Gap", True), ("Relative gap", "Gap_pct", False)]:
        d = frame.sort_values(column, ascending=True)
        fig.add_trace(go.Bar(y=d["state"], x=d[column], orientation="h", name=label, visible=visible,
                             marker_color=np.where(d[column] >= 0, COLORS["ocm"], COLORS["osm"]),
                             customdata=d[["OCM", "OSM"]].values,
                             hovertemplate="<b>%{y}</b><br>Gap: %{x:+.1f}<br>OCM: %{customdata[0]:,}"
                                           "<br>OSM: %{customdata[1]:,}<extra></extra>"))
    fig.add_vline(x=0, line_color=COLORS["muted"], line_width=1)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="OCM − OSM difference (station records)")
    add_plot_buttons(fig, [
        {"label": "Record gap", "method": "update",
         "args": [{"visible": [True, False]}, {"xaxis.title.text": "OCM − OSM difference (station records)"}]},
        {"label": "Relative gap %", "method": "update",
         "args": [{"visible": [False, True]}, {"xaxis.title.text": "Difference as share of larger source (%)"}]},
    ])
    return finish_figure(fig, "Largest OCM–OSM state gaps", 520)


def make_overlap():
    n_ocm, n_osm = len(ocm_points), len(osm_points)
    fig = go.Figure()
    views = []
    for threshold in [100, 500]:
        matched = osm_points["nearest_ocm_m"] <= threshold
        matched_osm = int(matched.sum())
        matched_ocm = int(osm_points.loc[matched, "nearest_ocm_idx"].nunique())
        labels = ["OCM only", "Nearby OCM sites", "OSM only"]
        values = [n_ocm - matched_ocm, matched_ocm, n_osm - matched_osm]
        visible = threshold == 100
        fig.add_trace(go.Bar(x=labels, y=values, name=f"{threshold} m", visible=visible,
                             marker_color=[COLORS["ocm"], COLORS["combined"], COLORS["osm"]],
                             text=[f"{v:,}" for v in values], textposition="outside",
                             customdata=[[matched_osm], [matched_osm], [matched_osm]],
                             hovertemplate="%{x}: %{y:,}<br>OSM matches: %{customdata[0]:,}<extra></extra>"))
        views.append(visible)
    fig.update_layout(barmode="group", showlegend=True, legend=dict(orientation="h", y=1.12, x=0))
    fig.update_xaxes(title="Station category")
    fig.update_yaxes(title="Station count (stations)")
    add_plot_buttons(fig, [visibility_button("100 m match", [True, False]),
                           visibility_button("500 m match", [False, True])])
    return finish_figure(fig, "Spatial matches by threshold · nearest-station rule", 400)


def make_distance_histogram():
    distances = osm_points["nearest_ocm_m"].clip(lower=1)
    logs = np.log10(distances.to_numpy(dtype=float))
    start, end = float(logs.min()), float(logs.max())
    size = (end - start) / 44 if end > start else 0.05
    threshold = np.log10(MATCH_M)
    grid = np.linspace(start, end if end > start else start + 0.05, 320)
    sample = logs if len(logs) <= 5000 else logs[np.linspace(0, len(logs) - 1, 5000).astype(int)]
    bandwidth = max(1.06 * np.std(sample) * len(sample) ** (-1 / 5), 0.035) if len(sample) > 1 else 0.1
    density = np.exp(-0.5 * ((grid[:, None] - sample[None, :]) / bandwidth) ** 2).mean(axis=1)
    density /= bandwidth * np.sqrt(2 * np.pi)
    density *= len(logs) * size  # Express KDE in histogram-count units.
    fig = go.Figure()
    masks = [(distances <= MATCH_M, f"Within {MATCH_M} m", COLORS["osm"]),
             (distances > MATCH_M, f"Beyond {MATCH_M} m", COLORS["bad"])]
    for mask, label, color in masks:
        fig.add_trace(go.Histogram(x=np.log10(distances.loc[mask]), name=label, visible=True,
                                   xbins=dict(start=start, end=end, size=size), opacity=0.48,
                                   marker_color=color, marker_line_color=COLORS["background"], marker_line_width=0.5,
                                   hovertemplate="log₁₀ distance: %{x:.2f}<br>Stations: %{y}<extra></extra>"))
    for side, color, selected in [
        ("Within 100 m · KDE", COLORS["osm"], grid <= threshold),
        ("Beyond 100 m · KDE", COLORS["bad"], grid >= threshold),
    ]:
        x = grid[selected]
        y = density[selected]
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=side, line=dict(color=color, width=2.5),
                                 fill="tozeroy", fillcolor=hex_rgba(color, 0.17),
                                 hovertemplate="Distance: %{x:.2f} log₁₀ m<br>KDE: %{y:.2f}<extra></extra>"))
    fig.add_vline(x=threshold, line_dash="dash", line_color=COLORS["gold"], line_width=2,
                  annotation_text="100 m match radius", annotation_position="top right",
                  annotation_font_color=COLORS["gold"])
    fig.update_layout(barmode="overlay", legend=dict(orientation="h", y=1.12, x=0), bargap=0.04)
    fig.update_xaxes(tickvals=np.log10([1, 10, 100, 1000, 10000, 100000]),
                     ticktext=["1 m", "10 m", "100 m", "1 km", "10 km", "100 km"],
                     title="Nearest OCM station distance · log scale")
    fig.update_yaxes(title="Stations / KDE (histogram-count scale)")
    add_plot_buttons(fig, [visibility_button("Both + KDE", [True, True, True, True]),
                           visibility_button("Within 100 m", [True, False, True, False]),
                           visibility_button("Beyond 100 m", [False, True, False, True])])
    return finish_figure(fig, "Distance from each OSM station to nearest OCM station", 420)


def make_distance_ecdf():
    distances = np.sort(osm_points["nearest_ocm_m"].clip(lower=1).to_numpy())
    percent = np.arange(1, len(distances) + 1) / len(distances) * 100
    ref = np.array([100, 500, 1000, 5000])
    ref_pct = np.array([(osm_points["nearest_ocm_m"] <= d).mean() * 100 for d in ref])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=distances, y=percent, mode="lines", name="Cumulative share",
                             line=dict(color=COLORS["osm"], width=3.5),
                             fill="tozeroy", fillcolor=hex_rgba(COLORS["osm"], 0.10),
                             hovertemplate="≤ %{x:,.0f} m: %{y:.1f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=ref, y=ref_pct, mode="markers+text", name="Reference distances",
                             marker=dict(size=13, color=[COLORS["osm"], COLORS["gold"], COLORS["warning"], COLORS["bad"]],
                                         line=dict(color=COLORS["ink"], width=1.2)),
                             text=[f"{p:.0f}% ≤ {d:,} m" for d, p in zip(ref, ref_pct)],
                             textposition="bottom right", textfont=dict(color=COLORS["ink"], size=12), hoverinfo="skip"))
    fig.update_xaxes(type="log", title="Distance to nearest OCM station · metres")
    fig.update_yaxes(ticksuffix="%", range=[0, 102], title="Cumulative share of OSM stations")
    add_plot_buttons(fig, [visibility_button("Curve + markers", [True, True]),
                           visibility_button("Curve only", [True, False]),
                           visibility_button("Reference markers", [False, True])])
    return finish_figure(fig, "How close OSM stations are to OCM stations", 420)


def make_southern_comparison():
    frame = state_counts.sort_values("Combined", ascending=True)
    fig = go.Figure()
    for label, color in [("OCM", COLORS["ocm"]), ("OSM", COLORS["osm"]), ("Official", COLORS["official"])]:
        fig.add_trace(go.Bar(y=frame["state"], x=frame[label], orientation="h", name=label,
                             marker_color=color, visible=True,
                             hovertemplate="<b>%{y}</b><br>" + label + ": %{x:,}<extra></extra>"))
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.12, x=0))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Station count (stations)")
    add_plot_buttons(fig, [visibility_button("All", [True, True, True]),
                           visibility_button("OCM + OSM", [True, True, False]),
                           visibility_button("OCM", [True, False, False]),
                           visibility_button("OSM", [False, True, False]),
                           visibility_button("Official", [False, False, True])])
    return finish_figure(fig, "Southern India · official, OCM and OSM station counts by state", 760)

def make_missing_chart():
    fig = go.Figure()
    source_traces = []
    rows = []
    for source, frame, color, stem_color in [
        ("OCM", ocm_raw, COLORS["ocm"], "rgba(0,229,255,0.42)"),
        ("OSM", osm_raw, COLORS["osm"], "rgba(57,255,136,0.42)"),
    ]:
        missing = frame.isna().mean().mul(100).sort_values(ascending=False).head(12)
        d = pd.DataFrame({"field": [f"{source} · {col}" for col in missing.index], "value": missing.values})
        d = d.sort_values("value", ascending=True)
        rows.append((source, d, color, stem_color))
    # Stems and endpoints use two coordinated shades per source.
    for source, d, color, stem_color in rows:
        xs, ys = [], []
        for field, value in zip(d["field"], d["value"]):
            xs.extend([0, value, None])
            ys.extend([field, field, None])
        stem_index = len(fig.data)
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=f"{source} range",
                                 line=dict(color=stem_color, width=3), hoverinfo="skip", visible=True,
                                 showlegend=False))
        dot_index = len(fig.data)
        fig.add_trace(go.Scatter(x=d["value"], y=d["field"], mode="markers", name=source,
                                 marker=dict(color=color, size=10, line=dict(color=COLORS["ink"], width=0.7)),
                                 customdata=d[["value"]], visible=True,
                                 hovertemplate="%{y}<br>Missing: %{x:.1f}%<extra></extra>"))
        source_traces.append((stem_index, dot_index))
    fig.update_xaxes(ticksuffix="%", range=[0, 105], title="Missing fields (%)")
    fig.update_yaxes(title="Source and field")
    add_plot_buttons(fig, [visibility_button("OCM + OSM", [True, True, True, True]),
                           visibility_button("OCM", [True, True, False, False]),
                           visibility_button("OSM", [False, False, True, True])])
    return finish_figure(fig, "Fields with the most missing values in raw data", 590)


def make_missing_heatmap():
    def matrix(frame, max_columns=24, max_rows=180):
        columns = frame.notna().mean().sort_values(ascending=False).index[:max_columns]
        m = frame[columns].isna()
        m = m.loc[m.sum(axis=1).sort_values().index]
        if len(m) > max_rows:
            m = m.iloc[np.linspace(0, len(m) - 1, max_rows).astype(int)]
        return m
    left, right = matrix(ocm_raw), matrix(osm_raw)
    fig = go.Figure()
    fig.add_trace(go.Heatmap(z=left.to_numpy(dtype=int), x=[f"OCM · {c}" for c in left.columns],
                             y=list(range(len(left))), xgap=1, showscale=False, name="OCM",
                             colorscale=[[0, "#0F1830"], [1, COLORS["bad"]]],
                             hovertemplate="%{x}<br>Missing: %{z}<extra></extra>"))
    fig.add_trace(go.Heatmap(z=right.to_numpy(dtype=int), x=[f"OSM · {c}" for c in right.columns],
                             y=list(range(len(right))), xgap=1, showscale=False, name="OSM",
                             colorscale=[[0, "#0F1830"], [1, COLORS["bad"]]],
                             hovertemplate="%{x}<br>Missing: %{z}<extra></extra>"))
    fig.update_xaxes(tickangle=-55, title="Source field")
    fig.update_yaxes(showticklabels=False, autorange="reversed")
    add_plot_buttons(fig, [visibility_button("OCM + OSM", [True, True]),
                           visibility_button("OCM", [True, False]),
                           visibility_button("OSM", [False, True])])
    return finish_figure(fig, "Raw-data missingness · sampled rows", 480)



def _bh_adjust(p_values):
    p_values = np.asarray(p_values, dtype=float)
    if not len(p_values):
        return p_values
    order = np.argsort(p_values)
    ranked = p_values[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1].clip(0, 1)
    result = np.empty_like(adjusted)
    result[order] = adjusted
    return result


def _missingness_state_test(frame, labels, source, seed):
    """Permutation test of field-missingness independence from state, within one source."""
    labels = canonical_state(pd.Series(labels, index=frame.index)).fillna("Unmapped state")
    eligible = labels.notna()
    data = frame.loc[eligible]
    states = labels.loc[eligible].astype(str)
    state_codes, state_names = pd.factorize(states, sort=True)
    if len(data) < 2 or len(state_names) < 2:
        return pd.DataFrame()
    missing = data.isna().to_numpy(dtype=bool)
    totals = missing.sum(axis=0)
    keep = (totals > 0) & (totals < len(data))
    if not keep.any():
        return pd.DataFrame()
    missing = missing[:, keep]
    fields = np.asarray(data.columns, dtype=object)[keep]
    n, n_fields = missing.shape
    group_sizes = np.bincount(state_codes, minlength=len(state_names)).astype(float)
    observed_by_group = np.vstack([
        missing[state_codes == group].sum(axis=0) for group in range(len(state_names))
    ]).astype(float)
    expected_missing = group_sizes[:, None] * (totals[keep][None, :] / n)
    expected_present = group_sizes[:, None] * ((n - totals[keep])[None, :] / n)

    def pearson_stat(observed_missing):
        observed_present = group_sizes[:, None] - observed_missing
        first = np.divide((observed_missing - expected_missing) ** 2, expected_missing,
                          out=np.zeros_like(expected_missing), where=expected_missing > 0)
        second = np.divide((observed_present - expected_present) ** 2, expected_present,
                           out=np.zeros_like(expected_present), where=expected_present > 0)
        return (first + second).sum(axis=0)

    observed = pearson_stat(observed_by_group)
    # Permute whole rows to preserve co-missingness between columns while breaking
    # the link between each row's missingness and its state label.
    rng = np.random.default_rng(seed)
    exceed = np.zeros(n_fields, dtype=np.int64)
    permutations = 999
    state_masks = [state_codes == group for group in range(len(state_names))]
    for _ in range(permutations):
        shuffled = missing[rng.permutation(n), :]
        permuted_by_group = np.vstack([shuffled[mask].sum(axis=0) for mask in state_masks])
        exceed += pearson_stat(permuted_by_group) >= observed - 1e-12
    p_values = (exceed + 1) / (permutations + 1)
    dof = max(len(state_names) - 1, 1)
    cramers_v = np.sqrt(np.maximum(observed, 0) / (n * min(1, dof)))
    result = pd.DataFrame({
        "source": source, "field": fields.astype(str),
        "missing_pct": totals[keep] / n * 100,
        "chi2": observed, "p": p_values, "cramers_v": cramers_v,
        "n": n, "states": len(state_names),
    })
    result["q"] = _bh_adjust(result["p"].to_numpy())
    return result


_MISSINGNESS_TEST_RESULTS = None

def _get_missingness_test_results():
    global _MISSINGNESS_TEST_RESULTS
    if _MISSINGNESS_TEST_RESULTS is None:
        _MISSINGNESS_TEST_RESULTS = pd.concat([
            _missingness_state_test(ocm_raw, raw_ocm_state, "OCM", 20261104),
            _missingness_state_test(osm_raw, raw_osm_state, "OSM", 20261105),
        ], ignore_index=True)
    return _MISSINGNESS_TEST_RESULTS


def make_missingness_test():
    tests = _get_missingness_test_results()
    fig = go.Figure()
    sources = [("OCM", COLORS["ocm"]), ("OSM", COLORS["osm"])]
    for source, color in sources:
        data = tests.loc[tests["source"] == source].nsmallest(12, "q").sort_values("q", ascending=False)
        if data.empty:
            continue
        labels = [f"{source} · {field}" for field in data["field"]]
        qvals = data["q"].clip(lower=1 / 1000)
        strength = -np.log10(qvals)
        fig.add_trace(go.Scatter(
            x=strength, y=labels, mode="markers", name=source,
            marker=dict(color=color, size=8 + data["cramers_v"].to_numpy() * 34,
                        line=dict(color=COLORS["ink"], width=0.7), opacity=0.9),
            customdata=np.column_stack([data["missing_pct"], data["p"], data["q"],
                                        data["cramers_v"], data["n"], data["states"]]),
            hovertemplate=("<b>%{y}</b><br>Missing: %{customdata[0]:.1f}%"
                           "<br>Permutation p: %{customdata[1]:.3f}"
                           "<br>FDR-adjusted q: %{customdata[2]:.3f}"
                           "<br>Cramér's V: %{customdata[3]:.3f}"
                           "<br>Rows: %{customdata[4]:.0f} · states: %{customdata[5]:.0f}<extra></extra>")))
    fig.add_vline(x=-np.log10(0.05), line_dash="dash", line_color=COLORS["warning"],
                  annotation_text="q = 0.05", annotation_position="top right")
    fig.update_xaxes(title="−log₁₀(FDR-adjusted q) · further right = stronger evidence",
                     rangemode="tozero")
    fig.update_yaxes(title="Source · raw field", automargin=True)
    add_plot_buttons(fig, [visibility_button("OCM + OSM", [True, True]),
                           visibility_button("OCM", [True, False]),
                           visibility_button("OSM", [False, True])])
    return finish_figure(fig, "Does raw-field missingness vary by state? · permutation test", 610)


def _iqr_outlier_summary(values):
    values = pd.to_numeric(values, errors="coerce").dropna()
    if len(values) < 4:
        return values, np.nan, np.nan, np.nan, pd.Series(False, index=values.index)
    q1, q3 = values.quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    flagged = (values < low) | (values > high)
    return values, float(low), float(high), float(iqr), flagged


def make_outlier_diagnostic():
    specs = [
        ("OCM", ocm, "power_kw", "Power per station (kW)", "id", COLORS["ocm"]),
        ("OSM", osm, "points", "Capacity tag (charge positions)", "uid", COLORS["osm"]),
    ]
    fig = make_subplots(rows=1, cols=2, subplot_titles=(
        "OCM · rated power (kW)", "OSM · capacity tag (positions)"))
    for col, (source, frame, field, axis_title, id_field, color) in enumerate(specs, start=1):
        values, low, high, iqr, flagged = _iqr_outlier_summary(frame[field])
        ids = frame.loc[values.index, id_field].astype(str)
        fig.add_trace(go.Box(
            y=values, x=[source] * len(values), name=source, boxpoints=False,
            marker_color=color, line_color=color, fillcolor=hex_rgba(color, 0.24),
            customdata=ids.to_numpy(), showlegend=False,
            hovertemplate="Station %{customdata}<br>Value: %{y}<extra></extra>"), row=1, col=col)
        if flagged.any():
            fig.add_trace(go.Scatter(
                x=[source] * int(flagged.sum()), y=values.loc[flagged], mode="markers",
                name=f"{source} · IQR flags", marker=dict(color=COLORS["bad"], size=9,
                    line=dict(color=COLORS["ink"], width=0.6)), customdata=ids.loc[flagged].to_numpy(),
                hovertemplate="Potential outlier · station %{customdata}<br>Value: %{y}<extra></extra>",
                showlegend=False), row=1, col=col)
            if np.isfinite(high) and high > 0:
                fig.add_hline(y=high, line_dash="dash", line_color=COLORS["bad"],
                              opacity=0.7, row=1, col=col)
            if np.isfinite(low) and low > 0:
                fig.add_hline(y=low, line_dash="dash", line_color=COLORS["bad"],
                              opacity=0.7, row=1, col=col)
    fig.update_xaxes(showticklabels=False, title=None, row=1, col=1)
    fig.update_xaxes(showticklabels=False, title=None, row=1, col=2)
    fig.update_yaxes(title="kW", row=1, col=1, rangemode="tozero")
    fig.update_yaxes(title="Capacity count", row=1, col=2, rangemode="tozero")
    fig.update_layout(showlegend=False, boxmode="group")
    return finish_figure(fig, "IQR screen · values outside the fences are flagged for review, not deletion", 470)


def make_level_power_lof():
    frame = ocm_connections_raw[["id", "level_id", "power_kw", "state", "town", "title"]].copy()
    frame["power_kw"] = pd.to_numeric(frame["power_kw"], errors="coerce")
    frame["level_id"] = pd.to_numeric(frame["level_id"], errors="coerce")
    frame = frame.loc[frame["power_kw"].gt(0) & frame["level_id"].isin([1, 2, 3])].dropna(subset=["power_kw", "level_id"])
    if len(frame) < 25:
        fig = go.Figure()
        fig.add_annotation(text="Insufficient paired power and level data for LOF", x=.5, y=.5, xref="paper", yref="paper", showarrow=False)
        return finish_figure(fig, "LOF review · power and charging level", 520)
    log_power = np.log10(frame["power_kw"].to_numpy())
    spread = np.quantile(log_power, .75) - np.quantile(log_power, .25)
    spread = spread if spread > 0 else 1.0
    features = np.column_stack([(log_power - np.median(log_power)) / spread,
                                *[(frame["level_id"].to_numpy() == level).astype(float) for level in [1, 2, 3]]])
    distances = np.sqrt(np.maximum(((features[:, None, :] - features[None, :, :]) ** 2).sum(axis=2), 0))
    np.fill_diagonal(distances, np.inf)
    k = min(20, len(frame) - 1)
    neighbor_ix = np.argpartition(distances, k - 1, axis=1)[:, :k]
    row_ix = np.arange(len(frame))[:, None]
    k_distance = distances[row_ix, neighbor_ix].max(axis=1)
    reachability = np.maximum(distances[row_ix, neighbor_ix], k_distance[neighbor_ix])
    local_density = k / np.maximum(reachability.sum(axis=1), 1e-12)
    lof = local_density[neighbor_ix].mean(axis=1) / np.maximum(local_density, 1e-12)
    frame["lof_score"] = lof
    frame["lof_flag"] = frame["lof_score"] > 1.5
    frame["level_label"] = frame["level_id"].map({1: "Level 1", 2: "Level 2", 3: "Level 3"})
    fig = go.Figure()
    for flag, name, color in [(False, "Typical neighbourhood", COLORS["ocm"]), (True, "LOF > 1.5 · review", COLORS["bad"])]:
        part = frame.loc[frame["lof_flag"] == flag]
        fig.add_trace(go.Scatter(x=part["power_kw"], y=part["level_label"], mode="markers", name=name,
            marker=dict(color=color, size=np.where(part["lof_flag"], 10, 7), opacity=.78),
            customdata=part[["id", "state", "town", "title", "lof_score"]],
            hovertemplate="Station %{customdata[0]} · %{customdata[1]}<br>%{customdata[2]}<br>%{customdata[3]}<br>Power %{x} kW<br>LOF %{customdata[4]:.2f}<extra></extra>"))
    fig.add_vline(x=450, line_dash="dash", line_color=COLORS["bad"], annotation_text="450 kW domain limit")
    fig.update_xaxes(type="log", title="Reported connector power (kW, log scale)")
    fig.update_yaxes(title="Categorical charging level", categoryorder="array", categoryarray=["Level 1", "Level 2", "Level 3"])
    flagged=int(frame["lof_flag"].sum())
    fig.update_layout(title=f"LOF flags {flagged:,} of {len(frame):,} paired records for review", legend_title=None)
    return finish_figure(fig, "Local Outlier Factor · joint power and charging-level neighbourhoods", 520)


def make_cleaning_log():
    log = cleaning_log.copy()
    required = {"source", "cleaning_step", "action", "rows_affected"}
    if not required.issubset(log.columns):
        fig = go.Figure()
        fig.add_annotation(text="Cleaning log columns are unavailable", x=0.5, y=0.5,
                           xref="paper", yref="paper", showarrow=False)
        return finish_figure(fig, "Cleaning operations", 390)
    log["rows_affected"] = pd.to_numeric(log["rows_affected"], errors="coerce")
    log = log.dropna(subset=["rows_affected"])
    log = log.loc[log["rows_affected"] > 0].copy()
    log["source"] = log["source"].astype(str).str.strip()
    log["cleaning_step"] = log["cleaning_step"].astype(str).str.strip()
    log["action"] = log["action"].astype(str).str.strip()
    if log.empty:
        fig = go.Figure()
        fig.add_annotation(text="No valid cleaning-log records to display", x=0.5, y=0.5,
                           xref="paper", yref="paper", showarrow=False)
        return finish_figure(fig, "Cleaning operations", 390)

    def source_color(source):
        key = str(source).casefold()
        if "ocm" in key:
            return COLORS["ocm"]
        if "osm" in key:
            return COLORS["osm"]
        return COLORS["combined"]

    # One ribbon per source-to-step path; action details remain available on hover.
    flow = (log.groupby(["source", "cleaning_step"], as_index=False)
            .agg(rows_affected=("rows_affected", "sum"),
                 actions=("action", lambda values: "; ".join(dict.fromkeys(values.astype(str))))))
    source_names = list(dict.fromkeys(flow["source"].tolist()))
    step_names = list(dict.fromkeys(flow["cleaning_step"].tolist()))
    labels = source_names + step_names
    source_index = {name: i for i, name in enumerate(source_names)}
    step_index = {name: len(source_names) + i for i, name in enumerate(step_names)}
    source_y = np.linspace(0.08, 0.92, len(source_names)).tolist() if len(source_names) > 1 else [0.5]
    step_y = np.linspace(0.04, 0.96, len(step_names)).tolist() if len(step_names) > 1 else [0.5]
    node_x = [0.02] * len(source_names) + [0.98] * len(step_names)
    node_y = source_y + step_y
    fig = go.Figure(go.Sankey(
        arrangement="fixed",
        node=dict(label=labels, x=node_x, y=node_y,
                  color=[source_color(source) for source in source_names]
                        + [COLORS["before"] for _ in step_names],
                  pad=18, thickness=22,
                  line=dict(color=COLORS["line"], width=0.8)),
        link=dict(source=[source_index[source] for source in flow["source"]],
                  target=[step_index[step] for step in flow["cleaning_step"]],
                  value=flow["rows_affected"].tolist(),
                  color=[hex_rgba(source_color(source), 0.5) for source in flow["source"]],
                  customdata=flow["actions"].tolist(),
                  hovertemplate="%{source.label} → %{target.label}<br>%{customdata}"
                                "<br>%{value:,} records affected<extra></extra>")))
    fig.update_layout(margin=dict(l=18, r=18, t=34, b=14),
                      annotations=[
                          dict(text="Data source", x=0.02, y=1.08, xref="paper", yref="paper",
                               showarrow=False, font=dict(color=COLORS["muted"])),
                          dict(text="Cleaning step", x=0.98, y=1.08, xref="paper", yref="paper",
                               xanchor="right", showarrow=False,
                               font=dict(color=COLORS["muted"]))])
    return finish_figure(fig, "Cleaning operations · source-to-step Sankey flow", 500)


def make_before_after():
    before = state_before.reindex(state_counts["state"], fill_value=0)
    after = state_after.reindex(state_counts["state"], fill_value=0)
    frame = pd.DataFrame({"state": state_counts["state"], "Before": before.values,
                          "After": after.values})
    frame["change"] = frame["After"] - frame["Before"]
    frame["change_pct"] = np.where(
        frame["Before"] > 0,
        frame["change"] / frame["Before"] * 100,
        np.where(frame["After"] > 0, 100.0, 0.0),
    )
    frame = frame.sort_values("Before", ascending=False).reset_index(drop=True)
    # Each state is a stack of three touching rows: before bar, a change block, after bar.
    # The change block spans the gap between the two bar ends, so it bridges before -> after.
    stride = 4.0
    y_before = np.arange(len(frame)) * stride
    y_change, y_after = y_before + 1, y_before + 2
    low = np.minimum(frame["Before"], frame["After"]).to_numpy(dtype=float)
    size = frame["change"].abs().to_numpy(dtype=float)
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=frame["Before"], y=y_before, base=0, width=0.95, orientation="h", name="Before cleaning",
        marker_color=COLORS["before"],
        text=frame["Before"].map(lambda n: f"{int(n):,}"), textposition="outside", cliponaxis=False,
        customdata=frame["state"],
        hovertemplate="<b>%{customdata}</b><br>Before: %{x:,}<extra></extra>"))
    fig.add_trace(go.Bar(
        x=size, y=y_change, base=low, width=0.95, orientation="h", name="Change",
        marker_color=[COLORS["osm"] if v >= 0 else COLORS["bad"] for v in frame["change"]],
        marker_line=dict(color=COLORS["ink"], width=0.8),
        text=[f"{int(d):+,} ({p:+.1f}%)" for d, p in zip(frame["change"], frame["change_pct"])],
        textposition="outside", cliponaxis=False,
        customdata=np.column_stack([frame["state"], frame["Before"], frame["After"],
                                    frame["change"], frame["change_pct"]]),
        hovertemplate="<b>%{customdata[0]}</b><br>Before: %{customdata[1]:,}<br>After: %{customdata[2]:,}<br>"
                      "Net change: %{customdata[3]:+,} records (%{customdata[4]:+.1f}%)<extra></extra>"))
    fig.add_trace(go.Bar(
        x=frame["After"], y=y_after, base=0, width=0.95, orientation="h", name="After cleaning",
        marker_color=COLORS["ocm"],
        text=frame["After"].map(lambda n: f"{int(n):,}"), textposition="outside", cliponaxis=False,
        customdata=frame["state"],
        hovertemplate="<b>%{customdata}</b><br>After: %{x:,}<extra></extra>"))
    # Legend swatches for the two change colours (the change trace is coloured per state).
    for label, color in [("Records gained", COLORS["osm"]), ("Records lost", COLORS["bad"])]:
        fig.add_trace(go.Bar(x=[None], y=[None], orientation="h", name=label, marker_color=color))
    fig.update_layout(barmode="overlay", legend=dict(orientation="h", y=1.08, x=0),
                      margin=dict(l=18, r=120, t=72, b=40))
    fig.update_xaxes(title="Station records", showgrid=True, rangemode="tozero")
    fig.update_yaxes(title="State / UT", autorange="reversed", showgrid=False, zeroline=False,
                     tickmode="array", tickvals=(y_change).tolist(), ticktext=frame["state"].tolist())
    return finish_figure(fig, "Before, change and after cleaning by state", 700)


def make_record_totals():
    labels = ["OCM", "OSM", "Combined"]
    before = [len(ocm_raw), len(osm_raw), len(ocm_raw) + len(osm_raw)]
    after = [len(ocm), len(osm), len(combined)]
    removed = [raw_count - clean_count for raw_count, clean_count in zip(before, after)]
    removed_pct = [count / raw_count * 100 if raw_count else 0
                   for count, raw_count in zip(removed, before)]
    fig = go.Figure()
    fig.add_bar(x=labels, y=before, name="Before", marker_color=COLORS["before"], visible=True,
                text=[f"{n:,}" for n in before], textposition="inside",
                textfont=dict(color=COLORS["ink"], size=11),
                customdata=[[count, pct] for count, pct in zip(removed, removed_pct)],
                hovertemplate="%{x} before: %{y:,}<br>Net fewer after cleaning: %{customdata[0]:,}"
                              " (%{customdata[1]:.1f}%)<extra></extra>")
    fig.add_bar(x=labels, y=after, name="After", marker_color=COLORS["osm"], visible=True,
                text=[f"{n:,}" for n in after], textposition="inside",
                textfont=dict(color="#050811", size=11),
                customdata=[[count, pct] for count, pct in zip(removed, removed_pct)],
                hovertemplate="%{x} after: %{y:,}<br>Net fewer after cleaning: %{customdata[0]:,}"
                              " (%{customdata[1]:.1f}%)<extra></extra>")
    for label, old_count, new_count, count, pct in zip(labels, before, after, removed, removed_pct):
        top = max(old_count, new_count)
        text = f"−{count:,} ({pct:.1f}%)"
        fig.add_annotation(x=label, y=top * 1.12, text=text, showarrow=False,
                           font=dict(color=COLORS["highlight"] if count == max(removed) else COLORS["muted"], size=12 if count == max(removed) else 10), yshift=7)
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.12, x=0))
    fig.update_yaxes(range=[0, max(before) * 1.32], title="Station records")
    add_plot_buttons(fig, [visibility_button("Before + after", [True, True]),
                           visibility_button("Before", [True, False]),
                           visibility_button("After", [False, True])])
    return finish_figure(fig, "Record totals before and after cleaning · net change above each group", 430)

def make_power_levels():
    level_counts = pd.DataFrame({"OCM": ocm["charger_level"].value_counts(),
                                 "OSM": osm["charger_level"].value_counts()}).reindex(LEVELS).fillna(0)
    fig = go.Figure()
    # Two pie traces share one chart; chart buttons switch between sources.
    for idx, source in enumerate(["OCM", "OSM"]):
        vals = level_counts[source].to_numpy()
        fig.add_trace(go.Pie(labels=LEVELS, values=vals, name=source, hole=0.42,
                             marker={"colors":LEVEL_COLORS,"line":{"color":COLORS["background"],"width":2}},
                             textinfo="percent", sort=False, visible=(idx == 0),
                             customdata=vals,
                             hovertemplate="<b>%{label}</b><br>"+source+": %{value:,.0f} stations · %{percent}<extra></extra>"))
    add_plot_buttons(fig, [visibility_button("OCM", [True, False]),
                           visibility_button("OSM", [False, True])])
    fig.update_layout(legend=dict(orientation="h", y=-0.08, x=0.05),
                      uniformtext_minsize=11, uniformtext_mode="hide")
    return finish_figure(fig, "Power levels by source · share of stations", 430)


def make_power_box():
    fig = go.Figure()
    for label, frame, color in [("OCM", ocm, COLORS["ocm"]), ("OSM", osm, COLORS["osm"])]:
        vals = frame["power_kw"].dropna()
        fig.add_trace(go.Box(y=vals, name=f"{label} · n={len(vals):,}", boxpoints="outliers",
                             marker=dict(color=color, outliercolor=COLORS["bad"], size=4), line=dict(color=color, width=2),
                             fillcolor=hex_rgba(color, 0.35)))
    fig.update_xaxes(title="Data source")
    fig.update_yaxes(type="log", title="Rated power (kW, log scale)")
    add_plot_buttons(fig, [visibility_button("OCM + OSM", [True, True]),
                           visibility_button("OCM", [True, False]),
                           visibility_button("OSM", [False, True])])
    return finish_figure(fig, "Station power ratings · valid values from 0–450 kW", 420)

# Data-driven KPIs from the same cleaned tables used by the analysis notebook.
matched_osm = int(osm_points["matched"].sum())
matched_ocm = int(osm_points.loc[osm_points["matched"], "nearest_ocm_idx"].nunique())
state_coverage_count = int((state_counts["Combined"] > 0).sum())
coverage_overall = state_counts["Combined"].sum() / state_counts["Official"].sum() * 100
zero_state_count = int((state_counts["Combined"] == 0).sum())
official_station_total = int(pd.to_numeric(official["total"], errors="coerce").fillna(0).sum())
national_official_station_total = int(pd.to_numeric(official_national["total"], errors="coerce").fillna(0).sum())

# ---------------------------------------------------------------------------
# Per-chart "story" captions. Every number is computed from the cleaned data at
# start-up, so the text stays correct if the data is refreshed. The "why" parts
# are hypotheses (marked "likely"/"most likely") that the team should be ready
# to defend or soften when presenting.
# ---------------------------------------------------------------------------
STORIES = {}
_STORY_BUILDERS = {}


def story_for(graph_id):
    def register(fn):
        _STORY_BUILDERS[graph_id] = fn
        return fn
    return register


def _sc():
    return state_counts.set_index("state")


def _pct(part, whole):
    return float(part) / float(whole) * 100 if whole else 0.0


def _densest_share(frame, top_fraction=0.10, bins=48):
    """Share of points that fall in the densest `top_fraction` of occupied map cells."""
    counts = np.histogram2d(frame["long"], frame["lat"], bins=(bins, bins),
                            range=[(73, 83.5), (6.5, 20.5)])[0].ravel()
    counts = np.sort(counts[counts > 0])[::-1]
    if counts.size == 0:
        return 0.0
    k = max(1, int(np.ceil(counts.size * top_fraction)))
    return float(counts[:k].sum() / counts.sum() * 100)


def _top_missing(frame, n=3):
    m = frame.isna().mean().mul(100).sort_values(ascending=False).head(n)
    return ", ".join(f"{c} ({v:.0f}%)" for c, v in m.items())


def _sparse_cols(frame):
    m = frame.isna().mean()
    return int((m > 0.5).sum()), int(len(m))


def _median_text(series):
    return f"{series.median():.0f} kW" if len(series) else "n/a"


@story_for("overview-source-counts")
def _story_source_counts():
    sc = _sc(); cov = sc["Coverage_pct"]
    big, best, worst = sc["Official"].idxmax(), cov.idxmax(), cov.idxmin()
    return (f"Within the five-state sample, {big} has the largest official total ({int(sc.loc[big, 'Official']):,}); "
            f"combined crowd-sourced records there number {int(sc.loc[big, 'Combined']):,} ({cov[big]:.1f}% of that "
            f"official count). The sample ratios run from {cov[worst]:.1f}% in {worst} to {cov[best]:.1f}% in {best}. "
            f"The provided official file contains {national_official_station_total:,} stations nationwide, but OCM/OSM "
            "inputs here are regional, so this dashboard cannot estimate a national crowd-sourced share. A low ratio "
            "means fewer records in these datasets, not that chargers are absent on the ground.")


@story_for("overview-station-map")
def _story_station_map():
    share = _densest_share(combined_points)
    return (f"The densest 10% of occupied map cells hold {share:.0f}% of all OCM + OSM points. Contributors mostly "
            "record chargers where they live and drive: city centres, malls and office parking. As a result, "
            "highway stretches between the big cities look empty, which is more likely a mapping gap than a "
            "charger gap. Switch between OCM and OSM to see which source fills which area.")


@story_for("overview-treemap")
def _story_treemap():
    sc = _sc(); sc = sc.loc[sc["Combined"] > 0]
    big, low = sc["Combined"].idxmax(), sc["Coverage_pct"].idxmin()
    return (f"Tile size is how many stations we found and colour is the share of the official count. {big} is the "
            f"biggest tile ({int(sc.loc[big, 'Combined']):,} records, {sc.loc[big, 'Coverage_pct']:.0f}% coverage); "
            f"{low} is the weakest at {sc.loc[low, 'Coverage_pct']:.0f}%. A big tile with a poor colour means a large "
            "network that is poorly mapped, so raw record counts alone overstate how complete the data is.")


@story_for("geo-state-map")
def _story_state_map():
    sc = _sc(); cov = sc["Coverage_pct"]
    if zero_state_count == 0:
        zero_text = ("Every southern state has at least some records, so the gap is about depth within states, "
                     "not whole states missing.")
    else:
        zero_text = (f"{zero_state_count} of {len(sc)} southern states have no combined records at all; those red "
                     "states are the clearest 'missing' answer.")
    return (f"Flip between Official and each source: a state that is dark in Official but pale in OCM or OSM is "
            f"where open data lags the real rollout. {zero_text} Best covered: {cov.idxmax()} "
            f"({cov.max():.0f}%); least covered: {cov.idxmin()} ({cov.min():.0f}%).")


@story_for("geo-state-geography")
def _story_bubbles():
    sc = _sc(); sc = sc.loc[sc["Combined"] > 0]
    big, low = sc["Combined"].idxmax(), sc["Coverage_pct"].idxmin()
    return (f"{big} has the biggest bubble ({int(sc.loc[big, 'Combined']):,} records) at {sc.loc[big, 'Coverage_pct']:.0f}% "
            f"coverage, while {low} sits at {sc.loc[low, 'Coverage_pct']:.0f}%. Compare size with colour: lots of "
            "records with a red-to-yellow colour means a heavily mapped area that is still only a fraction of the "
            "official network. Bubbles sit at approximate state centres, so read position loosely.")


@story_for("geo-coverage")
def _story_coverage():
    sc = _sc(); cov = sc["Coverage_pct"]
    return (f"{cov.idxmax()} leads at {cov.max():.0f}% and {cov.idxmin()} trails at {cov.min():.0f}%, a "
            f"{cov.max() - cov.min():.0f}-point spread. States that trail most likely have fewer active local mappers "
            "or operators who never publish to OCM/OSM, so the chargers exist but the open data does not see them. "
            "Switch to OCM or OSM to see which source is carrying the coverage in each state.")


@story_for("geo-bivariate")
def _story_bivariate():
    sc = _sc()
    gap = (sc["Official"] - sc["Combined"]).clip(lower=0)
    missing = float(gap.sum())
    best = sc["Coverage_pct"].idxmax()
    worst = sc["Coverage_pct"].idxmin()
    return (f"Each point compares official station counts with the combined OCM + OSM records in one of the five "
            f"covered southern states. Across this sample, {int(sc['Combined'].sum()):,} mapped records sit against "
            f"{int(sc['Official'].sum()):,} official stations, a {coverage_overall:.1f}% record-count ratio; the "
            f"largest difference is {missing:,.0f} records. {best} has the highest ratio ({sc.loc[best, 'Coverage_pct']:.1f}%) "
            f"and {worst} the lowest ({sc.loc[worst, 'Coverage_pct']:.1f}%). The ratio is not a verified completeness "
            "rate: definitions and snapshots differ, and crowd-sourced files do not cover the rest of India.")


@story_for("geo-density")
def _story_density():
    n_ocm, n_osm = len(ocm_points), len(osm_points)
    return (f"OCM contributes {_pct(n_ocm, n_ocm + n_osm):.0f}% and OSM {_pct(n_osm, n_ocm + n_osm):.0f}% of the "
            f"points, and the densest 10% of cells hold {_densest_share(combined_points):.0f}% of the combined data. "
            "Hotspots line up with the big metros in both sources; the dark gaps between them are where data, not "
            "necessarily chargers, is likely missing.")


@story_for("compare-overlap")
def _story_overlap():
    n_osm, n_ocm = len(osm_points), len(ocm_points)
    pct = _pct(matched_osm, n_osm)
    lead = (f"Only {pct:.0f}% of OSM stations ({matched_osm:,} of {n_osm:,}) sit within 100 m of an OCM station, so "
            f"{100 - pct:.0f}% of OSM is not in OCM at all." if pct < 50 else
            f"{pct:.0f}% of OSM stations ({matched_osm:,} of {n_osm:,}) sit within 100 m of an OCM station, so the "
            "two sources largely describe the same chargers.")
    return (f"{lead} OCM holds {n_ocm:,} stations versus {n_osm:,} in OSM. The two are fed by different "
            "contributors (operators and EV enthusiasts for OCM, local volunteers for OSM), so each records "
            "chargers the other misses. Merging recovers more of the network but needs de-duplication.")


@story_for("compare-distance")
def _story_distance():
    d = osm_points["nearest_ocm_m"]
    return (f"The median OSM station is {d.median():,.0f} m from the nearest OCM station; {_pct((d <= MATCH_M).sum(), len(d)):.0f}% "
            f"are within {MATCH_M} m and {_pct((d > 1000).sum(), len(d)):.0f}% are more than 1 km away. A spike near "
            "zero means one charger recorded twice; the long tail beyond the dashed line means OSM holds chargers "
            "OCM never recorded (or places them differently, e.g. building entrance versus parking bay).")


@story_for("compare-ecdf")
def _story_ecdf():
    d = osm_points["nearest_ocm_m"]
    p100, p500, p1k, p5k = (_pct((d <= t).sum(), len(d)) for t in (100, 500, 1000, 5000))
    tail = ("The curve flattens after the first few hundred metres, so widening the match radius stops helping: the "
            "remaining OSM stations are genuinely absent from OCM, not just shifted by coordinate noise."
            if p1k - p100 < 15 else
            "The curve keeps climbing past 100 m, so part of the 'unmatched' share is probably coordinate offset "
            "rather than truly missing stations; the 100 m rule is likely too strict.")
    return (f"{p100:.0f}% of OSM stations are within 100 m of an OCM station, {p500:.0f}% within 500 m, "
            f"{p1k:.0f}% within 1 km and {p5k:.0f}% within 5 km. {tail}")


@story_for("compare-state-gap")
def _story_state_gap():
    gap = _sc()["OCM"] - _sc()["OSM"]
    n_ocm, n_osm = int((gap > 0).sum()), int((gap < 0).sum())
    parts = [f"OCM has more records in {n_ocm} of {len(gap)} southern states and OSM in {n_osm}."]
    if n_ocm:
        parts.append(f"Largest OCM lead: {gap.idxmax()} (+{int(gap.max()):,}).")
    if n_osm:
        parts.append(f"Largest OSM lead: {gap.idxmin()} ({int(gap.min()):,}).")
    if n_ocm and n_osm:
        parts.append("The leader changing from state to state suggests each source depends on local contributors, "
                     "so no single source is a safe stand-in for the official count.")
    else:
        parts.append("One source leads everywhere, but the smaller source can still hold stations the leader lacks "
                     "(see the overlap chart), so neither is a safe stand-in for the official count.")
    return " ".join(parts)


@story_for("compare-south")
def _story_south():
    sc = _sc().sort_values("Combined", ascending=False)
    top = sc.index[0]
    return (f"Across the southern states OCM holds {int(sc['OCM'].sum()):,} records and OSM {int(sc['OSM'].sum()):,}. "
            f"In {top}, the biggest state by combined volume, it is {int(sc.loc[top, 'OCM']):,} versus "
            f"{int(sc.loc[top, 'OSM']):,}. Where one bar is much longer than the other, the shorter source is "
            "the one missing stations there.")


@story_for("quality-missing")
def _story_missing():
    return (f"Emptiest raw fields. OCM: {_top_missing(ocm_raw)}. OSM: {_top_missing(osm_raw)}. The sparsest fields "
            "are typically optional details: contributors add a charger's location first and skip the rest. The "
            "result is a station that exists in the data but is not usable for planning, so completeness has to be "
            "judged field by field, not by row count.")


@story_for("quality-heatmap")
def _story_heatmap():
    a1, b1 = _sparse_cols(ocm_raw)
    a2, b2 = _sparse_cols(osm_raw)
    return (f"{a1} of {b1} raw OCM columns and {a2} of {b2} raw OSM columns are more than half empty. Where a "
            "column is mostly empty it tends to be empty for nearly every row, which points to a structural cause "
            "(the field is not filled in by contributors) rather than random loss. More rows from the crowd "
            "would not fix this.")


@story_for("quality-missing-test")
def _story_missing_test():
    results = _get_missingness_test_results()
    if results.empty:
        return "No raw fields had enough observed and missing values to test state association."
    significant = results.loc[results["q"] < 0.05]
    if significant.empty:
        return ("After correcting for multiple field tests, none of the tested missingness patterns showed strong "
                "evidence of differing by state at q < 0.05. This is not proof that values are missing completely at random; "
                "rare fields and small state samples have limited power.")
    top = significant.sort_values("q").iloc[0]
    return (f"{len(significant)} field tests have FDR-adjusted q < 0.05; the strongest is {top['source']} · "
            f"{top['field']} (missing in {top['missing_pct']:.1f}% of rows, Cramér’s V {top['cramers_v']:.2f}). "
            "The permutation test asks whether missingness is associated with state within a source; it does not identify why." )


@story_for("quality-outliers")
def _story_outliers():
    o, _, _, _, oflag = _iqr_outlier_summary(ocm["power_kw"])
    s, _, _, _, sflag = _iqr_outlier_summary(osm["points"])
    return (f"Finding: the 1.5×IQR screen flags {int(oflag.sum())} of {len(o):,} OCM power values and "
            f"{int(sflag.sum())} of {len(s):,} OSM capacity values. IQR flags were review prompts and were retained. "
            "The separate domain check blanked 1 OCM power value (0 or above 450 kW) and 11 quantities above 15; "
            "all other flagged values remain in the data.")


@story_for("quality-level-power-lof")
def _story_level_power_lof():
    frame = ocm_connections_raw[["level_id", "power_kw"]].copy()
    frame["level_id"] = pd.to_numeric(frame["level_id"], errors="coerce")
    frame["power_kw"] = pd.to_numeric(frame["power_kw"], errors="coerce")
    paired = frame.loc[frame["power_kw"].gt(0) & frame["level_id"].isin([1, 2, 3])].dropna()
    log_power = np.log10(paired["power_kw"].to_numpy())
    spread = np.quantile(log_power, .75) - np.quantile(log_power, .25)
    spread = spread if spread > 0 else 1.0
    features = np.column_stack([(log_power - np.median(log_power)) / spread,
                                *[(paired["level_id"].to_numpy() == level).astype(float) for level in [1, 2, 3]]])
    distances = np.sqrt(np.maximum(((features[:, None, :] - features[None, :, :]) ** 2).sum(axis=2), 0))
    np.fill_diagonal(distances, np.inf)
    k = min(20, len(paired) - 1)
    neighbors = np.argpartition(distances, k - 1, axis=1)[:, :k]
    rows = np.arange(len(paired))[:, None]
    k_distance = distances[rows, neighbors].max(axis=1)
    reachability = np.maximum(distances[rows, neighbors], k_distance[neighbors])
    density = k / np.maximum(reachability.sum(axis=1), 1e-12)
    score = density[neighbors].mean(axis=1) / np.maximum(density, 1e-12)
    flagged = int((score > 1.5).sum())
    return (f"Final detector: LOF with k=20 on robust-scaled log₁₀ power and one-hot categorical level IDs. "
            f"It flags {flagged:,} of {len(paired):,} paired records above 1.5 for review. We kept those LOF flags; "
            "only the separate domain rules blanked values: 1 power value above 450 kW and 11 quantities above 15.")


@story_for("quality-cleaning-log")
def _story_cleaning_log():
    log = cleaning_log.copy()
    log["rows_affected"] = pd.to_numeric(log["rows_affected"], errors="coerce")
    steps = (log.loc[log["rows_affected"] > 0].groupby("cleaning_step")["rows_affected"]
             .sum().sort_values(ascending=False))
    text = f"The biggest cleaning step is '{steps.index[0]}' ({int(steps.iloc[0]):,} records)"
    if len(steps) > 1:
        text += f", followed by '{steps.index[1]}' ({int(steps.iloc[1]):,})"
    return (text + ". The former 1,465 quantity entry came from a column-mapping error and has been removed. "
            "After correcting the mapping, domain rules blanked 1 power value and 11 quantities. Ribbon widths count "
            "affected rows by step and can overlap; they do not represent a conserved sequence.")


@story_for("quality-state-counts")
def _story_before_after():
    sc = _sc()
    before, after = state_before.reindex(sc.index, fill_value=0), state_after.reindex(sc.index, fill_value=0)
    change = after - before
    change_pct = _pct(after.sum() - before.sum(), before.sum())
    big = change.abs().idxmax()
    why = ("Records are lost to duplicates and invalid coordinates, and gained where mislabelled state names (a "
           "city or a misspelling in the state field) are reassigned, so raw per-state counts misstate who is "
           "covered." if after.sum() < before.sum() else
           "Records are gained where mislabelled state names (a city or a misspelling in the state field) are "
           "reassigned to the right state, so raw per-state counts misstate who is covered.")
    return (f"Cleaning moved the southern total from {int(before.sum()):,} raw records to {int(after.sum()):,} "
            f"({change_pct:+.1f}%). The largest single-state change was {big} ({int(change[big]):+,}). {why}")


@story_for("quality-record-totals")
def _story_record_totals():
    b, a = len(ocm_raw) + len(osm_raw), len(combined)
    why = ("The drop is mostly duplicates (the same charger in both sources, or twice in one) and invalid rows, so "
           "adding the raw files together double-counts. " if a < b else "")
    return (f"Raw OCM + OSM records: {b:,}; after cleaning and de-duplication: {a:,} ({_pct(a - b, b):+.1f}%). "
            f"{why}The combined figure is the honest numerator for coverage.")


@story_for("infra-power-levels")
def _story_power_levels():
    def share(frame, level):
        return _pct((frame["charger_level"] == level).sum(), len(frame))

    def dc_of_recorded(frame):
        recorded = (frame["charger_level"] != "Not recorded").sum()
        return _pct((frame["charger_level"] == "DC fast (>22 kW)").sum(), recorded)

    return (f"{share(ocm, 'Not recorded'):.0f}% of OCM and {share(osm, 'Not recorded'):.0f}% of OSM stations have "
            f"no usable power value. Among those that do, DC fast chargers are {dc_of_recorded(ocm):.0f}% (OCM) "
            f"and {dc_of_recorded(osm):.0f}% (OSM). With so much unrecorded, these mixes are a floor on what is "
            "out there, and the source with more missing power data will look as if it has fewer fast chargers.")


@story_for("infra-power-ratings")
def _story_power_box():
    o, s = ocm["power_kw"].dropna(), osm["power_kw"].dropna()
    text = (f"Median power is {_median_text(o)} for OCM (n={len(o):,}) and {_median_text(s)} for OSM (n={len(s):,}). ")
    if "capacity" in osm_raw.columns:
        text += ("Caution: the OSM value comes from the 'capacity' tag, which in OSM normally counts how many "
                 "vehicles can charge at once, not kW, so this compares unlike quantities. Use the chart to show "
                 "OCM's power spread, not to claim OSM chargers are slow or fast.")
    else:
        text += "Each source records power differently, so part of any gap reflects what the platform asks for."
    return text


@story_for("infra-power-completeness")
def _story_power_completeness():
    o, s = ocm["power_kw"].notna().mean() * 100, osm["power_kw"].notna().mean() * 100
    text = (f"{o:.0f}% of OCM and {s:.0f}% of OSM stations carry a power value. A charger can be on the map and "
            "still say nothing about its speed, so 'present in the data' overstates 'useful for a driver'.")
    if o >= s:
        text += (" OCM is the more complete source, likely because its schema attaches power to each connector "
                 "while OSM relies on optional free-form tags.")
    return text


for _gid, _builder in _STORY_BUILDERS.items():
    try:
        STORIES[_gid] = _builder()
    except Exception as exc:  # a failed caption must never stop the dashboard from starting
        print(f"Story caption skipped for {_gid}: {exc}")

source_counts_initial = make_source_counts()
station_map_initial = make_station_map()
state_map_initial = make_state_map()
state_geography_initial = make_geographic_scatter()
state_gap_initial = make_state_gap()

OVERVIEW = page_wrap("Coverage snapshot", "How much of the public network is represented in the crowd-sourced files, and where are the gaps?", [
    html.Div([
        html.Strong("Scope note · ", style={"color": COLORS["warning"]}),
        f"The supplied OCM and OSM station files cover five southern states (Andhra Pradesh, Karnataka, Kerala, Tamil Nadu, Telangana) plus one OSM record in Puducherry. PIB totals cover {len(official_national):,} state/UT rows and {national_official_station_total:,} official stations nationwide. Since crowd-sourced inputs are regional, the ratios below describe only the matched five-state sample; they cannot estimate India's national crowd-sourced coverage or mark other states as having zero chargers."
    ], className="glass-card", style={**WIDE_CARD_STYLE, "color": COLORS["ink"], "lineHeight": "1.65", "borderLeft": f"4px solid {COLORS['warning']}"}),
    dbc.Col(html.Div([
        html.Label("Focus the state comparison", htmlFor="state-filter",
                   style={"fontSize": "12px", "fontWeight": 600, "color": COLORS["muted"]}),
        dcc.Dropdown(id="state-filter", options=[{"label": item, "value": item} for item in STATE_OPTIONS],
                     value="All southern states", clearable=False,
                     style={"maxWidth": "420px", "marginTop": "6px", "color": "#152033"}),
        html.Div("Showing all five covered states.", id="state-filter-summary",
                 style={"fontSize": "12px", "color": COLORS["muted"], "marginTop": "7px"}),
    ], className="glass-card", style={**CARD_STYLE, "padding": "14px 18px"}), xs=12, className="dashboard-grid-col"),
    kpi("OCM stations", f"{len(ocm):,}", "Cleaned records in the five-state sample", COLORS["ocm"]),
    kpi("OSM stations", f"{len(osm):,}", "Cleaned records in the five-state sample", COLORS["osm"]),
    kpi("Combined records", f"{len(combined):,}", f"{coverage_overall:.1f}% of sample PIB total · not national coverage", COLORS["combined"]),
    kpi("Sample PIB total", f"{official_station_total:,}", "Official stations in those same five states", COLORS["official"]),
    card("Coverage by source and state", "Coverage ratio = mapped records ÷ official state count. This is a snapshot comparison, not a verified count of unique covered chargers.",
         "geo-coverage", make_coverage_figure(), 560, wide=True),
    card("Do larger official networks receive more mapped records?", "Each point is one of the five states. The parity line marks equal counts; larger circles indicate a larger record-count gap. No trend line is fitted because five states are too few for a useful regression. Switch sources to compare OCM, OSM, and combined records.",
         "geo-bivariate", make_bivariate_scatter(), 560, wide=True),
    card("Source counts by state", "Absolute counts; use the source buttons to isolate series because official totals are much larger than mapped counts.",
         "overview-source-counts", source_counts_initial, 430, wide=True),
    card("Station locations", "Mapped OCM and OSM points in the project region; gaps between points cannot be interpreted as proof that chargers are absent.",
         "overview-station-map", station_map_initial, 560, wide=True),
])

GEOGRAPHY = page_wrap("Geographical Analysis", "Compare state-level coverage with the distribution and density of station points.", [
    card("State station totals", "Buttons select Total (OCM + OSM), OCM, OSM, or Official. Color intensity uses one shared log scale; hover for exact counts.",
         "geo-state-map", state_map_initial, 610, wide=True),
    card("Geographic footprint", "Each bubble marks an approximate state centroid; bubble size shows combined stations and color shows coverage of official totals.",
         "geo-state-geography", state_geography_initial, 540, wide=True),
    card("Station density", "Warm colors show OCM, OSM, and combined point-density hotspots. PIB publishes state totals without station coordinates, so official counts are shown in the adjacent state map rather than represented as point locations.", "geo-density", make_density_map(), 560, wide=True),
])

COMPARISON = page_wrap("OCM vs OSM Comparison", "Spatial matching uses each OSM station's nearest OCM station and a 100 m radius.", [
    card("Spatial overlap", "The circles summarize nearest-neighbour matches; circle size is illustrative.",
         "compare-overlap", make_overlap(), 400),
    card("Distance to the nearest OCM station", "Histogram with a KDE overlay; the area left of 100 m is shaded green and the area right of it red.",
         "compare-distance", make_distance_histogram(), 430),
    card("Distance reference curve", "Share of OSM stations within several distance thresholds.",
         "compare-ecdf", make_distance_ecdf(), 430, wide=True),
    card("OCM − OSM state gap", "Positive bars mean more OCM records; negative bars mean more OSM records.",
         "compare-state-gap", state_gap_initial, 520, wide=True),
    card("Southern India by state", "Official (PIB), OCM and OSM station counts for each southern state, sorted by combined volume. Use the buttons to isolate a series.",
         "compare-south", make_southern_comparison(), 400, wide=True),
    html.Div("A 100 m nearest-neighbour rule can match multiple OSM points to one OCM point. The overlap counts are reported separately for each source.",
             style={**WIDE_CARD_STYLE, "color": COLORS["muted"]}),
])

record_reductions = {
    "OCM": (len(ocm_raw), len(ocm)),
    "OSM": (len(osm_raw), len(osm)),
    "Combined": (len(ocm_raw) + len(osm_raw), len(combined)),
}
record_reduction_note = "Net fewer stations after cleaning: " + " · ".join(
    f"{name} −{before - after:,} ({(before - after) / before * 100:.1f}%)"
    for name, (before, after) in record_reductions.items()
)

QUALITY = page_wrap("Data Quality Analysis", "Trace cleaning decisions, test whether missingness varies by state, and flag extreme values for review.", [
    card("Missing values by field", "Lollipop plot of the 12 fields with the most missing values in each raw source.",
         "quality-missing", make_missing_chart(), 590, wide=True),
    card("Raw missingness pattern", "Sampled rows; red marks a missing field. Hover for source and field.",
         "quality-heatmap", make_missing_heatmap(), 480),
    card("Missingness association test", "Permutation test asks whether each raw field’s missingness is associated with state within its source. Points right of q = 0.05 threshold have stronger evidence after false-discovery-rate correction; marker size shows effect size.",
         "quality-missing-test", make_missingness_test(), 520),
    card("Outlier detection", "1.5×IQR screen on cleaned OCM rated power and OSM capacity counts. Panels use separate units; red points outside the fences are statistical flags for review, not values removed by cleaning.",
         "quality-outliers", make_outlier_diagnostic(), 460),
    card("Power and level anomaly review", "Local Outlier Factor combines log-scaled power with categorical level IDs. Red points above 1.5 merit inspection; the 450 kW line shows the domain review limit. Flags do not remove records.",
         "quality-level-power-lof", make_level_power_lof(), 500),
    card("Cleaning log", "Sankey groups affected records by source and cleaning step. Step counts may overlap; ribbon widths are not a sequential, conserved flow.",
         "quality-cleaning-log", make_cleaning_log(), 520, wide=True),
    card("Before and after by state", "For each state: the raw (before) count, the change block sitting between them (green = records gained, red = records lost) and the cleaned (after) count below. The change block spans exactly the gap between the two bar ends.",
         "quality-state-counts", make_before_after(), 700, wide=True),
    card("Overall record totals",
         "Values above each bar pair show the raw-to-cleaned reduction and percent change.",
         "quality-record-totals", make_record_totals(), 430, wide=True),
])

complete_power = pd.DataFrame({"Source": ["OCM", "OSM"],
                               "Power recorded %": [ocm["power_kw"].notna().mean() * 100,
                                                     osm["power_kw"].notna().mean() * 100]})
complete_power_fig = go.Figure(go.Bar(x=complete_power["Source"], y=complete_power["Power recorded %"],
                                      marker_color=[COLORS["ocm"], COLORS["osm"]],
                                      text=complete_power["Power recorded %"].map("{:.1f}%".format),
                                      textposition="outside"))
complete_power_fig.update_yaxes(range=[0, 105], ticksuffix="%", title="Stations with a power value")
complete_power_fig.add_bar(x=["OCM", "OSM"], y=[complete_power.loc[0, "Power recorded %"], 0],
                           marker_color=COLORS["ocm"], name="OCM", visible=True)
complete_power_fig.add_bar(x=["OCM", "OSM"], y=[0, complete_power.loc[1, "Power recorded %"]],
                           marker_color=COLORS["osm"], name="OSM", visible=True)
complete_power_fig.data = complete_power_fig.data[1:]
complete_power_fig.update_layout(barmode="group")
add_plot_buttons(complete_power_fig, [visibility_button("OCM + OSM", [True, True]),
                                      visibility_button("OCM", [True, False]),
                                      visibility_button("OSM", [False, True])])
complete_power_fig = finish_figure(complete_power_fig, "Stations with usable power data", 430)

INFRASTRUCTURE = page_wrap("Charging Infrastructure", "Power is derived from explicit output tags; OSM capacity counts are kept separate from kW.", [
    card("Power levels by source", "Pie slices show each source’s share in Level 1, Level 2 AC, DC fast, and not recorded categories. Use the chart buttons to switch OCM and OSM.",
         "infra-power-levels", make_power_levels(), 450, wide=True),
    card("Power completeness", "Missing OSM capacity values remain unrecorded; no values are imputed.",
         "infra-power-completeness", complete_power_fig, 430, wide=True),
])

TAB_ACCENT = COLORS["ocm"]
TAB_STYLE = {
    "backgroundColor": "transparent",
    "color": COLORS["muted"],
    "border": "none",
    "borderBottom": "none",
    "padding": "10px 20px",
    "marginRight": "0",
    "borderRadius": "12px",
    "fontSize": "14px",
    "fontWeight": 600,
    "width": "auto",
    "flex": "0 0 auto",
    "cursor": "pointer",
}
TAB_SELECTED_STYLE = {
    **TAB_STYLE,
    "color": COLORS["ink"],
    "borderBottom": "2px solid transparent",
    "boxShadow": "none",
}

APP_TABS = dcc.Tabs(
    id="dashboard-tabs", value="overview",
    className="dashboard-tabs",
    colors={"border": COLORS["line"], "primary": TAB_ACCENT, "background": COLORS["background"]},
    children=[
        dcc.Tab(label="Overview", value="overview", children=OVERVIEW,
                style=TAB_STYLE, selected_style=TAB_SELECTED_STYLE,
                className="nav-tab", selected_className="nav-tab--selected"),
        dcc.Tab(label="Geography", value="geography", children=GEOGRAPHY,
                style=TAB_STYLE, selected_style=TAB_SELECTED_STYLE,
                className="nav-tab", selected_className="nav-tab--selected"),
        dcc.Tab(label="Comparison", value="comparison", children=COMPARISON,
                style=TAB_STYLE, selected_style=TAB_SELECTED_STYLE,
                className="nav-tab", selected_className="nav-tab--selected"),
        dcc.Tab(label="Data Quality", value="quality", children=QUALITY,
                style=TAB_STYLE, selected_style=TAB_SELECTED_STYLE,
                className="nav-tab", selected_className="nav-tab--selected"),
        dcc.Tab(label="Infrastructure", value="infrastructure", children=INFRASTRUCTURE,
                style=TAB_STYLE, selected_style=TAB_SELECTED_STYLE,
                className="nav-tab", selected_className="nav-tab--selected"),
    ],
    style={"display": "flex", "flexWrap": "wrap", "alignItems": "end",
           "marginBottom": "20px", "borderBottom": f"1px solid {COLORS['line']}"},
)

print("Dashboard pages ready: Overview, Geography, Comparison, Data Quality, Infrastructure.")

app = Dash(__name__, title=PROJECT["title"], external_stylesheets=[dbc.themes.CYBORG])
app.index_string = r"""
<!DOCTYPE html>
<html>
  <head>
    {%metas%}
    <title>{%title%}</title>
    {%favicon%}
    {%css%}
    <style>
      :root { --bg:#050811; --ink:#EAF2FF; --muted:#A9B8D0; --line:#27314A; --ocm:#00E5FF; --osm:#39FF88;
              --combined:#B26BFF; --accent:#00D4FF; --ease:cubic-bezier(.22,.9,.28,1); }
      html, body { margin:0; min-height:100%; background:var(--bg); scroll-behavior:smooth; }
      body { overflow-x:hidden; }
      ::-webkit-scrollbar { width:10px; height:10px; }
      ::-webkit-scrollbar-thumb { background:#232a3b; border-radius:10px; border:2px solid var(--bg); }
      ::-webkit-scrollbar-thumb:hover { background:#34425e; }

      /* ambient animated background */
      body::before, body::after { content:""; position:fixed; z-index:0; pointer-events:none; border-radius:50%; will-change:transform; }
      body::before { width:60vmax; height:60vmax; top:-25vmax; left:-15vmax;
        background:radial-gradient(circle, rgba(0,229,255,.20), transparent 65%); animation:drift1 22s ease-in-out infinite alternate; }
      body::after { width:55vmax; height:55vmax; bottom:-25vmax; right:-15vmax;
        background:radial-gradient(circle, rgba(178,107,255,.18), transparent 65%); animation:drift2 26s ease-in-out infinite alternate; }
      @keyframes drift1 { to { transform:translate(12vmax,10vmax) scale(1.15); } }
      @keyframes drift2 { to { transform:translate(-10vmax,-8vmax) scale(1.2); } }
      .app-shell { position:relative; z-index:1; }
      .scroll-progress { position:fixed; top:0; left:0; height:3px; width:100%; z-index:200; transform-origin:left;
        transform:scaleX(0); background:linear-gradient(90deg,#00D4FF,#39FF88,#B26BFF); }

      /* header */
      .app-header { position:sticky; top:0; z-index:50; backdrop-filter:blur(16px) saturate(140%);
        -webkit-backdrop-filter:blur(16px) saturate(140%); border-bottom:1px solid rgba(255,255,255,.06) !important;
        box-shadow:0 10px 40px rgba(0,0,0,.45) !important; animation:slideDown .7s var(--ease) both; }
      @keyframes slideDown { from { opacity:0; transform:translateY(-24px); } }
      @keyframes fadeIn { from { opacity:0; } }
      .dashboard-main-title, .page-title {
        background:linear-gradient(90deg,#EAF2FF 0%,#00D4FF 30%,#39FF88 55%,#B26BFF 80%,#EAF2FF 100%);
        background-size:200% auto; -webkit-background-clip:text; background-clip:text;
        -webkit-text-fill-color:transparent; color:transparent !important; animation:sheen 9s linear infinite; }
      @keyframes sheen { to { background-position:200% center; } }
      .status-pill { display:flex; align-items:center; gap:8px; padding:7px 14px; border-radius:999px; font-size:12px;
        color:var(--muted); background:rgba(255,255,255,.04); border:1px solid rgba(255,255,255,.08); animation:fadeIn 1s .3s both; }
      .live-dot { width:8px; height:8px; border-radius:50%; background:var(--osm); animation:pulse 2s infinite; }
      @keyframes pulse { 0% { box-shadow:0 0 0 0 rgba(57,255,136,.6); } 70%,100% { box-shadow:0 0 0 9px rgba(57,255,136,0); } }

      /* layout + reveal on scroll / tab change */
      .dashboard-grid-row { row-gap:14px; margin-left:-7px; margin-right:-7px; }
      .dashboard-grid-col { padding-left:7px; padding-right:7px; min-width:0; display:flex; }
      .dashboard-grid-col:has(.Select-control), .dashboard-grid-col:has(.dash-dropdown) { position:relative; z-index:20; }
      .page-enter { animation:pageIn .6s var(--ease) both; }
      @keyframes pageIn { from { opacity:0; transform:translateY(18px); } }
      .js-reveal .dashboard-grid-col { opacity:0; transform:translateY(34px) scale(.975);
        transition:opacity .7s var(--ease), transform .7s var(--ease); transition-delay:var(--d,0ms); }
      .js-reveal .dashboard-grid-col.is-visible { opacity:1; transform:none; }

      /* tabs */
      .dashboard-tabs { gap:4px; padding:6px !important; width:fit-content; max-width:100%; border-radius:16px;
        border:1px solid rgba(255,255,255,.07) !important; background:rgba(15,18,24,.65);
        backdrop-filter:blur(10px); -webkit-backdrop-filter:blur(10px); }
      .nav-tab { position:relative !important; overflow:hidden; border:0 !important; border-radius:12px !important;
        background:transparent !important; color:var(--muted) !important; padding:10px 20px !important; margin:0 !important;
        transition:color .25s ease, background .4s var(--ease), transform .35s var(--ease), box-shadow .35s ease !important; }
      .nav-tab:hover { color:var(--ink) !important; background:rgba(255,255,255,.07) !important; transform:translateY(-2px) !important; }
      .nav-tab--selected, .nav-tab--selected:hover { color:#04101A !important;
        background:linear-gradient(135deg,#00D4FF,#39FF88) !important; transform:none !important;
        box-shadow:0 8px 24px rgba(0,229,255,.35) !important; }

      /* cards */
      .glass-card { position:relative; transition:transform .45s var(--ease), box-shadow .45s var(--ease), border-color .35s ease !important; }
      .glass-card::before { content:""; position:absolute; inset:0; border-radius:inherit; pointer-events:none; opacity:0;
        transition:opacity .4s ease; z-index:0;
        background:radial-gradient(520px circle at var(--mx,50%) var(--my,50%), rgba(0,212,255,.13), transparent 45%); }
      .glass-card:hover::before { opacity:1; }
      .glass-card > * { position:relative; z-index:1; }
      .glass-card:hover { transform:translateY(-4px); border-color:rgba(0,212,255,.35) !important;
        box-shadow:0 0 0 1px rgba(0,212,255,.14), 0 26px 60px rgba(0,0,0,.55) !important; }
      .kpi-card::after { content:""; position:absolute; left:0; top:0; height:3px; width:100%; border-radius:20px 20px 0 0;
        background:linear-gradient(90deg,var(--kpi-accent),transparent); transform:scaleX(0); transform-origin:left;
        transition:transform .6s var(--ease); }
      .kpi-card:hover::after { transform:scaleX(1); }
      .kpi-card:hover { transform:translateY(-8px) !important; border-color:var(--kpi-accent) !important;
        box-shadow:0 0 0 1px var(--kpi-accent), 0 20px 46px rgba(0,0,0,.55) !important; }

      /* chart buttons */
      .neon-button { position:relative !important; overflow:hidden; font-family:inherit;
        transition:transform .3s var(--ease), box-shadow .3s ease, background-color .3s ease, border-color .3s ease, filter .3s ease !important; }
      .neon-button::after { content:""; position:absolute; top:0; left:-120%; width:70%; height:100%; pointer-events:none;
        background:linear-gradient(100deg,transparent,rgba(255,255,255,.30),transparent); transform:skewX(-20deg);
        transition:left .65s var(--ease); }
      .neon-button:hover { transform:translateY(-2px) scale(1.05) !important; filter:brightness(1.15);
        background-color:rgba(0,212,255,.16) !important; border-color:rgba(0,212,255,.65) !important;
        box-shadow:0 8px 22px rgba(0,229,255,.25) !important; }
      .neon-button:hover::after { left:140%; }
      .neon-button:active { transform:scale(.94) !important; }

      /* dropdown */
      .Select-control, .Select--single > .Select-control, .dash-dropdown .Select-control {
        background:#0F1218 !important; border:1px solid #27314A !important; color:#EAF2FF !important;
        border-radius:12px !important; transition:border-color .25s ease, box-shadow .25s ease; }
      .Select-value-label, .Select-placeholder, .Select-input > input,
      .dash-dropdown .Select-value-label, .dash-dropdown .Select-placeholder { color:#EAF2FF !important; }
      .Select-menu-outer, .VirtualizedSelectOption, .dash-dropdown .Select-menu-outer {
        background:#0F1218 !important; color:#EAF2FF !important; border:1px solid #27314A !important; }
      .VirtualizedSelectFocusedOption, .Select-option.is-focused { background:#172236 !important; color:#FFFFFF !important; }
      .is-focused:not(.is-open) > .Select-control, .Select-control:hover { border-color:#00E5FF !important;
        box-shadow:0 0 0 3px rgba(0,229,255,.12); }
      .Select-arrow { border-top-color:#A9B8D0 !important; }

      @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after { animation:none !important; transition:none !important; }
        .js-reveal .dashboard-grid-col { opacity:1; transform:none; }
      }
      @media (max-width: 640px) { .dashboard-main-title { font-size:23px !important; } .status-pill { display:none; } }
    </style>
    <script>
    (function () {
      var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      var io = null, pending = false;
      if (!reduce && 'IntersectionObserver' in window) {
        document.documentElement.classList.add('js-reveal');
        io = new IntersectionObserver(function (entries) {
          var n = 0;
          entries.forEach(function (en) {
            if (!en.isIntersecting) return;
            var el = en.target; io.unobserve(el);
            el.style.setProperty('--d', (n++ * 80) + 'ms');
            el.classList.add('is-visible');
            var k = el.querySelector('.kpi-value');
            if (k) setTimeout(function () { countUp(k); }, 250);
          });
        }, { threshold: 0.06, rootMargin: '0px 0px -5% 0px' });
      }
      function countUp(el) {
        var node = el.firstChild;
        if (!node || node.nodeType !== 3 || !/^[\d,]+$/.test(node.nodeValue)) return;
        var target = parseInt(node.nodeValue.replace(/,/g, ''), 10), t0 = null, dur = 1300;
        function step(t) {
          if (t0 === null) t0 = t;
          var p = Math.min((t - t0) / dur, 1), e = 1 - Math.pow(1 - p, 4);
          node.nodeValue = Math.round(target * e).toLocaleString('en-US');
          if (p < 1) requestAnimationFrame(step);
        }
        requestAnimationFrame(step);
      }
      function scan() {
        document.querySelectorAll('.dashboard-grid-col:not([data-rv])').forEach(function (el) {
          el.setAttribute('data-rv', '1');
          if (io) io.observe(el); else el.classList.add('is-visible');
        });
      }
      new MutationObserver(function () {
        if (pending) return; pending = true;
        requestAnimationFrame(function () { pending = false; scan(); });
      }).observe(document.documentElement, { childList: true, subtree: true });

      var raf = 0, lx = 0, ly = 0, tgt = null;
      document.addEventListener('pointermove', function (e) {
        var c = e.target.closest && e.target.closest('.glass-card');
        if (!c) return;
        lx = e.clientX; ly = e.clientY; tgt = c;
        if (!raf) raf = requestAnimationFrame(function () {
          raf = 0; var r = tgt.getBoundingClientRect();
          tgt.style.setProperty('--mx', (lx - r.left) + 'px');
          tgt.style.setProperty('--my', (ly - r.top) + 'px');
        });
      }, { passive: true });

      window.addEventListener('scroll', function () {
        var bar = document.querySelector('.scroll-progress'); if (!bar) return;
        var h = document.documentElement.scrollHeight - window.innerHeight;
        bar.style.transform = 'scaleX(' + (h > 0 ? window.scrollY / h : 0) + ')';
      }, { passive: true });
    })();
    </script>
  </head>
  <body>
    <div class="scroll-progress"></div>
    {%app_entry%}
    <footer>
      {%config%}
      {%scripts%}
      {%renderer%}
    </footer>
  </body>
</html>
"""
app.layout = html.Div([
    dcc.Store(id="dashboard-shared-data", data=state_counts.to_dict("records")),
    html.Div([
        html.Div([
            html.Div([
                html.H1(PROJECT["title"], className="dashboard-main-title",
                        style={"fontSize": "30px", "lineHeight": 1.15, "fontWeight": 750,
                               "letterSpacing": "-0.5px", "margin": 0, "color": COLORS["ink"]}),
                html.P(PROJECT["subtitle"], style={"fontSize": "12px", "margin": "4px 0 0", "color": COLORS["muted"]}),
            ]),
        ], style={"display": "flex", "gap": "12px", "alignItems": "center"}),
        html.Div([html.Span(className="live-dot"), f"{PROJECT['region']} · Updated {PROJECT['last_updated']}"],
                 className="status-pill"),
    ], className="app-header",
       style={"display": "flex", "flexWrap": "wrap", "justifyContent": "space-between", "alignItems": "center",
              "gap": "16px", "padding": "15px 22px", "margin": "-20px -20px 22px",
              "backgroundColor": "rgba(5,8,17,0.72)"}),
    APP_TABS,
    html.Div("Sources: OpenChargeMap, OpenStreetMap, and PIB official state totals · charger levels use station power in kW.",
             style={"fontSize": "11px", "marginTop": "24px", "padding": "15px 4px",
                    "color": COLORS["muted"], "borderTop": f"1px solid {COLORS['line']}"}),
], className="app-shell", style={"minHeight": "100vh", "padding": "20px", "backgroundColor": "transparent", "border": "0",
          "color": COLORS["ink"], "fontFamily": "Arial, system-ui, sans-serif"})

print("Dashboard ready. Each chart has its own local buttons.")


@app.callback(
    Output("state-filter-summary", "children"),
    Input("state-filter", "value"),
    State("dashboard-shared-data", "data"),
)
def update_state_filter_summary(selected_state, shared_state_data):
    filtered = query_state_counts(selected_state)
    if selected_state and selected_state != "All southern states":
        match = next((row for row in (shared_state_data or []) if row.get("state") == selected_state), None)
        summary = (f"{selected_state}: {int(filtered.iloc[0]['Combined']):,} combined records from "
                   f"{int(match['Official']):,} official stations." if match and not filtered.empty
                   else "No state totals are available.")
    else:
        summary = "Showing the five covered southern states. National OCM/OSM coverage is not measurable from these regional files."
    return summary


@app.callback(
    Output({"type": "chart-graph", "graph": MATCH}, "figure"),
    Output({"type": "chart-button", "graph": MATCH, "index": ALL}, "style"),
    Input({"type": "chart-button", "graph": MATCH, "index": ALL}, "n_clicks"),
    Input("state-filter", "value"),
    State({"type": "chart-graph", "graph": MATCH}, "figure"),
    State({"type": "chart-graph", "graph": MATCH}, "id"),
    prevent_initial_call=True,
)
def update_chart_controls(n_clicks, selected_state, figure, graph_id):
    triggered = ctx.triggered_id
    if triggered == "state-filter":
        if graph_id.get("graph") != "overview-source-counts":
            return no_update, no_update
        updated = make_source_counts(selected_state).to_dict()
        button_count = len((updated.get("layout", {}).get("meta") or {}).get("chart_buttons", []))
        return updated, [chart_button_style(index == 0) for index in range(button_count)]
    if not isinstance(triggered, dict):
        raise PreventUpdate

    selected = int(triggered["index"])
    layout = figure.setdefault("layout", {})
    meta = layout.get("meta") or {}
    options = meta.get("chart_buttons", [])
    if selected >= len(options):
        raise PreventUpdate

    option = options[selected]
    args = option.get("args", [])
    method = option.get("method", "update")
    traces = figure.get("data", [])

    def set_nested(target, path, value):
        keys = path.split(".")
        current = target
        for key in keys[:-1]:
            current = current.setdefault(key, {})
        current[keys[-1]] = value

    def apply_trace_changes(changes):
        for key, values in changes.items():
            if isinstance(values, list) and len(values) == len(traces):
                for trace, value in zip(traces, values):
                    set_nested(trace, key, value)
            else:
                for trace in traces:
                    set_nested(trace, key, values)

    if args and method in ("update", "restyle"):
        if isinstance(args[0], dict):
            apply_trace_changes(args[0])
    if method == "relayout" and args and isinstance(args[0], dict):
        for key, value in args[0].items():
            set_nested(layout, key, value)
    elif method == "update" and len(args) > 1 and isinstance(args[1], dict):
        for key, value in args[1].items():
            set_nested(layout, key, value)

    for axis_name, axis in layout.items():
        if axis_name.startswith(("xaxis", "yaxis")) and isinstance(axis, dict):
            direction = "reversed" if axis.get("autorange") == "reversed" else True
            axis["autorange"] = direction
            axis.pop("range", None)
    map_layout = layout.get(MAP_LAYOUT_KEY)
    if isinstance(map_layout, dict):
        latitudes, longitudes = [], []
        for trace in traces:
            if trace.get("visible") is False:
                continue
            for key, target in (("lat", latitudes), ("lon", longitudes)):
                values = trace.get(key)
                if isinstance(values, list):
                    target.extend(float(value) for value in values if isinstance(value, (int, float)) and np.isfinite(value))
        if latitudes and longitudes:
            lat_span = max(latitudes) - min(latitudes)
            lon_span = max(longitudes) - min(longitudes)
            span = max(lat_span, lon_span, 0.08)
            map_layout["center"] = {"lat": (max(latitudes) + min(latitudes)) / 2,
                                    "lon": (max(longitudes) + min(longitudes)) / 2}
            map_layout["zoom"] = float(np.clip(np.log2(360 / span) - 1, 3.5, 11.5))
    layout["uirevision"] = f"{graph_id.get('graph', 'chart')}-{selected}-{sum(n_clicks or [])}"
    styles = [chart_button_style(index == selected) for index in range(len(options))]
    return figure, styles

server = app.server

if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=int(os.environ.get("PORT", "8050")))
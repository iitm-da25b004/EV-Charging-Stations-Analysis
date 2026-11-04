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
    "title": "How complete is the EV Charging Station Data?",
    "subtitle": "OpenChargeMap × OpenStreetMap × Official coverage",
    "region": "India",
    "last_updated": "October 2026",
}

BASE_DIR = Path(__file__).resolve().parent
DATA_CLEAN = BASE_DIR / "data" / "clean"
DATA_RAW = BASE_DIR / "data" / "raw"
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
}

official = pd.read_csv(FILES["official"])
ocm = pd.read_csv(FILES["ocm"])
osm = pd.read_csv(FILES["osm"])
combined = pd.read_csv(FILES["combined"])
ocm_raw = pd.read_csv(FILES["ocm_raw"], low_memory=False)
osm_raw = pd.read_csv(FILES["osm_raw"], encoding="utf-8-sig", low_memory=False)
cleaning_log = pd.read_csv(FILES["cleaning_log"]).iloc[:-1].copy()  # Exclude the erroneous final CSV row exactly once.
ocm_total = pd.read_csv(FILES["ocm_total"], low_memory=False)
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

for frame_name in ("official", "ocm", "osm", "combined"):
    frame = globals()[frame_name]
    globals()[frame_name] = frame.loc[frame["state"].isin(SOUTHERN_STATES)].copy()

ocm_total["state"] = canonical_state(ocm_total["state"])
ocm_total = ocm_total.loc[ocm_total["state"].isin(SOUTHERN_STATES)].copy()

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
ocm_total["power_kw"] = pd.to_numeric(ocm_total["power"], errors="coerce")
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
    osm["power_kw"] = osm["_station_key"].map(capacity_lookup)
    osm["points"] = osm["_station_key"].map(capacity_lookup)
else:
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
    osm["points"] = np.nan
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
        template="ev_atlas", title=dict(text=title, x=0.02, xanchor="left", pad=dict(t=2, b=6)),
        height=height, autosize=True, hoverlabel=dict(bgcolor="#151A22", bordercolor=COLORS["line"], font_color=COLORS["ink"]),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.018)",
        transition=dict(duration=500, easing="cubic-in-out"),
        margin=dict(l=58, r=30, t=110, b=74),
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
    "borderRadius": "20px", "padding": "20px", "minWidth": 0, "flex": "1 1 420px",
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
    "compare-south": "The paired OCM and OSM bars compare record volumes across states/UTs. The chart title says All India, but the underlying cleaned tables are filtered to five southern states, so it does not currently represent the full country. Similar bars also do not prove completeness; compare with official totals.",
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
        html.P(
            CHART_FINDINGS.get(graph_id, "This chart adds context to the source coverage picture. Compare it with the official state totals and remember that crowd-sourced maps can be incomplete."),
            style={"fontSize": "16px", "lineHeight": "1.6", "margin": "12px 2px 2px", "color": "#D7E3F5",
                   "fontWeight": 500},
        ),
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
    # Put every source on one linear scale anchored to the largest official
    # count in the displayed states, while retaining each source's true count
    # in hover text.
    official_values = pd.to_numeric(d["Official"], errors="coerce").fillna(0)
    scale_max = official_values.max()
    for label in ["Official", "OCM", "OSM", "Combined"]:
        values = pd.to_numeric(d[label], errors="coerce").fillna(0)
        plotted = np.where(scale_max > 0, values / scale_max * 100, 0)
        fig.add_bar(x=d["state"], y=plotted, name=label, marker_color=SOURCE_COLORS[label],
                    customdata=d[label],
                    hovertemplate="<b>%{x}</b><br>" + label + ": %{customdata:,}<extra></extra>")
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.12, x=0), xaxis_tickangle=-35)
    fig.update_xaxes(title="State / UT")
    # A log axis keeps the much smaller crowd-sourced bars visible beside the
    # official counts while retaining the true values in hover labels.
    fig.update_yaxes(title=f"Share of largest official state count · {scale_max:,.0f} stations = 100%",
                     range=[0, 105], ticksuffix="%", rangemode="tozero")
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
    values = [frame["Combined"].sum()] + frame["Combined"].tolist()
    custom = [[None, None]] + frame[["Coverage_pct", "Official"]].values.tolist()
    fig = go.Figure()
    for mode, colors, visible in [
        ("Coverage", [None] + frame["Coverage_pct"].tolist(), True),
        ("Stations", [None] + frame["Combined"].tolist(), False),
    ]:
        fig.add_trace(go.Treemap(
            ids=ids, labels=labels, parents=parents, values=values, branchvalues="total",
            marker=dict(colors=colors,
              colorscale=NEON_SCALE, line=dict(color=COLORS["background"], width=1.5),
              showscale=True, colorbar=dict(outlinewidth=0, title=dict(text=mode, font=dict(color=COLORS["ink"])),
                                           ticksuffix="%" if mode == "Coverage" else "",
                                           tickfont=dict(color=COLORS["muted"]))),
            customdata=custom, texttemplate="<b>%{label}</b><br>%{value:,}", visible=visible,
            hovertemplate="<b>%{label}</b><br>Stations: %{value:,}<br>Coverage: %{customdata[0]:.1f}%"
                          "<br>Official: %{customdata[1]:,}<extra></extra>"))
    add_plot_buttons(fig, [visibility_button("Color by coverage", [True, False]),
                           visibility_button("Color by stations", [False, True])])
    return finish_figure(fig, "State distribution · tile size = combined stations", 500)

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
    fig.add_trace(go.Bar(y=frame["state"], x=frame["OCM"], orientation="h", name="OCM",
                         marker_color=COLORS["ocm"], visible=True,
                         hovertemplate="<b>%{y}</b><br>OCM: %{x:,}<extra></extra>"))
    fig.add_trace(go.Bar(y=frame["state"], x=frame["OSM"], orientation="h", name="OSM",
                         marker_color=COLORS["osm"], visible=True,
                         hovertemplate="<b>%{y}</b><br>OSM: %{x:,}<extra></extra>"))
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.12, x=0))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Station count (stations)")
    add_plot_buttons(fig, [visibility_button("OCM + OSM", [True, True]),
                           visibility_button("OCM", [True, False]),
                           visibility_button("OSM", [False, True])])
    return finish_figure(fig, "All India · OCM and OSM station counts by state / UT", 760)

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
    frame = pd.DataFrame({"state": state_counts["state"], "Before": before.values, "After": after.values})
    frame["change"] = frame["After"] - frame["Before"]
    frame["change_pct"] = np.where(
        frame["Before"] > 0,
        frame["change"] / frame["Before"] * 100,
        np.where(frame["After"] > 0, 100.0, 0.0),
    )
    frame = frame.sort_values("Before", ascending=True).reset_index(drop=True)
    states = frame["state"].tolist()
    before_color = COLORS["combined"]
    after_color = COLORS["ocm"]
    change_colors = [COLORS["osm"] if value >= 0 else COLORS["bad"]
                     for value in frame["change_pct"]]
    change_labels = ["New" if b == 0 and a > 0 else f"{pct:+.1f}%"
                     for b, a, pct in zip(frame["Before"], frame["After"], frame["change_pct"])]

    fig = make_subplots(
        rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.12,
        column_widths=[0.64, 0.36],
        subplot_titles=("Station totals · before and after", "Change after cleaning"))
    fig.add_trace(go.Bar(
        x=frame["Before"], y=states, orientation="h", name="Before",
        marker_color=before_color, offsetgroup="counts",
        hovertemplate="<b>%{y}</b><br>Before: %{x:,}<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Bar(
        x=frame["After"], y=states, orientation="h", name="After",
        marker_color=after_color, offsetgroup="after",
        hovertemplate="<b>%{y}</b><br>After: %{x:,}<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Bar(
        x=frame["change_pct"], y=states, orientation="h", name="% change",
        marker_color=change_colors, text=change_labels, textposition="outside",
        textfont=dict(color=COLORS["ink"], size=11),
        customdata=frame[["Before", "After", "change"]].to_numpy(),
        hovertemplate="<b>%{y}</b><br>Before: %{customdata[0]:,}<br>"
                      "After: %{customdata[1]:,}<br>Change: %{x:+.2f}% "
                      "(%{customdata[2]:+,} records)<extra></extra>"), row=1, col=2)
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.14, x=0),
                      margin=dict(l=12, r=48, t=88, b=18))
    fig.update_xaxes(title="Station records", rangemode="tozero", row=1, col=1)
    low = min(0.0, float(frame["change_pct"].min()))
    high = max(0.0, float(frame["change_pct"].max()))
    pad = max((high - low) * 0.22, 0.18)
    fig.update_xaxes(title="Percent change", ticksuffix="%", range=[low - pad, high + pad],
                     zeroline=True, zerolinecolor=COLORS["muted"], zerolinewidth=1.5,
                     row=1, col=2)
    fig.update_yaxes(title="State / UT", autorange="reversed", row=1, col=1)
    fig.update_yaxes(showticklabels=False, row=1, col=2)
    return finish_figure(fig, "Before and after by state · counts and change", 560)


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
official_station_total = int(pd.to_numeric(official["total"], errors="coerce").fillna(0).sum())

source_counts_initial = make_source_counts()
station_map_initial = make_station_map()
state_map_initial = make_state_map()
state_geography_initial = make_geographic_scatter()
state_gap_initial = make_state_gap()

OVERVIEW = page_wrap("Overview", "A view of station coverage, source balance, and mapped locations across five southern states.", [
    dbc.Col(html.Div([
        html.Label("Focus the state comparison", htmlFor="state-filter",
                   style={"fontSize": "12px", "fontWeight": 600, "color": COLORS["muted"]}),
        dcc.Dropdown(id="state-filter", options=[{"label": item, "value": item} for item in STATE_OPTIONS],
                     value="All southern states", clearable=False,
                     style={"maxWidth": "420px", "marginTop": "6px", "color": "#152033"}),
        html.Div("Showing all southern states.", id="state-filter-summary",
                 style={"fontSize": "12px", "color": COLORS["muted"], "marginTop": "7px"}),
    ], className="glass-card", style={**CARD_STYLE, "padding": "14px 18px"}), xs=12, className="dashboard-grid-col"),
    kpi("OCM stations", f"{len(ocm):,}", "Cleaned station records", COLORS["ocm"]),
    kpi("OSM stations", f"{len(osm):,}", "Cleaned station records", COLORS["osm"]),
    kpi("Combined stations", f"{len(combined):,}", "Merged and de-duplicated", COLORS["combined"]),
    kpi("Official stations", f"{official_station_total:,}", "PIB state totals", COLORS["official"]),
    kpi("Within 100 m", f"{matched_osm:,}", f"OSM stations near OCM · ≈ {matched_ocm:,} OCM sites", COLORS["highlight"]),
    card("Source counts by state", "Top 12 states by combined count; use the chart buttons to compare sources.",
         "overview-source-counts", source_counts_initial, 430, wide=True),
    card("Station locations", "Map position encodes longitude (°) and latitude (°); hover for station name, state, and coordinates. Use the local buttons to show OCM, OSM, or both.",
         "overview-station-map", station_map_initial, 560, wide=True),
    card("State distribution", "Tile size is combined stations; color shows share of official stations found.",
         "overview-treemap", make_treemap(), 500, wide=True),
    html.Div(f"Overall combined coverage is {coverage_overall:.1f}% of the official PIB total across {state_coverage_count} states/UTs."
             f" {zero_state_count} states/UTs have no combined records.",
             style={**WIDE_CARD_STYLE, "color": COLORS["ink"]}),
])

GEOGRAPHY = page_wrap("Geographical Analysis", "Compare state-level coverage and station locations across five southern states.", [
    card("State station totals", "Buttons select Total (OCM + OSM), OCM, OSM, or Official. Color intensity uses one shared log scale; hover for exact counts.",
         "geo-state-map", state_map_initial, 610, wide=True),
    card("Geographic footprint", "Each bubble marks an approximate state centroid; bubble size shows combined stations and color shows coverage of official totals.",
         "geo-state-geography", state_geography_initial, 540),
    card("Coverage by source", "Buttons select OCM, OSM, or Total; PIB official totals are the denominator for every percentage.",
         "geo-coverage", make_coverage_figure(), 560),
    card("Station density", "Warm colors show OCM, OSM, and combined point-density hotspots. PIB publishes state totals without station coordinates, so official counts are shown in the adjacent state map rather than represented as point locations.", "geo-density", make_density_map(), 560, wide=True),
])

COMPARISON = page_wrap("OCM vs OSM Comparison", "The state comparisons use five southern states; spatial matching uses each OSM station's nearest OCM station and a 100 m radius.", [
    card("Spatial overlap", "The circles summarize nearest-neighbour matches; circle size is illustrative.",
         "compare-overlap", make_overlap(), 400),
    card("Distance to the nearest OCM station", "Histogram with a KDE overlay; the area left of 100 m is shaded green and the area right of it red.",
         "compare-distance", make_distance_histogram(), 430),
    card("Distance reference curve", "Share of OSM stations within several distance thresholds.",
         "compare-ecdf", make_distance_ecdf(), 430, wide=True),
    card("OCM − OSM state gap", "Positive bars mean more OCM records; negative bars mean more OSM records.",
         "compare-state-gap", state_gap_initial, 520, wide=True),
    card("All India by state", "OCM and OSM station counts for every state and UT, sorted by combined volume.",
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

QUALITY = page_wrap("Data Quality Analysis", "Review missing fields, cleaning actions, and record counts before and after cleaning.", [
    card("Missing values by field", "Lollipop plot of the 12 fields with the most missing values in each raw source.",
         "quality-missing", make_missing_chart(), 590, wide=True),
    card("Raw missingness pattern", "Sampled rows; red marks a missing field. Hover for source and field.",
         "quality-heatmap", make_missing_heatmap(), 500, wide=True),
    card("Cleaning log", "Sankey flow shows records moving from each source into its cleaning steps; OCM and OSM have distinct colors.",
         "quality-cleaning-log", make_cleaning_log(), 520, wide=True),
    card("Before and after by state", "Side-by-side Before and After bars show counts; the adjacent panel shows percentage change in red or green.",
         "quality-state-counts", make_before_after(), 650, wide=True),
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

INFRASTRUCTURE = page_wrap("Charging Infrastructure", "Power categories are derived from rated kW for OCM and OSM.", [
    card("Power levels by source", "Pie slices show each source’s share in Level 1, Level 2 AC, DC fast, and not recorded categories. Use the chart buttons to switch OCM and OSM.",
         "infra-power-levels", make_power_levels(), 450, wide=True),
    card("Power ratings", "OCM uses cleaned connection power; OSM uses capacity converted to numeric as requested, without filling missing values.",
         "infra-power-ratings", make_power_box(), 430),
    card("Power completeness", "Missing OSM capacity values remain unrecorded; no values are imputed.",
         "infra-power-completeness", complete_power_fig, 430),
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
      .dashboard-grid-row { row-gap:18px; margin-left:-9px; margin-right:-9px; }
      .dashboard-grid-col { padding-left:9px; padding-right:9px; min-width:0; display:flex; }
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
        summary = "Showing all southern states. Select one state to inspect its source counts."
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

    styles = [chart_button_style(index == selected) for index in range(len(options))]
    return figure, styles

server = app.server

if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=int(os.environ.get("PORT", "8050")))

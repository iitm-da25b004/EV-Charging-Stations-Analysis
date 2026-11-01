import os
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.colors import sample_colorscale
from dash import ALL, MATCH, Dash, Input, Output, State, ctx, dcc, html
from dash import dash_table
from dash.exceptions import PreventUpdate

PROJECT = {
    "title": "EV Charging Atlas",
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
    "osm_raw": DATA_RAW / "osm_stations_raw.csv",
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
cleaning_log = pd.read_csv(FILES["cleaning_log"])
ocm_total = pd.read_csv(FILES["ocm_total"], low_memory=False)
with FILES["geo"].open(encoding="utf-8") as fh:
    geojson = json.load(fh)

cleaning_log = cleaning_log.loc[:, [c for c in cleaning_log.columns
                                    if c != "" and not str(c).startswith("Unnamed:")]]

def state_key(value):
    return re.sub(r"\s+", " ", str(value).strip()).casefold()

OFFICIAL_STATE = {state_key(s): str(s).strip() for s in official["state"].dropna()}
def canonical_state(values):
    labels = values.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
    return labels.str.casefold().map(OFFICIAL_STATE).fillna(labels)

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
STATE_OPTIONS = ["All states / UTs"] + state_counts["state"].tolist()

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

COLORS = {
    "background": "#050811", "surface": "#0B1020", "plot": "#070B16",
    "ink": "#EAF2FF", "muted": "#9AAAC2", "line": "#27314A",
    "ocm": "#39C6FF", "osm": "#37F0C0", "combined": "#A78BFA",
    "official": "#FFB454", "accent": "#46BFEF", "warning": "#FFB454",
    "bad": "#FF4568",
}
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
LEVEL_COLORS = [COLORS["ocm"], COLORS["combined"], COLORS["osm"], COLORS["bad"]]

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
        template="ev_atlas", title=dict(text=title, x=0.02, xanchor="left"),
        height=height, hoverlabel=dict(bgcolor="#102235", font_color=COLORS["ink"]),
        paper_bgcolor=COLORS["surface"], plot_bgcolor=COLORS["plot"],
        margin=dict(l=45, r=24, t=100, b=48),
    )
    fig.update_xaxes(gridcolor=COLORS["line"], zerolinecolor=COLORS["line"], title_font_color=COLORS["muted"], title_font=dict(size=12), showline=False, mirror=False, ticks="outside", tickcolor=COLORS["line"])
    fig.update_yaxes(gridcolor=COLORS["line"], zerolinecolor=COLORS["line"], title_font_color=COLORS["muted"], title_font=dict(size=12), showline=False, mirror=False, ticks="outside", tickcolor=COLORS["line"])
    return fig


def add_map_layout(fig, zoom=3.6, center=(22.5, 80.0)):
    fig.update_layout(**{MAP_LAYOUT_KEY: dict(style="open-street-map", zoom=zoom,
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
    if state and state != "All states / UTs":
        return frame.loc[frame["state"] == state]
    return frame

# Dash page components use inline style dictionaries; no CSS file or injected CSS is used.
CARD_STYLE = {
    "backgroundColor": COLORS["surface"], "border": f"1px solid {COLORS['line']}",
    "borderRadius": "18px", "padding": "18px", "minWidth": 0, "flex": "1 1 420px",
    "boxShadow": "0 0 22px rgba(69, 214, 176, 0.08), 0 14px 34px rgba(0, 0, 0, 0.34)",
}
WIDE_CARD_STYLE = {**CARD_STYLE, "flex": "1 1 100%"}
GRID_STYLE = {"display": "flex", "flexWrap": "wrap", "gap": "18px", "alignItems": "stretch"}

def chart_button_style(selected=False):
    return {
        "backgroundColor": COLORS["accent"] if selected else COLORS["surface"],
        "color": "#FFFFFF" if selected else COLORS["muted"],
        "border": f"1px solid {COLORS['accent']}" if selected else f"1px solid {COLORS['line']}",
        "borderRadius": "9px",
        "padding": "8px 14px" if selected else "6px 11px",
        "fontSize": "13px" if selected else "12px",
        "fontWeight": 700 if selected else 500,
        "cursor": "pointer",
        "boxShadow": "0 0 18px rgba(217, 70, 239, 0.42)" if selected else "none",
        "transition": "all 140ms ease",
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
    return html.Div([
        html.Div([
            html.H3(title, style={"fontSize": "17px", "fontWeight": 600, "margin": "0", "color": COLORS["ink"]}),
            html.P(description, style={"fontSize": "12px", "margin": "6px 0 0", "color": COLORS["muted"]})
                if description else None,
        ], style={"padding": "2px 2px 6px"}),
        controls if options else None,
        dcc.Graph(id={"type": "chart-graph", "graph": graph_id}, figure=figure, responsive=True,
                  config={"displaylogo": False, "scrollZoom": False},
                  style={"height": f"{height}px", "width": "100%"}),
        html.P(
            f"This chart shows {title.lower()}, with the comparison and units identified in the title, axes, or legend. "
            f"It draws on {len(combined):,} cleaned combined station records (OCM: {len(ocm):,}; OSM: {len(osm):,}), "
            "so interpret source differences in light of their separate coverage.",
            style={"fontSize": "12px", "lineHeight": "1.55", "margin": "8px 2px 0", "color": COLORS["muted"]},
        ),
    ], style=style)

def section_title(title, note=None):
    return html.Div([
        html.H2(title, style={"fontSize": "21px", "margin": "24px 0 0", "color": COLORS["ink"]}),
        html.P(note, style={"fontSize": "13px", "margin": "4px 0 0", "color": COLORS["muted"]}) if note else None,
    ], style={"width": "100%", "borderBottom": f"1px solid {COLORS['line']}", "paddingBottom": "10px"})

def page_heading(title, subtitle):
    return html.Div([
        html.Div([
            html.H1(title, style={"fontSize": "30px", "lineHeight": 1.15, "margin": 0, "color": COLORS["ink"]}),
            html.P(subtitle, style={"fontSize": "14px", "margin": "8px 0 0", "maxWidth": "70ch", "color": COLORS["muted"]}),
        ]),
    ], style={"display": "flex", "flexWrap": "wrap", "justifyContent": "space-between",
              "alignItems": "end", "gap": "18px", "marginBottom": "22px"})

def kpi(label, value, note, accent):
    return html.Div([
        html.P(label, style={"fontSize": "12px", "margin": 0, "color": COLORS["muted"]}),
        html.Div(value, style={"fontSize": "29px", "fontWeight": 700, "marginTop": "8px", "color": accent}),
        html.P(note, style={"fontSize": "11px", "margin": "4px 0 0", "color": COLORS["muted"]}),
    ], className="kpi-card", style={**CARD_STYLE, "flex": "1 1 180px", "padding": "17px 18px",
              "--kpi-accent": accent,
              "border": f"1px solid {accent}",
              "boxShadow": f"0 0 20px {accent}20, 0 12px 28px rgba(0,0,0,0.30)"})

def page_wrap(title, subtitle, children):
    return html.Div([page_heading(title, subtitle), html.Div(children, style=GRID_STYLE)])

def make_source_counts(state="All states / UTs"):
    d = state_counts.nlargest(12, "Combined").sort_values("Combined")
    if state and state != "All states / UTs":
        d = state_counts.loc[state_counts["state"] == state]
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


def make_station_map(source="both", state="All states / UTs"):
    frames = [
        ("OCM", ocm_points, COLORS["ocm"], "title"),
        ("OSM", osm_points, COLORS["osm"], "uid"),
    ]
    fig = go.Figure()
    for label, frame, color, name_col in frames:
        hover = frame[name_col].fillna("").astype(str) + " · " + frame["state"].astype(str)
        fig.add_trace(ScatterMap(lat=frame["lat"], lon=frame["long"], mode="markers", showlegend=False,
                                 visible=True, marker=dict(size=17, color=color, opacity=0.12), hoverinfo="skip"))
        fig.add_trace(ScatterMap(lat=frame["lat"], lon=frame["long"], mode="markers", name=label,
                                 visible=True, marker=dict(size=7, color=color, opacity=0.88), text=hover, hoverinfo="text"))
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
              colorscale=[[0, "#10182B"], [0.35, "#174A68"], [0.65, "#167E82"], [0.85, "#247DA8"], [1, COLORS["accent"]]],
              showscale=True, colorbar=dict(title=dict(text=mode, font=dict(color=COLORS["ink"])),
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


def make_state_map(source="both", metric="stations", focus_state="All states / UTs"):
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
                ["#10182B", "#123A59", "#14677A", "#16A6A2", "#37F0C0"],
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
    fig.update_xaxes(visible=False, range=[66.5, 99.5], constrain="domain")
    fig.update_yaxes(visible=False, range=[5.5, 38.5], scaleanchor="x", scaleratio=1 / np.cos(np.radians(22)))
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


def make_state_ranking(source="both", state="All states / UTs"):
    source_columns = [
        ("Total", "Combined", COLORS["combined"]),
        ("OCM", "OCM", COLORS["ocm"]),
        ("OSM", "OSM", COLORS["osm"]),
        ("Official", "Official", COLORS["official"]),
    ]
    fig = go.Figure()
    tickvals = list(range(10)) + list(range(13, 23))
    labels_by_source = {}
    for label, column, color in source_columns:
        if state and state != "All states / UTs":
            ranked = state_counts.loc[state_counts["state"] == state].copy()
            y_values = [0] * len(ranked)
        else:
            top = state_counts.nlargest(10, column).sort_values(column, ascending=False)
            bottom = state_counts.nsmallest(10, column).sort_values(column, ascending=True)
            ranked = pd.concat([top, bottom], ignore_index=True)
            y_values = tickvals
        labels = ranked["state"].astype(str).tolist()
        labels_by_source[label] = labels
        fig.add_trace(go.Bar(
            x=ranked[column], y=y_values, orientation="h", name=label,
            visible=(label == "Total"),
            marker=dict(color=[COLORS["accent"] if value == ranked[column].max() else color for value in ranked[column]],
                        line=dict(color="#070B16", width=0.8)),
            customdata=ranked["state"],
            hovertemplate="<b>%{customdata}</b><br>" + label + ": %{x:,}<extra></extra>",
        ))
    if state and state != "All states / UTs":
        tickvals, initial_labels = [0], labels_by_source["Total"]
        y_range = [1, -1]
    else:
        initial_labels = labels_by_source["Total"]
        y_range = [23, -1]
        fig.add_hline(y=11, line_color=COLORS["line"], line_dash="dot", line_width=1.3)
    fig.update_yaxes(range=y_range, tickmode="array", tickvals=tickvals,
                     ticktext=initial_labels, title="Top 10 states / UTs  ·  gap  ·  Bottom 10")
    fig.update_xaxes(title="Station count")
    buttons = []
    for index, (label, _, _) in enumerate(source_columns):
        visible = [i == index for i in range(len(source_columns))]
        buttons.append({
            "label": "Total (OCM + OSM)" if label == "Total" else label,
            "method": "update",
            "args": [{"visible": visible}, {"yaxis.ticktext": labels_by_source[label]}],
        })
    add_plot_buttons(fig, buttons)
    return finish_figure(fig, "State ranking · top and bottom states shown separately", 560)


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
                                 marker=dict(color=COLORS["warning"], size=10), visible=visible, showlegend=False,
                                 hovertemplate="<b>%{y}</b><br>0% coverage · no stations found<extra></extra>"))
    fig.update_xaxes(ticksuffix="%", title="Share of official station count")
    add_plot_buttons(fig, [visibility_button("Total (OCM + OSM)", [False, False, False, False, True, True]),
                           visibility_button("OCM", [True, True, False, False, False, False]),
                           visibility_button("OSM", [False, False, True, True, False, False])])
    return finish_figure(fig, "Coverage leaders and zero-coverage states · Total (OCM + OSM)", 560)


def make_density_map():
    frames = [("Total", combined_points), ("OCM", ocm_points), ("OSM", osm_points)]
    lon_range, lat_range = (68, 98), (6, 38)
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
        line=dict(color="#34435F", width=0.8), hoverinfo="skip", showlegend=False,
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
            colorscale=[[0, "#10182B"], [0.25, "#FBBF24"], [0.55, "#F97316"],
                        [0.8, "#DC2626"], [1, "#67E8F9"]],
            colorbar=dict(title="Stations / grid cell", tickmode="linear",
                          tick0=0, dtick=max(1, round(common_max / 5))),
            line_smoothing=0.75, showscale=(label == "Total"),
            hovertemplate="Longitude: %{x:.2f}<br>Latitude: %{y:.2f}<br>"
                          "Stations in local grid: %{z:.0f}<extra></extra>",
            visible=(label == "Total"),
        ))
    add_plot_buttons(fig, [
        visibility_button("Total (OCM + OSM)", [True, True, False, False]),
        visibility_button("OCM", [True, False, True, False]),
        visibility_button("OSM", [True, False, False, True]),
    ])
    fig.update_xaxes(title="Longitude", range=lon_range, dtick=5, gridcolor=COLORS["line"])
    fig.update_yaxes(title="Latitude", range=lat_range, dtick=5, gridcolor=COLORS["line"],
                     scaleanchor="x", scaleratio=1 / np.cos(np.radians(22)))
    return finish_figure(fig, "India station density · shared scale across sources", 560)

def make_state_gap(state="All states / UTs"):
    frame = state_counts.copy()
    frame["Gap"] = frame["OCM"] - frame["OSM"]
    frame["Gap_pct"] = np.where(frame[["OCM", "OSM"]].max(axis=1) > 0,
                                frame["Gap"] / frame[["OCM", "OSM"]].max(axis=1) * 100, 0)
    if state and state != "All states / UTs":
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
    add_plot_buttons(fig, [visibility_button("Record gap", [True, False]),
                           visibility_button("Relative gap %", [False, True])])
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
    logs = np.log10(distances)
    start, end = float(logs.min()), float(logs.max())
    size = (end - start) / 44 if end > start else 0.05
    fig = go.Figure()
    masks = [(distances <= MATCH_M, f"Within {MATCH_M} m", COLORS["osm"]),
             (distances > MATCH_M, f"Beyond {MATCH_M} m", COLORS["bad"])]
    for mask, label, color in masks:
        fig.add_trace(go.Histogram(x=logs.loc[mask], name=label, visible=True,
                                   xbins=dict(start=start, end=end, size=size), opacity=0.82,
                                   marker_color=color, marker_line_color="#BDD2D9", marker_line_width=0.4,
                                   hovertemplate="log₁₀ distance: %{x:.2f}<br>Stations: %{y}<extra></extra>"))
    fig.add_vline(x=np.log10(MATCH_M), line_dash="dash", line_color=COLORS["bad"],
                  annotation_text="100 m match radius", annotation_position="top right")
    fig.update_layout(barmode="overlay", legend=dict(orientation="h", y=1.12, x=0), bargap=0.04)
    fig.update_xaxes(tickvals=np.log10([1, 10, 100, 1000, 10000, 100000]),
                     ticktext=["1 m", "10 m", "100 m", "1 km", "10 km", "100 km"],
                     title="Nearest OCM station distance · log scale")
    add_plot_buttons(fig, [visibility_button("Both", [True, True]),
                           visibility_button("Within 100 m", [True, False]),
                           visibility_button("Beyond 100 m", [False, True])])
    return finish_figure(fig, "Distance from each OSM station to nearest OCM station", 420)


def make_distance_ecdf():
    distances = np.sort(osm_points["nearest_ocm_m"].clip(lower=1).to_numpy())
    percent = np.arange(1, len(distances) + 1) / len(distances) * 100
    ref = np.array([100, 500, 1000, 5000])
    ref_pct = np.array([(osm_points["nearest_ocm_m"] <= d).mean() * 100 for d in ref])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=distances, y=percent, mode="lines", name="Cumulative share",
                             line=dict(color=COLORS["osm"], width=3),
                             hovertemplate="≤ %{x:,.0f} m: %{y:.1f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=ref, y=ref_pct, mode="markers+text", name="Reference distances",
                             marker=dict(size=11, color=[COLORS["ocm"], COLORS["accent"], COLORS["warning"], COLORS["bad"]],
                                         line=dict(color=COLORS["ink"], width=1)),
                             text=[f"{p:.0f}% ≤ {d:,} m" for d, p in zip(ref, ref_pct)],
                             textposition="bottom right", hoverinfo="skip"))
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
    add_plot_buttons(fig, [visibility_button("OCM + OSM", [True, True]),
                           visibility_button("OCM", [True, False]),
                           visibility_button("OSM", [False, True])])
    return finish_figure(fig, "All India · OCM and OSM station counts by state / UT", 760)

def make_missing_chart():
    fig = go.Figure()
    summaries = []
    for source, frame, color in [("OCM", ocm_raw, COLORS["ocm"]), ("OSM", osm_raw, COLORS["osm"])]:
        missing = frame.isna().mean().mul(100).sort_values(ascending=False).head(12)
        d = pd.DataFrame({"field": [f"{source} · {col}" for col in missing.index], "value": missing.values})
        d = d.sort_values("value", ascending=True)
        bar_colors = [COLORS["accent"] if value == d["value"].max() else color for value in d["value"]]
        fig.add_trace(go.Bar(y=d["field"], x=d["value"], orientation="h", name=source, marker_color=bar_colors,
                             visible=True, hovertemplate="%{y}<br>Missing: %{x:.1f}%<extra></extra>"))
    fig.update_xaxes(ticksuffix="%", range=[0, 105], title="Missing fields (%)")
    fig.update_yaxes(title="Source and field")
    add_plot_buttons(fig, [visibility_button("OCM + OSM", [True, True]),
                           visibility_button("OCM", [True, False]),
                           visibility_button("OSM", [False, True])])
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
                             colorscale=[[0, "#111A2B"], [1, COLORS["bad"]]],
                             hovertemplate="%{x}<br>Missing: %{z}<extra></extra>"))
    fig.add_trace(go.Heatmap(z=right.to_numpy(dtype=int), x=[f"OSM · {c}" for c in right.columns],
                             y=list(range(len(right))), xgap=1, showscale=False, name="OSM",
                             colorscale=[[0, "#111A2B"], [1, COLORS["bad"]]],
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
    log["rows_affected"] = pd.to_numeric(log["rows_affected"], errors="coerce").fillna(0)
    log["label"] = log["source"].astype(str) + " · " + log["cleaning_step"].astype(str)
    removed = log[log["action"].astype(str).str.contains("removed", case=False)].nlargest(12, "rows_affected")
    modified = log[~log["action"].astype(str).str.contains("removed", case=False)].nlargest(12, "rows_affected")
    all_rows = log.nlargest(14, "rows_affected")
    fig = go.Figure()
    for label, frame, color, visible in [("All actions", all_rows, COLORS["combined"], True),
                                         ("Rows removed", removed, COLORS["bad"], False),
                                         ("Values modified", modified, COLORS["warning"], False)]:
        fig.add_trace(go.Bar(y=frame["label"], x=frame["rows_affected"], orientation="h", name=label,
                             marker_color=color, visible=visible, customdata=frame[["action"]],
                             hovertemplate="%{y}<br>%{x:,} rows<br>%{customdata[0]}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title="Cleaning action")
    fig.update_xaxes(title="Rows affected (records)")
    add_plot_buttons(fig, [visibility_button("All actions", [True, False, False]),
                           visibility_button("Rows removed", [False, True, False]),
                           visibility_button("Values modified", [False, False, True])])
    return finish_figure(fig, "Cleaning operations · records affected", 470)


def make_before_after():
    before = state_before.reindex(state_counts["state"], fill_value=0)
    after = state_after.reindex(state_counts["state"], fill_value=0)
    frame = pd.DataFrame({"state": state_counts["state"], "Before": before.values, "After": after.values})
    frame["total"] = frame["Before"] + frame["After"]
    frame = frame.sort_values("total", ascending=True)
    fig = go.Figure()
    fig.add_bar(y=frame["state"], x=frame["Before"], orientation="h", name="Before",
                marker_color="#52617A", visible=True,
                hovertemplate="<b>%{y}</b><br>Before: %{x:,}<extra></extra>")
    fig.add_bar(y=frame["state"], x=frame["After"], orientation="h", name="After",
                marker_color=COLORS["osm"], visible=True,
                hovertemplate="<b>%{y}</b><br>After: %{x:,}<extra></extra>")
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.12, x=0))
    fig.update_yaxes(autorange="reversed", title="State / UT")
    fig.update_xaxes(title="Station records")
    add_plot_buttons(fig, [visibility_button("Before + after", [True, True]),
                           visibility_button("Before", [True, False]),
                           visibility_button("After", [False, True])])
    return finish_figure(fig, "State totals before and after cleaning · sorted by total", 640)


def make_record_totals():
    labels = ["OCM", "OSM", "Combined"]
    before = [len(ocm_raw), len(osm_raw), len(ocm_raw) + len(osm_raw)]
    after = [len(ocm), len(osm), len(combined)]
    removed = [raw_count - clean_count for raw_count, clean_count in zip(before, after)]
    removed_pct = [count / raw_count * 100 if raw_count else 0
                   for count, raw_count in zip(removed, before)]
    fig = go.Figure()
    fig.add_bar(x=labels, y=before, name="Before", marker_color=COLORS["official"], visible=True,
                text=[f"{n:,}" for n in before], textposition="inside",
                textfont=dict(color="#050811", size=11),
                customdata=[[count, pct] for count, pct in zip(removed, removed_pct)],
                hovertemplate="%{x} before: %{y:,}<br>Net fewer after cleaning: %{customdata[0]:,}"
                              " (%{customdata[1]:.1f}%)<extra></extra>")
    fig.add_bar(x=labels, y=after, name="After", marker_color=COLORS["combined"], visible=True,
                text=[f"{n:,}" for n in after], textposition="inside",
                textfont=dict(color="#050811", size=11),
                customdata=[[count, pct] for count, pct in zip(removed, removed_pct)],
                hovertemplate="%{x} after: %{y:,}<br>Net fewer after cleaning: %{customdata[0]:,}"
                              " (%{customdata[1]:.1f}%)<extra></extra>")
    for label, old_count, new_count, count, pct in zip(labels, before, after, removed, removed_pct):
        top = max(old_count, new_count)
        text = f"−{count:,} ({pct:.1f}%)"
        fig.add_annotation(x=label, y=top * 1.12, text=text, showarrow=False,
                           font=dict(color=COLORS["accent"] if count == max(removed) else COLORS["muted"], size=12 if count == max(removed) else 10), yshift=7)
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
    for metric in ["Share", "Stations"]:
        for level, color in zip(LEVELS, LEVEL_COLORS):
            counts = level_counts.loc[level]
            values = counts / level_counts.sum() * 100 if metric == "Share" else counts
            fig.add_bar(x=level_counts.columns, y=values, name=level, legendgroup=level,
                        visible=(metric == "Share"), marker_color=color, customdata=counts.values,
                        text=[f"{v:.0f}%" if metric == "Share" and v >= 4 else (f"{v:,.0f}" if metric == "Stations" else "")
                              for v in values], textposition="inside",
                        hovertemplate="<b>%{x}</b><br>" + level + ": %{customdata:,.0f} stations · %{y:.1f}<extra></extra>")
    fig.update_layout(barmode="stack", yaxis=dict(range=[0, 100], ticksuffix="%", title="Share of stations"),
                      legend=dict(orientation="h", y=-0.22, x=0))
    add_plot_buttons(fig, [
        dict(label="Share %", method="update",
             args=[{"visible": [True] * 4 + [False] * 4},
                   {"yaxis.range": [0, 100], "yaxis.ticksuffix": "%", "yaxis.title.text": "Share of stations"}]),
        dict(label="Station counts", method="update",
             args=[{"visible": [False] * 4 + [True] * 4},
                   {"yaxis.autorange": True, "yaxis.ticksuffix": "", "yaxis.title.text": "Station count"}]),
    ])
    return finish_figure(fig, "Charger level from rated power", 430)


def make_power_box():
    fig = go.Figure()
    for label, frame, color in [("OCM", ocm, COLORS["ocm"]), ("OSM", osm, COLORS["osm"])]:
        vals = frame["power_kw"].dropna()
        fig.add_trace(go.Box(y=vals, name=f"{label} · n={len(vals):,}", boxpoints="outliers",
                             marker=dict(color=color, outliercolor=COLORS["bad"]), line_color=color, fillcolor=color, opacity=0.45))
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
state_ranking_initial = make_state_ranking()
state_gap_initial = make_state_gap()

OVERVIEW = page_wrap("Overview", "A clear view of station coverage, source balance, and where points are located.", [
    kpi("OCM stations", f"{len(ocm):,}", "Cleaned station records", COLORS["ocm"]),
    kpi("OSM stations", f"{len(osm):,}", "Cleaned station records", COLORS["osm"]),
    kpi("Combined stations", f"{len(combined):,}", "Merged and de-duplicated", COLORS["combined"]),
    kpi("Official stations", f"{official_station_total:,}", "PIB state totals", COLORS["official"]),
    kpi("Within 100 m", f"{matched_osm:,}", f"OSM stations near OCM · ≈ {matched_ocm:,} OCM sites", COLORS["accent"]),
    card("Source counts by state", "Top 12 states by combined count; use the chart buttons to compare sources.",
         "overview-source-counts", source_counts_initial, 430, wide=True),
    card("Station locations", "Use the local buttons to show OCM, OSM, or both.",
         "overview-station-map", station_map_initial, 560, wide=True),
    card("State distribution", "Tile size is combined stations; color shows share of official stations found.",
         "overview-treemap", make_treemap(), 500, wide=True),
    html.Div(f"Overall combined coverage is {coverage_overall:.1f}% of the official PIB total across {state_coverage_count} states/UTs."
             f" {zero_state_count} states/UTs have no combined records.",
             style={**WIDE_CARD_STYLE, "color": COLORS["ink"]}),
])

GEOGRAPHY = page_wrap("Geographical Analysis", "Compare state-level coverage with the distribution and density of station points.", [
    card("State station totals", "Buttons select Total (OCM + OSM), OCM, OSM, or Official. Color intensity uses one shared log scale; hover for exact counts.",
         "geo-state-map", state_map_initial, 610, wide=True),
    card("State ranking", "Switch sources to compare rankings; the top 10 and bottom 10 states are separated by a gap.",
         "geo-state-ranking", state_ranking_initial, 520),
    card("Coverage by source", "Buttons select OCM, OSM, or Total; PIB official totals are the denominator for every percentage.",
         "geo-coverage", make_coverage_figure(), 560),
    card("Station density", "Switch between OCM, OSM, and combined point-density hotspots, or choose Official · estimated grid to view PIB state totals allocated evenly across grid cells within each state (an estimate, not station coordinates).", "geo-density", make_density_map(), 560),
])

COMPARISON = page_wrap("OCM vs OSM Comparison", "Spatial matching uses each OSM station's nearest OCM station and a 100 m radius.", [
    card("Spatial overlap", "The circles summarize nearest-neighbour matches; circle size is illustrative.",
         "compare-overlap", make_overlap(), 400),
    card("Distance to the nearest OCM station", "Colors split points inside and outside the 100 m match radius.",
         "compare-distance", make_distance_histogram(), 430),
    card("Distance reference curve", "Share of OSM stations within several distance thresholds.",
         "compare-ecdf", make_distance_ecdf(), 430),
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
    card("Missing values by field", "The 12 fields with the most missing values in each raw source.",
         "quality-missing", make_missing_chart(), 590, wide=True),
    card("Raw missingness pattern", "Sampled rows; red marks a missing field. Hover for source and field.",
         "quality-heatmap", make_missing_heatmap(), 500, wide=True),
    card("Cleaning log", "Largest logged actions by number of affected records.",
         "quality-cleaning-log", make_cleaning_log(), 480),
    card("Before and after by state", "Sorted by combined record count; raw rows with no resolved state appear as Unmapped.",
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
    card("Power levels by source", "Level 1 ≤ 3.7 · Level 2 AC > 3.7–22 · DC fast > 22. OSM numeric capacity values are used as the power input; blanks and non-numeric values remain missing.",
         "infra-power-levels", make_power_levels(), 450, wide=True),
    card("Power ratings", "OCM uses cleaned connection power; OSM uses capacity converted to numeric as requested, without filling missing values.",
         "infra-power-ratings", make_power_box(), 430),
    card("Power completeness", "Missing OSM capacity values remain unrecorded; no values are imputed.",
         "infra-power-completeness", complete_power_fig, 430),
])

TAB_ACCENT = COLORS["ocm"]
TAB_STYLE = {
    "backgroundColor": COLORS["background"],
    "color": COLORS["muted"],
    "border": "none",
    "borderBottom": "2px solid transparent",
    "padding": "12px 18px",
    "marginRight": "6px",
    "borderRadius": "10px 10px 0 0",
    "fontSize": "14px",
    "fontWeight": 600,
    "width": "auto",
    "flex": "0 0 auto",
    "cursor": "pointer",
}
TAB_SELECTED_STYLE = {
    **TAB_STYLE,
    "color": COLORS["ink"],
    "borderBottom": f"2px solid {TAB_ACCENT}",
    "boxShadow": "0 7px 16px -12px rgba(57, 198, 255, 0.9)",
}

APP_TABS = dcc.Tabs(
    id="dashboard-tabs", value="overview",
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

app = Dash(__name__, title=PROJECT["title"])
app.index_string = """
<!DOCTYPE html>
<html>
  <head>
    {%metas%}
    <title>{%title%}</title>
    {%favicon%}
    {%css%}
    <style>
      html, body {
        margin: 0;
        min-height: 100%;
        background: #050811;
      }
      body { overflow-x: hidden; }
      .nav-tab, .nav-tab--selected, .neon-button, .kpi-card {
        position: relative !important;
        transition: transform 240ms cubic-bezier(.2,.8,.2,1), filter 240ms ease,
                    box-shadow 240ms ease !important;
        transform-origin: center center !important;
      }
      .nav-tab:hover, .nav-tab--selected:hover, .neon-button:hover {
        z-index: 5 !important;
        transform: scale(1.07) !important;
        filter: brightness(1.18) !important;
        box-shadow: 0 0 22px rgba(57, 198, 255, 0.42) !important;
      }
      .nav-tab--selected {
        transform: scale(1.025) !important;
        animation: activeTabGlow 1.5s ease-in-out infinite alternate !important;
      }
      .kpi-card:hover {
        z-index: 5 !important;
        transform: translateY(-6px) !important;
        filter: brightness(1.12) !important;
        box-shadow: 0 0 5px var(--kpi-accent), 0 14px 28px rgba(0,0,0,0.42) !important;
      }
      @keyframes activeTabGlow {
        from { filter: brightness(1); }
        to { filter: brightness(1.2); }
      }
      @media (prefers-reduced-motion: reduce) {
        .nav-tab, .nav-tab--selected, .neon-button, .kpi-card { transition: none !important; animation: none !important; transform: none !important; }
      }
    </style>
  </head>
  <body>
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
    html.Div([
        html.Div([
            html.Div([
                html.H1(PROJECT["title"], style={"fontSize": "21px", "margin": 0, "color": COLORS["ink"]}),
                html.P(PROJECT["subtitle"], style={"fontSize": "12px", "margin": "4px 0 0", "color": COLORS["muted"]}),
            ]),
        ], style={"display": "flex", "gap": "12px", "alignItems": "center"}),
    ], style={"display": "flex", "flexWrap": "wrap", "justifyContent": "space-between", "alignItems": "center",
              "gap": "16px", "padding": "15px 22px", "margin": "-20px -20px 22px",
              "backgroundColor": COLORS["background"], "borderBottom": f"1px solid {COLORS['line']}",
              "boxShadow": "0 0 18px rgba(57,198,255,0.08), 0 8px 30px rgba(0,0,0,0.38)"}),
    APP_TABS,
    html.Div("Sources: OpenChargeMap, OpenStreetMap, and PIB official state totals · charger levels use station power in kW.",
             style={"fontSize": "11px", "marginTop": "24px", "padding": "15px 4px",
                    "color": COLORS["muted"], "borderTop": f"1px solid {COLORS['line']}"}),
], style={"minHeight": "100vh", "padding": "20px", "backgroundColor": COLORS["background"], "border": "0",
          "color": COLORS["ink"], "fontFamily": "Arial, system-ui, sans-serif"})

print("Dashboard ready. Each chart has its own local buttons.")


@app.callback(
    Output({"type": "chart-graph", "graph": MATCH}, "figure"),
    Output({"type": "chart-button", "graph": MATCH, "index": ALL}, "style"),
    Input({"type": "chart-button", "graph": MATCH, "index": ALL}, "n_clicks"),
    State({"type": "chart-graph", "graph": MATCH}, "figure"),
    prevent_initial_call=True,
)
def update_chart_controls(n_clicks, figure):
    triggered = ctx.triggered_id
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

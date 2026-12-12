"""Shared dashboard helpers: data loading (cached), a consistent Plotly theme and colour mapping.

Colour rules: every entity (model, segment, category) keeps the same colour on every page and under
every filter; categorical slots are assigned in a fixed order; one y-axis per chart.
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import plotly.io as pio  # noqa: E402
import streamlit as st  # noqa: E402

from src.utils import load_config  # noqa: E402

# Two selected themes (not an automatic flip). Each mode's categorical slots are that mode's steps of the same
# eight hues, validated (lightness band, chroma, CVD and normal-vision separation, contrast) against that mode's
# chart surface with the dataviz validator. Light-mode contrast WARNs on four slots are relieved by legends,
# hover labels and table views.
_THEMES: dict[str, dict] = {
    "dark": dict(
        SURFACE="#141b2d", PLANE="#0a0f1e", TEXT="#e6e9f2", TEXT_2="#94a3b8",
        GRID="rgba(148,163,184,0.12)", AXIS="rgba(148,163,184,0.25)",
        ACCENT="#22d3ee",            # UI chrome only (glow, active states) - never a data series colour
        GOLD="#f5b841",              # UI highlight only (map pins)
        SERIES=["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
        NEUTRAL="#7c8799",
        # sequential on dark: near-zero recedes into the dark surface, magnitude gets lighter
        SEQUENTIAL=["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"],
        DIVERGING=[[0, "#eb6263"], [0.5, "#383838"], [1, "#338ced"]],
        GOOD="#0aac23", BAD="#eb6263", WARN="#fbb315",   # status: always paired with an icon + text
        TOOLTIP_BG="#0f172a", LAND="#1a2338", BORDERS="#2a3654", PIN_RING="rgba(255,236,190,0.9)",
        CARD_BG="linear-gradient(160deg, rgba(30,41,66,0.72), rgba(20,27,45,0.78))",
        CARD_BORDER="rgba(148,163,184,0.14)", SHADOW="0 10px 30px -12px rgba(0,0,0,0.55)",
        HEADER_BG="rgba(10,15,30,0.72)", SOFT_BG="rgba(20,27,45,0.7)",
        TITLE_GRAD="linear-gradient(90deg, #ffffff 0%, #cfe8ff 60%, #9fe7f5 100%)",
        BG_TINT=(0.10, 0.07, 0.07), PLOTLY_BASE="plotly_dark",
    ),
    "light": dict(
        SURFACE="#ffffff", PLANE="#f3f6fb", TEXT="#0f172a", TEXT_2="#526077",
        GRID="rgba(15,23,42,0.08)", AXIS="rgba(15,23,42,0.22)",
        ACCENT="#0891b2", GOLD="#d97706",
        SERIES=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
        NEUTRAL="#8a94a6",
        # sequential on light: near-zero recedes into the white surface, magnitude gets darker
        SEQUENTIAL=["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
        DIVERGING=[[0, "#ec4647"], [0.5, "#efefef"], [1, "#257de0"]],
        GOOD="#008a17", BAD="#dc3c3d", WARN="#b45309",   # darker steps so status text stays legible on white
        TOOLTIP_BG="#ffffff", LAND="#e4e9f1", BORDERS="#c5cfdd", PIN_RING="rgba(255,255,255,0.95)",
        CARD_BG="linear-gradient(160deg, rgba(255,255,255,0.97), rgba(249,251,255,0.94))",
        CARD_BORDER="rgba(15,23,42,0.09)",
        SHADOW="0 1px 2px rgba(15,23,42,0.05), 0 12px 28px -18px rgba(15,23,42,0.28)",
        HEADER_BG="rgba(243,246,251,0.82)", SOFT_BG="rgba(255,255,255,0.85)",
        TITLE_GRAD="linear-gradient(90deg, #0f172a 0%, #1e3a8a 55%, #0e7490 100%)",
        BG_TINT=(0.09, 0.08, 0.06), PLOTLY_BASE="plotly_white",
    ),
}

MODEL_ORDER = ["naive", "historical_average", "seasonal_naive", "ets", "ridge", "random_forest",
               "xgboost_lags_only", "xgboost"]
MODEL_LABELS = {"naive": "Naive", "historical_average": "Historical average", "seasonal_naive": "Seasonal naive",
                "ets": "ETS (damped trend)", "ridge": "Ridge", "random_forest": "Random forest",
                "xgboost_lags_only": "XGBoost (lags only)", "xgboost": "XGBoost (full features)",
                "perfect_foresight": "Perfect foresight (bound)"}
CATEGORY_ORDER = ["Christmas & Seasonal", "Bags & Storage", "Kitchen & Dining", "Candles & Lighting", "Home Decor",
                  "Stationery & Gifts", "Garden & Outdoor", "Toys & Kids"]
SEGMENT_BASE_ORDER = ["Champions", "Loyal Customers", "New / Promising", "At Risk", "Needs Attention",
                      "Hibernating / Lost"]
PAGE_PATHS = ["/", "/sales", "/forecasting", "/customers", "/inventory", "/insights", "/models", "/explorer"]


def theme_mode() -> str:
    """'light' or 'dark' for this browser session. Order: ?theme= (set by the header toggle), the session's last
    choice, Streamlit's active theme, dark."""
    try:
        qp = st.query_params.get("theme")
        if qp in ("light", "dark"):
            st.session_state["ri_theme"] = qp
            return qp
        if st.session_state.get("ri_theme") in ("light", "dark"):
            return st.session_state["ri_theme"]
        t = st.context.theme.type
        return t if t in ("light", "dark") else "dark"
    except Exception:          # outside a Streamlit run (tests, scripts)
        return "dark"


def palette(mode: str | None = None) -> dict:
    p = dict(_THEMES[mode or theme_mode()])
    s = p["SERIES"]
    p["MODEL_COLORS"] = {m: s[i] for i, m in enumerate(MODEL_ORDER)} | {"perfect_foresight": p["NEUTRAL"],
                                                                      "actual": p["TEXT"]}
    p["CATEGORY_COLORS"] = {c: s[i] for i, c in enumerate(CATEGORY_ORDER)} | {"Other": p["NEUTRAL"]}
    return p


def __getattr__(name: str):
    """`from app.utils import SERIES, TEXT, ...` resolves to the current session's theme. Views are re-executed on
    every rerun, so each run picks up that session's palette without any global state being changed."""
    if name in _THEMES["dark"] or name in ("MODEL_COLORS", "CATEGORY_COLORS"):
        return palette()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def segment_color(name: str) -> str:
    p = palette()
    base = name.split(" (")[0]
    return p["SERIES"][SEGMENT_BASE_ORDER.index(base)] if base in SEGMENT_BASE_ORDER else p["NEUTRAL"]


def segment_colors(names) -> dict[str, str]:
    """Same base segment -> same hue; '(high)/(low)' variants differ by opacity via the caller if needed."""
    return {n: segment_color(n) for n in names}


def _template(mode: str) -> go.layout.Template:
    p = palette(mode)
    return go.layout.Template(
        layout=dict(
            font=dict(family="Inter, Segoe UI, system-ui, sans-serif", size=12.5, color=p["TEXT"]),
            title=dict(font=dict(size=14.5, color=p["TEXT"]), x=0, xanchor="left", pad=dict(l=4)),
            colorway=p["SERIES"],
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(showgrid=False, linecolor=p["AXIS"], ticks="outside", tickcolor=p["AXIS"],
                       tickfont=dict(color=p["TEXT_2"]), title=dict(font=dict(color=p["TEXT_2"])), zeroline=False),
            yaxis=dict(gridcolor=p["GRID"], zeroline=False, linecolor="rgba(0,0,0,0)",
                       tickfont=dict(color=p["TEXT_2"]), title=dict(font=dict(color=p["TEXT_2"]))),
            legend=dict(orientation="h", yanchor="top", y=-0.15, xanchor="left", x=0, title_text="",
                        font=dict(color=p["TEXT_2"]), bgcolor="rgba(0,0,0,0)"),
            hoverlabel=dict(bgcolor=p["TOOLTIP_BG"], font=dict(size=12, color=p["TEXT"]),
                            bordercolor=rgba(p["ACCENT"], 0.5)),
            coloraxis=dict(colorbar=dict(tickfont=dict(color=p["TEXT_2"]), outlinewidth=0)),
            geo=dict(bgcolor="rgba(0,0,0,0)", landcolor=p["LAND"], showland=True, showcountries=True,
                     countrycolor=p["BORDERS"], showcoastlines=False, showframe=False, showocean=False,
                     lakecolor="rgba(0,0,0,0)", projection_type="natural earth"),
            margin=dict(l=10, r=10, t=44, b=10),
            bargap=0.28,
        ),
        data=dict(scatter=[go.Scatter(line=dict(width=2), marker=dict(size=8))],
                  bar=[go.Bar(marker=dict(line=dict(width=2, color=p["SURFACE"])))],  # 2px surface gap
                  heatmap=[go.Heatmap(colorbar=dict(tickfont=dict(color=p["TEXT_2"]), outlinewidth=0))],
                  choropleth=[go.Choropleth(colorbar=dict(tickfont=dict(color=p["TEXT_2"]), outlinewidth=0),
                                            marker=dict(line=dict(color=p["SURFACE"], width=0.6)))]),
    )


for _m in _THEMES:
    pio.templates[f"retail_{_m}"] = _template(_m)
pio.templates.default = "plotly_dark+retail_dark"


def _install_chart_theming() -> None:
    """Give every st.plotly_chart figure the current session's template at render time (the template is a layout
    property, so swapping it after the figure is built restyles axes, grid, fonts, hover and bar gaps)."""
    if getattr(st.plotly_chart, "_ri_themed", False):
        return
    original = st.plotly_chart

    def themed(figure_or_data, *args, **kwargs):
        mode = theme_mode()
        if isinstance(figure_or_data, go.Figure):
            figure_or_data.update_layout(template=f"{_THEMES[mode]['PLOTLY_BASE']}+retail_{mode}")
        return original(figure_or_data, *args, **kwargs)

    themed._ri_themed = True
    st.plotly_chart = themed


@st.cache_resource
def config() -> dict:
    return load_config()


def processed_path(name: str) -> Path:
    return Path(config()["paths"]["processed_dir"]) / f"{name}.parquet"


@st.cache_data(show_spinner=False)
def load(name: str) -> pd.DataFrame:
    path = processed_path(name)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


@st.cache_data(show_spinner=False)
def metrics() -> dict:
    p = Path(config()["paths"]["reports_dir"]) / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else {}


@st.cache_data(show_spinner=False)
def query(name: str) -> pd.DataFrame:
    """A named SQL query from sql/, cached: every click reruns the page, the database should not be re-scanned."""
    from src.data_processing.database import run_query
    return run_query(config()["paths"]["database"], name)


def first_customdata(point: dict):
    """First custom_data value of a selected point. Plotly sends a list for SVG traces but a dict ({"0": v})
    for WebGL traces, so accept both."""
    cd = point.get("customdata")
    if isinstance(cd, (list, tuple)):
        return cd[0] if cd else None
    if isinstance(cd, dict):
        return cd.get("0", next(iter(cd.values()), None))
    return cd


def require(*names: str) -> bool:
    """Show a helpful message instead of a stack trace when the pipeline has not been run."""
    missing = [n for n in names if not processed_path(n).exists()]
    if missing:
        st.warning("Pipeline outputs not found: " + ", ".join(missing) +
                   ".  Run `python -m src.pipeline` from the project root, then refresh.")
        return False
    return True


def data_source_badge() -> None:
    src = metrics().get("data", {}).get("source")
    if src == "synthetic":
        st.sidebar.info("Running on **synthetic data** with the UCI schema. Run "
                        "`python scripts/download_data.py` and re-run the pipeline for the real dataset.")
    elif src:
        st.sidebar.success("Data: UCI Online Retail II")


# Dataset country names -> ISO-3 codes for maps. Not mappable: Channel Islands, European Community, West Indies,
# Unspecified (they stay in tables, and the map caption lists them).
COUNTRY_ISO3 = {
    "United Kingdom": "GBR", "EIRE": "IRL", "Netherlands": "NLD", "Germany": "DEU", "France": "FRA",
    "Australia": "AUS", "Spain": "ESP", "Switzerland": "CHE", "Sweden": "SWE", "Belgium": "BEL", "Portugal": "PRT",
    "Norway": "NOR", "Denmark": "DNK", "Japan": "JPN", "Italy": "ITA", "Finland": "FIN", "Cyprus": "CYP",
    "Austria": "AUT", "Greece": "GRC", "Hong Kong": "HKG", "Singapore": "SGP", "Israel": "ISR",
    "United Arab Emirates": "ARE", "Poland": "POL", "USA": "USA", "Iceland": "ISL", "Lithuania": "LTU",
    "Malta": "MLT", "Canada": "CAN", "RSA": "ZAF", "Bahrain": "BHR", "Thailand": "THA", "Lebanon": "LBN",
    "Brazil": "BRA", "Korea": "KOR", "Czech Republic": "CZE", "Bermuda": "BMU", "Saudi Arabia": "SAU",
    "Nigeria": "NGA",
}
COUNTRY_DISPLAY = {"EIRE": "Ireland", "RSA": "South Africa", "USA": "United States", "Korea": "South Korea"}


@st.cache_resource(show_spinner="Loading transactions...")
def _sales() -> pd.DataFrame:
    path = processed_path("sales")
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def product_names() -> dict[str, str]:
    """stock_code -> description."""
    p = load("products")
    return dict(zip(p["stock_code"], p["description"])) if not p.empty else {}


@st.cache_resource(show_spinner="Indexing transactions...")
def sales_by_product() -> dict[str, pd.DataFrame]:
    """Per-product slices of the sales table, so explorer lookups are instant instead of scanning 1M rows.
    cache_resource: one shared object, not a copy per rerun (treat the frames as read-only)."""
    s = _sales()
    return {code: g for code, g in s.groupby("stock_code", sort=False)} if not s.empty else {}


@st.cache_resource(show_spinner="Indexing transactions...")
def sales_by_customer() -> dict[int, pd.DataFrame]:
    s = _sales()
    if s.empty:
        return {}
    s = s[s["customer_id"].notna()]
    return {int(c): g for c, g in s.groupby("customer_id", sort=False)}


def money(x: float) -> str:
    return f"£{x:,.0f}"


def compact(x: float, prefix: str = "") -> str:
    """18919753 -> '18.9M' so KPI tiles never truncate."""
    for div, unit in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if abs(x) >= div:
            return f"{prefix}{x / div:.1f}{unit}"
    return f"{prefix}{x:,.0f}"


def pct(x: float, digits: int = 1) -> str:
    return f"{x:.{digits}%}"


# =================================================================================================
# Visual layer: glass cards, page header, animated KPI cards, insight cards
# =================================================================================================
ICONS = {  # stroke icons (Lucide, ISC licence), 24x24 viewBox
    "trend": '<polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/><polyline points="16 7 22 7 22 13"/>',
    "cart": '<circle cx="8" cy="21" r="1"/><circle cx="19" cy="21" r="1"/>'
            '<path d="M2.05 2.05h2l2.66 12.42a2 2 0 0 0 2 1.58h9.78a2 2 0 0 0 1.95-1.57l1.65-7.43H5.12"/>',
    "receipt": '<path d="M4 2v20l2-1 2 1 2-1 2 1 2-1 2 1 2-1 2 1V2l-2 1-2-1-2 1-2-1-2 1-2-1-2 1Z"/>'
               '<path d="M16 8h-6a2 2 0 1 0 0 4h4a2 2 0 1 1 0 4H8"/><path d="M12 17.5v-11"/>',
    "users": '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/>'
             '<path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
    "repeat": '<path d="m17 2 4 4-4 4"/><path d="M3 11v-1a4 4 0 0 1 4-4h14"/><path d="m7 22-4-4 4-4"/>'
              '<path d="M21 13v1a4 4 0 0 1-4 4H3"/>',
    "package": '<path d="m7.5 4.27 9 5.15"/><path d="M21 8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8'
               'a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16Z"/><path d="m3.3 7 8.7 5 8.7-5"/>'
               '<path d="M12 22V12"/>',
    "bulb": '<path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5'
            ' 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "globe": '<circle cx="12" cy="12" r="10"/><path d="M12 2a14.5 14.5 0 0 0 0 20 14.5 14.5 0 0 0 0-20"/>'
             '<path d="M2 12h20"/>',
    "alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/>'
             '<path d="M12 9v4"/><path d="M12 17h.01"/>',
    "calendar": '<rect width="18" height="18" x="3" y="4" rx="2"/><path d="M16 2v4"/><path d="M8 2v4"/>'
                '<path d="M3 10h18"/>',
    "link": '<path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/>'
            '<path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
    "shield": '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2'
              ' 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/>',
}


def _svg_img(svg: str, w: int, h: int, style: str = "") -> str:
    """Inline SVG as an <img> data URI: survives st.html's sanitizer, which strips raw <svg>."""
    b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f'<img src="data:image/svg+xml;base64,{b64}" width="{w}" height="{h}" alt="" style="{style}">'


def icon_svg(name: str, color: str | None = None, size: int = 18) -> str:
    color = color or palette()["ACCENT"]
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none"'
           f' stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
           f'{ICONS.get(name, ICONS["target"])}</svg>')
    return _svg_img(svg, size, size, "display:inline-block;vertical-align:middle;flex:none")


def _css(p: dict) -> str:
    t1, t2, t3 = p["BG_TINT"]
    acc = p["ACCENT"]
    return f"""
<style>
.stApp {{
  background:
    radial-gradient(1100px 520px at 8% -8%, {rgba(acc, t1)}, transparent 60%),
    radial-gradient(900px 480px at 100% 0%, {rgba(p["GOLD"], t2)}, transparent 60%),
    radial-gradient(800px 600px at 50% 120%, {rgba(p["SERIES"][6], t3)}, transparent 60%),
    {p["PLANE"]};
}}
[data-testid="stHeader"] {{ background: {p["HEADER_BG"]}; backdrop-filter: blur(14px);
  border-bottom: 1px solid {p["CARD_BORDER"]}; }}
.block-container {{ padding-top: 4.2rem; padding-bottom: 3rem; max-width: 1480px; }}
h1, h2, h3, h4 {{ letter-spacing: -0.01em; }}
h3 {{ font-size: 1.15rem !important; font-weight: 650 !important; }}

/* card: any container created with key="card_..." and every standalone chart / metric */
[class*="st-key-card"], [data-testid="stPlotlyChart"], [data-testid="stMetric"] {{
  background: {p["CARD_BG"]};
  border: 1px solid {p["CARD_BORDER"]};
  border-radius: 16px;
  box-shadow: 0 0 0 1px {rgba(acc, 0.04)} inset, {p["SHADOW"]};
  backdrop-filter: blur(10px);
  transition: border-color .25s ease, box-shadow .25s ease;
}}
[class*="st-key-card"] {{ padding: 16px 18px 12px 18px; }}
[data-testid="stPlotlyChart"] {{ padding: 6px 8px 2px 8px; }}
[data-testid="stMetric"] {{ padding: 14px 16px; }}
[class*="st-key-card"]:hover, [data-testid="stPlotlyChart"]:hover, [data-testid="stMetric"]:hover {{
  border-color: {rgba(acc, 0.38)};
  box-shadow: 0 0 0 1px {rgba(acc, 0.10)} inset, 0 0 24px -6px {rgba(acc, 0.28)}, {p["SHADOW"]};
}}
[class*="st-key-card"] [data-testid="stPlotlyChart"], [class*="st-key-card"] [data-testid="stMetric"] {{
  background: none; border: none; box-shadow: none; padding: 0; backdrop-filter: none;
}}
[class*="st-key-glow"] {{ border-color: {rgba(acc, 0.45)} !important;
  box-shadow: 0 0 28px -6px {rgba(acc, 0.32)}, 0 0 0 1px {rgba(acc, 0.12)} inset !important; }}
[data-testid="stMetricLabel"] p {{ color: {p["TEXT_2"]}; font-size: .82rem; font-weight: 500; text-transform: none; }}
[data-testid="stMetricValue"] {{ font-weight: 700; letter-spacing: -0.02em; }}

/* tabs as pills */
.stTabs [data-baseweb="tab-list"] {{ gap: 6px; background: {p["SOFT_BG"]}; padding: 5px; border-radius: 12px;
  border: 1px solid {p["CARD_BORDER"]}; width: fit-content; max-width: 100%; overflow-x: auto; }}
.stTabs [data-baseweb="tab"] {{ height: 34px; padding: 0 16px; border-radius: 9px; color: {p["TEXT_2"]};
  white-space: nowrap; }}
.stTabs [aria-selected="true"] {{ background: {rgba(acc, 0.14)}; color: {p["TEXT"]} !important; }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none; }}

[data-testid="stDataFrame"], [data-testid="stExpander"] details {{ border-radius: 14px; }}
[data-testid="stExpander"] details {{ background: {p["SOFT_BG"]}; border: 1px solid {p["CARD_BORDER"]}; }}
[data-testid="stSidebar"] {{ border-right: 1px solid {p["CARD_BORDER"]}; }}
.stAlert {{ border-radius: 14px; }}

/* page header */
.ri-head {{ display:flex; align-items:flex-end; justify-content:space-between; gap:16px; flex-wrap:wrap;
  margin: 0 0 18px 0; font-family: Inter, 'Segoe UI', system-ui, sans-serif; }}
.ri-eyebrow {{ color:{acc}; font-size:.74rem; font-weight:700; letter-spacing:.16em; text-transform:uppercase; }}
.ri-title {{ font-size:clamp(1.45rem, 1.1rem + 1.6vw, 2.05rem); font-weight:800; letter-spacing:-.025em;
  line-height:1.15; margin:.15rem 0; background: {p["TITLE_GRAD"]}; -webkit-background-clip:text;
  background-clip:text; color:transparent; }}
.ri-sub {{ color:{p["TEXT_2"]}; font-size:.93rem; }}
.ri-chips {{ display:flex; gap:8px; flex-wrap:wrap; align-items:center; }}
.ri-chip {{ display:inline-flex; align-items:center; gap:7px; padding:6px 12px; border-radius:999px; font-size:.78rem;
  color:{p["TEXT"]}; background:{p["SOFT_BG"]}; border:1px solid {p["CARD_BORDER"]}; white-space:nowrap; }}
.ri-theme-btn {{ cursor:pointer; font: inherit; font-size:.78rem; font-weight:600; color:{p["TEXT"]};
  border-color:{rgba(acc, 0.45)}; background:{rgba(acc, 0.10)}; transition: all .2s ease; }}
.ri-theme-btn:hover {{ background:{rgba(acc, 0.20)}; box-shadow: 0 0 16px -4px {rgba(acc, 0.5)}; }}
.ri-theme-btn:focus-visible {{ outline: 2px solid {acc}; outline-offset: 2px; }}
.ri-dot {{ width:7px; height:7px; border-radius:50%; background:{p["GOOD"]}; animation: ri-pulse 2.2s infinite; }}
@keyframes ri-pulse {{ 0% {{ box-shadow:0 0 0 0 {rgba(p["GOOD"], .55)}; }} 70% {{ box-shadow:0 0 0 7px {rgba(p["GOOD"], 0)}; }}
  100% {{ box-shadow:0 0 0 0 {rgba(p["GOOD"], 0)}; }} }}

/* section label inside cards */
.ri-label {{ display:flex; align-items:center; gap:8px; color:{p["TEXT"]}; font-size:.8rem; font-weight:700;
  letter-spacing:.09em; text-transform:uppercase; margin-bottom:6px; flex-wrap:wrap; }}
.ri-label span {{ color:{p["TEXT_2"]}; font-weight:500; letter-spacing:0; text-transform:none; margin-left:auto;
  font-size:.78rem; }}

/* insight cards */
.ri-insight {{ position:relative; height:100%; padding:16px 18px; border-radius:16px;
  background: {p["CARD_BG"]}; border:1px solid {p["CARD_BORDER"]}; box-shadow: {p["SHADOW"]}; overflow:hidden; }}
.ri-insight:before {{ content:""; position:absolute; left:0; top:0; bottom:0; width:3px; background:var(--c); }}
.ri-insight .tag {{ display:flex; align-items:center; gap:8px; font-size:.72rem; font-weight:700; letter-spacing:.12em;
  text-transform:uppercase; color:{p["TEXT_2"]}; }}
.ri-insight .big {{ font-size:1.65rem; font-weight:800; letter-spacing:-.02em; color:{p["TEXT"]}; margin:8px 0 2px; }}
.ri-insight .head {{ font-weight:650; color:{p["TEXT"]}; font-size:.98rem; margin:6px 0 4px; }}
.ri-insight .body {{ color:{p["TEXT_2"]}; font-size:.86rem; line-height:1.5; }}

/* responsive: phones and small tablets */
[data-testid="stButtonGroup"] > div {{ flex-wrap: wrap; row-gap: 6px; }}
@media (max-width: 900px) {{
  .block-container {{ padding-left: 1.1rem; padding-right: 1.1rem; }}
  .ri-head {{ align-items:flex-start; }}
}}
@media (max-width: 640px) {{
  .block-container {{ padding-top: 3.6rem; padding-left: .75rem; padding-right: .75rem; }}
  [class*="st-key-card"] {{ padding: 12px 12px 8px 12px; border-radius: 14px; }}
  [data-testid="stPlotlyChart"] {{ padding: 4px 2px 0 2px; }}
  .ri-sub {{ font-size:.86rem; }}
  .ri-chip {{ padding:5px 10px; font-size:.74rem; }}
  .ri-insight {{ padding:14px; }}
  .ri-insight .big {{ font-size:1.4rem; }}
  .stTabs [data-baseweb="tab"] {{ padding: 0 11px; }}
  /* a row made only of stat tiles: two per line instead of one */
  [data-testid="stHorizontalBlock"]:not(:has(> [data-testid="stColumn"]:not(:has([data-testid="stMetric"])))) {{
    flex-wrap: wrap !important; gap: 10px !important; }}
  [data-testid="stHorizontalBlock"]:not(:has(> [data-testid="stColumn"]:not(:has([data-testid="stMetric"])))) > [data-testid="stColumn"] {{
    flex: 1 1 calc(50% - 10px) !important; min-width: calc(50% - 10px) !important; width: calc(50% - 10px) !important; }}
  [data-testid="stMetric"] {{ padding: 10px 12px; }}
  [data-testid="stMetricValue"] {{ font-size: 1.35rem !important; }}
}}
</style>
"""


def apply_theme() -> None:
    """Per-run: CSS for this session's theme, and per-session Plotly templates."""
    _install_chart_theming()
    st.markdown(_css(palette()), unsafe_allow_html=True)


def card(key: str, glow: bool = False):
    """A glass card container: `with card("sales_trend"): ...`."""
    return st.container(key=f"card_{'glow_' if glow else ''}{key}")


def card_label(text: str, note: str = "", icon: str | None = None) -> None:
    ic = icon_svg(icon, palette()["ACCENT"], 15) if icon else ""
    st.markdown(f'<div class="ri-label">{ic}{text}<span>{note}</span></div>', unsafe_allow_html=True)


_SUN = ('<circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/>'
        '<path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/>'
        '<path d="m19.07 4.93-1.41 1.41"/>')
_MOON = '<path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/>'
ICONS["sun"], ICONS["moon"] = _SUN, _MOON

# The toggle writes Streamlit's own stored theme choice ("Light"/"Dark") so native widgets switch too, and adds
# ?theme= so the server renders charts and cards in the same mode; then reloads. A watcher catches the other way
# round (theme changed from Streamlit's Settings menu, or the OS setting on "System") and re-syncs the page.
_THEME_JS = """
<script>
(function() {
  const PAGES = %(pages)s;
  const KEY = p => "stActiveTheme-" + p + "-v2";
  const prefix = () => {
    let path = location.pathname.replace(/\\/$/, "");
    for (const pg of PAGES) { if (pg !== "/" && path.endsWith(pg)) return path.slice(0, -pg.length); }
    return path;
  };
  const go = mode => {
    const pre = prefix(), val = JSON.stringify(mode === "light" ? "Light" : "Dark");
    new Set([location.pathname, ...PAGES.map(pg => (pre + pg) || "/")]).forEach(p => localStorage.setItem(KEY(p), val));
    sessionStorage.setItem("ri-theme-sync", String(Date.now()));
    const u = new URL(location.href); u.searchParams.set("theme", mode); location.replace(u.toString());
  };
  window.__riThemeGo = go;
  if (window.__riThemeInit) return;
  window.__riThemeInit = true;
  window.__riInitialPath = location.pathname;
  document.addEventListener("click", e => {
    const b = e.target.closest && e.target.closest(".ri-theme-btn");
    if (b) { e.preventDefault(); go(b.dataset.next); }
  });
  const wanted = () => {
    let v = null;
    try { v = JSON.parse(localStorage.getItem(KEY(window.__riInitialPath)) || "null"); } catch (e) {}
    if (v === "Light") return "light";
    if (v === "Dark") return "dark";
    return matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  };
  const check = () => {
    const el = document.querySelector(".ri-head[data-mode]");
    if (!el) return;
    const want = wanted();
    const last = parseInt(sessionStorage.getItem("ri-theme-sync") || "0", 10);
    if (want !== el.dataset.mode && Date.now() - last > 8000) {
      sessionStorage.setItem("ri-theme-sync", String(Date.now()));
      const u = new URL(location.href); u.searchParams.set("theme", want); location.replace(u.toString());
    }
  };
  setInterval(check, 1500);
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", check);
})();
</script>"""


def page_header(eyebrow: str, title: str, subtitle: str = "") -> None:
    p = palette()
    mode = theme_mode()
    m = metrics()
    data = m.get("data", {})
    src = "UCI Online Retail II" if data.get("source", "").startswith("uci") else "Synthetic demo data"
    run = m.get("run_id", "")
    run_txt = f"{run[6:8]}/{run[4:6]}/{run[:4]}" if len(run) >= 8 else "-"
    dr = load("daily_revenue")
    span = (f"{dr['invoice_date'].min():%b %Y} – {dr['invoice_date'].max():%d %b %Y}" if not dr.empty else "")
    nxt = "light" if mode == "dark" else "dark"
    toggle = (f'<button type="button" class="ri-chip ri-theme-btn" data-next="{nxt}" '
              f'aria-label="Switch to {nxt} theme" title="Switch to {nxt} theme">'
              f'{icon_svg("sun" if nxt == "light" else "moon", p["TEXT"], 14)}{nxt.title()} mode</button>')
    chips = (f'<span class="ri-chip"><span class="ri-dot"></span>Validated · {src}</span>'
             f'<span class="ri-chip">{icon_svg("calendar", p["TEXT_2"], 13)}{span}</span>'
             f'<span class="ri-chip">{icon_svg("clock", p["TEXT_2"], 13)}Pipeline run {run_txt}</span>{toggle}')
    st.html(f'<div class="ri-head" data-mode="{mode}"><div><div class="ri-eyebrow">{eyebrow}</div>'
            f'<div class="ri-title">{title}</div><div class="ri-sub">{subtitle}</div></div>'
            f'<div class="ri-chips">{chips}</div></div>' + _THEME_JS % {"pages": json.dumps(PAGE_PATHS)},
            unsafe_allow_javascript=True)


def _spark_svg(values, color: str, uid: str, w: int = 104, h: int = 36) -> str:
    v = [float(x) for x in values if x == x]
    if len(v) < 2:
        return ""
    lo, hi = min(v), max(v)
    rng = (hi - lo) or 1.0
    pts = [(i * (w - 4) / (len(v) - 1) + 2, h - 4 - (y - lo) / rng * (h - 10)) for i, y in enumerate(v)]
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    area = f"2,{h} " + line + f" {w - 2},{h}"
    lx, ly = pts[-1]
    return _svg_img(f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" preserveAspectRatio="none">'
            f'<defs><linearGradient id="sg{uid}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{color}"'
            f' stop-opacity=".35"/><stop offset="1" stop-color="{color}" stop-opacity="0"/></linearGradient></defs>'
            f'<polygon points="{area}" fill="url(#sg{uid})"/>'
            f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"'
            f' stroke-linecap="round"/><circle cx="{lx:.1f}" cy="{ly:.1f}" r="3" fill="{color}"/></svg>', w, h)


def kpi_cards(cards: list[dict], key: str = "kpis") -> None:
    """A row of KPI cards whose numbers count up (replayed only when the values change).

    card keys: label, value (number), fmt ('gbp_compact' | 'gbp' | 'int' | 'pct'), delta (text, optional),
    good (True/False/None for the delta colour), spark (list of numbers), color, icon, note (small text).
    """
    import html as _html
    import json as _json
    p = palette()
    items = []
    for i, c in enumerate(cards):
        color = c.get("color", p["SERIES"][0])
        delta = ""
        if c.get("delta"):
            good = c.get("good")
            col = p["GOOD"] if good else (p["BAD"] if good is False else p["TEXT_2"])
            arrow = "▲" if good else ("▼" if good is False else "•")
            delta = (f'<span class="d" style="color:{col};background:{col}1f">{arrow} {_html.escape(c["delta"])}'
                     f'</span>')
        items.append(
            f'<div class="k" style="--c:{color}"><div class="top"><span class="ic">{icon_svg(c.get("icon", "trend"), color, 17)}'
            f'</span><span class="lb">{_html.escape(c["label"])}</span></div>'
            f'<div class="v" data-v="{c["value"]}" data-f="{c.get("fmt", "int")}">0</div>'
            f'<div class="bot"><div>{delta}<div class="nt">{_html.escape(c.get("note", ""))}</div></div>'
            f'<span class="spark">{_spark_svg(c.get("spark", []), color, f"{key}{i}")}</span></div></div>')
    sig = _json.dumps([c["value"] for c in cards])
    st.html(f"""
<style>
.kgrid-{key} {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 168px), 1fr)); gap:14px; }}
@media (min-width: 1100px) {{ .kgrid-{key} {{ grid-template-columns: repeat({len(cards)}, minmax(0,1fr)); }} }}
@media (max-width: 480px) {{ .kgrid-{key} {{ gap:10px; }} .kgrid-{key} .v {{ font-size:1.45rem !important; }}
  .kgrid-{key} .spark {{ display:none; }} .kgrid-{key} .k {{ padding:12px 12px 8px !important; }} }}
.kgrid-{key} .k {{ position:relative; padding:14px 16px 10px; border-radius:16px; overflow:hidden;
  background: {p["CARD_BG"]};
  border:1px solid {p["CARD_BORDER"]}; font-family:Inter,'Segoe UI',system-ui,sans-serif;
  box-shadow: {p["SHADOW"]}; transition: all .25s ease; }}
.kgrid-{key} .k:hover {{ border-color: color-mix(in srgb, var(--c) 60%, transparent);
  box-shadow: 0 0 26px -8px var(--c); transform: translateY(-1px); }}
.kgrid-{key} .k:after {{ content:""; position:absolute; inset:auto -40% -60% auto; width:140px; height:140px;
  background: radial-gradient(circle, color-mix(in srgb, var(--c) 28%, transparent), transparent 70%); }}
.kgrid-{key} .top {{ display:flex; align-items:center; gap:9px; }}
.kgrid-{key} .ic {{ display:grid; place-items:center; width:30px; height:30px; border-radius:9px;
  background: color-mix(in srgb, var(--c) 16%, transparent); }}
.kgrid-{key} .lb {{ color:{p["TEXT_2"]}; font-size:.82rem; font-weight:500; }}
.kgrid-{key} .v {{ color:{p["TEXT"]}; font-size:1.85rem; font-weight:800; letter-spacing:-.025em; margin:8px 0 4px;
  font-variant-numeric: tabular-nums; }}
.kgrid-{key} .bot {{ display:flex; align-items:flex-end; justify-content:space-between; gap:4px 8px; min-height:40px; flex-wrap:wrap; }}
.kgrid-{key} .spark {{ margin-left:auto; line-height:0; }}
.kgrid-{key} .d {{ display:inline-block; font-size:.74rem; font-weight:650; padding:2px 8px; border-radius:999px; }}
.kgrid-{key} .nt {{ color:{p["TEXT_2"]}; font-size:.72rem; margin-top:4px; white-space:nowrap; }}
</style>
<div class="kgrid-{key}" id="kgrid-{key}">{''.join(items)}</div>
<script>
(function() {{
  const root = document.getElementById("kgrid-{key}");
  if (!root) return;
  const fmt = (v, f) => {{
    if (f === "gbp_compact") {{
      const a = Math.abs(v);
      if (a >= 1e6) return "£" + (v/1e6).toFixed(1) + "M";
      if (a >= 1e3) return "£" + (v/1e3).toFixed(1) + "k";
      return "£" + Math.round(v).toLocaleString("en-GB");
    }}
    if (f === "gbp") return "£" + Math.round(v).toLocaleString("en-GB");
    if (f === "pct") return (v*100).toFixed(1) + "%";
    if (f === "dec3") return v.toFixed(3);
    return Math.round(v).toLocaleString("en-GB");
  }};
  const seen = sessionStorage.getItem("kpi-{key}") === {_json.dumps(sig)};
  sessionStorage.setItem("kpi-{key}", {_json.dumps(sig)});
  root.querySelectorAll(".v").forEach(el => {{
    const target = parseFloat(el.dataset.v), f = el.dataset.f;
    if (seen || !isFinite(target)) {{ el.textContent = fmt(target, f); return; }}
    const t0 = performance.now(), dur = 1300;
    const step = now => {{
      const p = Math.min(1, (now - t0) / dur), e = 1 - Math.pow(1 - p, 3);
      el.textContent = fmt(target * e, f);
      if (p < 1) requestAnimationFrame(step); else el.textContent = fmt(target, f);
    }};
    requestAnimationFrame(step);
  }});
}})();
</script>""", unsafe_allow_javascript=True)


def insight_card(tag: str, headline: str, body: str, big: str = "", icon: str = "bulb",
                 color: str | None = None) -> str:
    """HTML for one insight card (render several inside st.columns with st.markdown)."""
    color = color or palette()["SERIES"][0]
    big_html = f'<div class="big">{big}</div>' if big else ""
    return (f'<div class="ri-insight" style="--c:{color}"><div class="tag">{icon_svg(icon, color, 15)}{tag}</div>'
            f'{big_html}<div class="head">{headline}</div><div class="body">{body}</div></div>')


@st.cache_data(show_spinner="Aggregating months...")
def monthly_kpis() -> pd.DataFrame:
    """Per calendar month: revenue, orders, active customers, units, distinct products (index = month start)."""
    s = _sales()
    if s.empty:
        return pd.DataFrame()
    m = s["invoice_date"].dt.to_period("M").dt.to_timestamp()
    out = s.groupby(m).agg(revenue=("revenue", "sum"), orders=("invoice", "nunique"),
                           customers=("customer_id", "nunique"), units=("quantity", "sum"),
                           products=("stock_code", "nunique"))
    out.index.name = "month"
    return out


def period_selector(months: list[pd.Timestamp], key: str = "ov") -> tuple[pd.Timestamp, pd.Timestamp]:
    """Preset + custom month range; the choice is shared across pages via st.session_state['period']."""
    last = months[-1]
    presets = {"All time": (months[0], last),
               f"{last.year}": (pd.Timestamp(f"{last.year}-01-01"), last),
               f"{last.year - 1}": (pd.Timestamp(f"{last.year - 1}-01-01"), pd.Timestamp(f"{last.year - 1}-12-01")),
               "Last 6 months": (months[max(0, len(months) - 6)], last),
               "Custom": None}
    c1, c2 = st.columns([3, 4])
    with c1:
        choice = st.segmented_control("Period", list(presets), default=st.session_state.get("period_preset",
                                                                                           "All time"),
                                      key=f"{key}_preset") or "All time"
    st.session_state["period_preset"] = choice
    if choice == "Custom":
        prev = st.session_state.get("period", (months[0], last))
        with c2:
            a, b = st.select_slider("Months", options=months, value=prev, format_func=lambda d: f"{d:%b %Y}",
                                    key=f"{key}_range")
    else:
        a, b = presets[choice]
        a = max(a, months[0])
    st.session_state["period"] = (a, b)
    return a, b

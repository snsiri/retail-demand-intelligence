"""Retail Intelligence - entry point and router.   Run with:  streamlit run app/dashboard.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from app.utils import ROOT, apply_theme, theme_mode  # noqa: E402

st.set_page_config(page_title="Retail Intelligence", page_icon=":material/insights:", layout="wide",
                   initial_sidebar_state="collapsed")
apply_theme()
st.logo(str(ROOT / "app" / "static" / ("logo.svg" if theme_mode() == "dark" else "logo_light.svg")), icon_image=str(ROOT / "app" / "static" / "icon.svg"),
        size="large")

PAGES = [
    st.Page("views/overview.py", title="Overview", icon=":material/space_dashboard:", default=True),
    st.Page("views/sales.py", title="Sales", icon=":material/bar_chart:"),
    st.Page("views/forecasting.py", title="Forecasting", icon=":material/trending_up:"),
    st.Page("views/customers.py", title="Customers", icon=":material/group:"),
    st.Page("views/inventory.py", title="Inventory", icon=":material/inventory_2:"),
    st.Page("views/insights.py", title="Insights Lab", icon=":material/lightbulb:"),
    st.Page("views/models.py", title="Model Performance", icon=":material/science:"),
    st.Page("views/explorer.py", title="Explorer", icon=":material/search:"),
]
st.navigation(PAGES, position="top").run()

"""Charts for the plain-English explainer PDF (docs/explainer). All numbers come from the pipeline outputs.

Run after the pipeline:  python scripts/explainer_charts.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.forecasting.intervals import add_intervals, residual_quantiles, sku_scale  # noqa: E402

P = ROOT / "data" / "processed"
OUT = ROOT / "docs" / "explainer" / "img"
OUT.mkdir(parents=True, exist_ok=True)

# light-mode chart palette (validated against white), text inks, grid
S = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e7e7e7", "#9aa3b2"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(P / f"{name}.parquet")


def gbp(x, _=None):
    return f"£{x / 1e6:.1f}M" if abs(x) >= 1e6 else (f"£{x / 1e3:.0f}k" if abs(x) >= 1e3 else f"£{x:.0f}")


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


# ---------------------------------------------------------------- 1. pipeline diagram
def pipeline():
    fig, ax = plt.subplots(figsize=(10, 2.6))
    ax.set_axis_off()
    steps = [("Raw sales\nrecords", "1.07M rows", NEUTRAL), ("Clean &\nvalidate", "1.00M rows", S[0]),
             ("Explore", "patterns", S[2]), ("Model", "segments,\nforecasts", S[6]),
             ("Decide", "stock, campaigns", S[1]), ("Dashboard", "8 pages", S[3])]
    w, gap = 1.35, 0.33
    for i, (t, sub, c) in enumerate(steps):
        x = i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 0.35), w, 1.15, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=c, ec="none", alpha=0.95))
        ax.text(x + w / 2, 1.12, t, ha="center", va="center", color="white", fontsize=10.5, fontweight="bold")
        ax.text(x + w / 2, 0.62, sub, ha="center", va="center", color="white", fontsize=8.6, alpha=0.95)
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.03, 0.92), (x + w + gap - 0.03, 0.92), arrowstyle="-|>",
                                         mutation_scale=14, color="#9c9c9c", lw=1.4))
    ax.set_xlim(-0.1, len(steps) * (w + gap))
    ax.set_ylim(0.25, 1.6)
    save(fig, "pipeline")


# ---------------------------------------------------------------- 2. monthly revenue
def monthly():
    s = load("sales")
    m = s.set_index("invoice_date")["revenue"].resample("MS").sum()
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(m.index[:-1], m.values[:-1], color=S[0], lw=2, marker="o", ms=4)
    ax.plot(m.index[-2:], m.values[-2:], color=S[0], lw=2, ls=":", marker="o", ms=4)
    ax.fill_between(m.index[:-1], m.values[:-1], color=S[0], alpha=0.08)
    for d in m.index:
        if d.month == 11:
            ax.annotate(f"Nov {d.year}\n{gbp(m[d])}", (d, m[d]), xytext=(-48, 4), textcoords="offset points",
                        fontsize=8.5, color=INK)
    ax.annotate("Dec 2011:\nonly 9 days", (m.index[-1], m.values[-1]), xytext=(-62, -6),
                textcoords="offset points", fontsize=8, color=INK2)
    ax.yaxis.set_major_formatter(gbp)
    ax.set_ylim(0, m.max() * 1.22)
    ax.set_title("Revenue per month, Dec 2009 – Dec 2011")
    ax.grid(axis="x", visible=False)
    save(fig, "monthly")


# ---------------------------------------------------------------- 3. seasonality
def seasonality():
    s = load("sales")
    m = s.set_index("invoice_date")["revenue"].resample("MS").sum()
    m = m[(m.index >= "2010-01-01") & (m.index < "2011-12-01")]
    idx = m.groupby(m.index.month).mean()
    idx = idx / idx.mean()
    lab = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    fig, ax = plt.subplots(figsize=(9, 2.9))
    cols = [S[1] if v == idx.max() else (S[0] if v >= 1 else "#9dc8f7") for v in idx.values]
    ax.bar([lab[i - 1] for i in idx.index], idx.values, color=cols, width=0.7)
    ax.axhline(1, color=INK2, ls=":", lw=1)
    ax.text(-0.45, 1.04, "average month = 1.0", ha="left", fontsize=8, color=INK2)
    for i, v in zip(idx.index, idx.values):
        ax.text(i - 1, v + 0.03, f"{v:.2f}", ha="center", fontsize=8, color=INK)
    ax.set_title("Seasonality index: each month vs an average month")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, idx.max() * 1.18)
    save(fig, "seasonality")


# ---------------------------------------------------------------- 4. Pareto
def pareto():
    p = load("products").sort_values("revenue", ascending=False)
    cum = p["revenue"].cumsum() / p["revenue"].sum()
    x = np.arange(1, len(p) + 1) / len(p)
    k = int((cum < 0.8).sum()) + 1
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    ax.plot(x, cum, color=S[0], lw=2.2)
    ax.axvline(k / len(p), color=INK2, ls=":", lw=1)
    ax.axhline(0.8, color=INK2, ls=":", lw=1)
    ax.annotate(f"top {k / len(p):.0%} of products\n= 80% of revenue", (k / len(p), 0.8), xytext=(14, -42),
                textcoords="offset points", fontsize=8.5, color=INK)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("Share of products (best sellers first)")
    ax.set_ylabel("Share of revenue")
    ax.set_title("A few products earn most of the money")
    save(fig, "pareto")


# ---------------------------------------------------------------- 5. cleaning funnel
def cleaning():
    log = load("cleaning_log")
    log = log[log["rows_removed"] > 0]
    labels = {"drop_exact_duplicates": "Exact duplicates", "separate_cancellations": "Cancellations / returns",
              "drop_non_positive": "Zero or negative qty/price", "drop_non_product_codes": "Postage, fees, adjustments",
              "drop_quantity_outliers": "Extreme bulk outliers"}
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    y = [labels.get(s, s) for s in log["step"]][::-1]
    v = log["rows_removed"].values[::-1]
    ax.barh(y, v, color=S[1], height=0.6)
    for yi, vi in zip(y, v):
        ax.text(vi + 400, yi, f"{vi:,}", va="center", fontsize=8.5, color=INK)
    ax.set_xlim(0, v.max() * 1.25)
    ax.xaxis.set_major_formatter(lambda a, _: f"{a / 1000:.0f}k")
    ax.set_title("Rows removed by each cleaning rule")
    ax.grid(axis="y", visible=False)
    save(fig, "cleaning")


# ---------------------------------------------------------------- 6. segments
SEG_ORDER = ["Champions", "At Risk", "New / Promising", "Needs Attention"]
SEG_COL = {"Champions": S[0], "At Risk": S[3], "New / Promising": S[2], "Needs Attention": S[4]}


def segments():
    c = load("customers")
    prof = load("segment_profile").set_index("segment").reindex(SEG_ORDER)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw=dict(width_ratios=[1.35, 1]))
    samp = c.sample(min(len(c), 3500), random_state=1)
    for sname in SEG_ORDER:
        d = samp[samp["segment"] == sname]
        a1.scatter(d["recency"], d["monetary"].clip(lower=10), s=7, alpha=0.55, color=SEG_COL[sname],
                   label=sname, edgecolors="none")
    a1.set_yscale("log")
    a1.set_xlabel("Days since last purchase (recency)")
    a1.set_ylabel("Total spend, £ (log scale)")
    a1.set_title("Each dot is a customer")
    a1.legend(loc="upper right", fontsize=8, markerscale=2.2)
    yy = np.arange(len(SEG_ORDER))
    a2.barh(yy + 0.19, prof["customer_share"], height=0.36, color=NEUTRAL, label="share of customers")
    a2.barh(yy - 0.19, prof["revenue_share"], height=0.36, color=[SEG_COL[s] for s in SEG_ORDER],
            label="share of revenue")
    for i, s in enumerate(SEG_ORDER):
        a2.text(prof.loc[s, "revenue_share"] + 0.01, i - 0.19, f"{prof.loc[s, 'revenue_share']:.0%}", va="center",
                fontsize=8.5, color=INK)
        a2.text(prof.loc[s, "customer_share"] + 0.01, i + 0.19, f"{prof.loc[s, 'customer_share']:.0%}",
                va="center", fontsize=8.5, color=INK2)
    a2.set_yticks(yy, SEG_ORDER)
    a2.invert_yaxis()
    a2.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    a2.set_xlim(0, 0.9)
    a2.set_title("Customers vs revenue")
    a2.legend(loc="lower right", fontsize=8)
    a2.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "segments")


def k_choice():
    k = load("segmentation_k_scores")
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    cols = [S[0] if v == k["silhouette"].max() else "#9dc8f7" for v in k["silhouette"]]
    ax.bar(k["k"].astype(str), k["silhouette"], color=cols, width=0.6)
    for x, v in zip(k["k"].astype(str), k["silhouette"]):
        ax.text(x, v + 0.006, f"{v:.2f}", ha="center", fontsize=8, color=INK)
    ax.set_ylim(0, k["silhouette"].max() * 1.2)
    ax.set_xlabel("Number of groups (k)")
    ax.set_ylabel("Silhouette score")
    ax.set_title("How many groups? Higher = cleaner split")
    ax.grid(axis="x", visible=False)
    save(fig, "k_choice")


# ---------------------------------------------------------------- 7. forecast with intervals
def forecast_example():
    bt, fut, panel, info = load("backtest_forecasts"), load("future_forecasts"), load("weekly_panel"), load("sku_info")
    model = "ets"
    scale = sku_scale(panel, bt["origin"].min())
    q = residual_quantiles(bt[bt["model"] == model], scale)
    b = add_intervals(bt[(bt["model"] == model) & (bt["h"] == 1)], q, scale)
    f = add_intervals(fut[fut["model"] == model], q, scale)
    sku = info.sort_values("revenue_rank").iloc[0]["sku"]
    name = info.set_index("sku").loc[sku, "description"].title()
    h = panel[(panel["sku"] == sku) & (panel["week"] >= "2010-09-01")]
    b, f = b[b["sku"] == sku].sort_values("target_week"), f[f["sku"] == sku].sort_values("target_week")
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for d, alpha in ((b, 1), (f, 1)):
        ax.fill_between(d["target_week"], d["lo_95"], d["hi_95"], color=S[0], alpha=0.10 * alpha, lw=0)
        ax.fill_between(d["target_week"], d["lo_80"], d["hi_80"], color=S[0], alpha=0.20 * alpha, lw=0)
    ax.plot(h["week"], h["demand"], color=INK, lw=1.4, label="Actual units sold")
    ax.plot(b["target_week"], b["y_pred"], color=S[0], lw=2, label="Forecast made 1 week earlier")
    ax.plot(f["target_week"], f["y_pred"], color=S[0], lw=2, ls=":", marker="o", ms=4, label="Next 4 weeks")
    ax.fill_between([], [], [], color=S[0], alpha=0.2, label="80% range")
    ax.fill_between([], [], [], color=S[0], alpha=0.1, label="95% range")
    ax.axvspan(b["target_week"].min(), h["week"].max(), color="#f2f4f8", zorder=0)
    ax.text(b["target_week"].min(), ax.get_ylim()[1] * 0.96, "  test period (the model never saw these weeks)",
            fontsize=8, color=INK2, va="top")
    ax.set_ylabel("Units per week")
    ax.set_title(f"Forecasting one product: {name}")
    ax.legend(loc="upper left", fontsize=8, ncol=3, bbox_to_anchor=(0, -0.1))
    ax.grid(axis="x", visible=False)
    save(fig, "forecast_example")


def backtest_diagram():
    fig, ax = plt.subplots(figsize=(9, 2.7))
    ax.set_axis_off()
    n = 5
    for i in range(n):
        y = n - i
        train_end = 6 + i
        ax.add_patch(FancyBboxPatch((0, y - 0.32), train_end, 0.64, boxstyle="round,pad=0,rounding_size=0.1",
                                    fc="#9dc8f7", ec="none"))
        ax.add_patch(FancyBboxPatch((train_end + 0.08, y - 0.32), 1.6, 0.64,
                                    boxstyle="round,pad=0,rounding_size=0.1", fc=S[1], ec="none"))
        ax.text(-0.25, y, f"Round {i + 1}", ha="right", va="center", fontsize=9, color=INK2)
    ax.text(3, n + 0.62, "learn from the past", ha="center", fontsize=9, color="#1757ac", fontweight="bold")
    ax.text(6.9, n + 0.62, "predict the next weeks", ha="center", fontsize=9, color=S[1], fontweight="bold")
    ax.annotate("", xy=(13.5, 0.25), xytext=(0, 0.25), arrowprops=dict(arrowstyle="-|>", color="#9c9c9c"))
    ax.text(13.5, -0.05, "time", ha="right", va="top", fontsize=8.5, color=INK2)
    ax.set_xlim(-1.6, 13.8)
    ax.set_ylim(-0.4, n + 1)
    save(fig, "backtest")


def model_compare():
    fm = load("forecast_metrics").sort_values("WAPE", ascending=False)
    lab = {"naive": "Naive (repeat last week)", "historical_average": "12-week average", "seasonal_naive":
           "Same week last year", "ets": "ETS (smoothed trend)", "ridge": "Ridge regression",
           "random_forest": "Random forest", "xgboost_lags_only": "XGBoost (sales history only)",
           "xgboost": "XGBoost (all features)"}
    best = fm["WAPE"].min()
    cols = [S[0] if v == best else (S[1] if m == "historical_average" else NEUTRAL) for m, v in
            zip(fm["model"], fm["WAPE"])]
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.barh([lab[m] for m in fm["model"]], fm["WAPE"], color=cols, height=0.62)
    for i, v in enumerate(fm["WAPE"]):
        ax.text(v + 0.005, i, f"{v:.1%}", va="center", fontsize=8.5, color=INK)
    ax.set_xlim(0, fm["WAPE"].max() * 1.15)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("Average forecasting error (WAPE) – lower is better")
    ax.set_title("Eight forecasting methods, tested on 26 unseen weeks")
    ax.grid(axis="y", visible=False)
    save(fig, "models")


# ---------------------------------------------------------------- 8. inventory
def inventory_sawtooth():
    rng = np.random.default_rng(3)
    weeks = np.arange(0, 20)
    demand = np.clip(rng.normal(100, 30, len(weeks)), 30, None)
    stock, level, out = [], 260.0, []
    target = 280
    for wk, d in zip(weeks, demand):
        level = max(level - d, 0)
        out.append(level == 0)
        stock.append(level)
        if wk % 2 == 1:
            level = target
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ax.step(weeks, stock, where="post", color=S[0], lw=2, label="Stock on the shelf")
    ax.axhline(70, color=S[2], ls="--", lw=1.2)
    ax.text(19.4, 75, "safety stock (buffer for surprises)", ha="right", fontsize=8, color="#00785f")
    ax.axhline(target, color=INK2, ls=":", lw=1)
    ax.text(19.4, target + 6, "order-up-to level", ha="right", fontsize=8, color=INK2)
    ax.set_xlabel("Week")
    ax.set_ylabel("Units")
    ax.set_ylim(0, target * 1.15)
    ax.set_title("How a re-ordering policy works (illustration)")
    ax.grid(axis="x", visible=False)
    save(fig, "sawtooth")


def inventory_cost():
    inv = load("inventory_comparison")
    lab = {"perfect_foresight": "Perfect foresight (impossible)", "naive": "Naive", "seasonal_naive":
           "Same week last year", "ridge": "Ridge", "xgboost": "XGBoost (all)", "xgboost_lags_only":
           "XGBoost (history)", "ets": "ETS", "random_forest": "Random forest",
           "historical_average": "12-week average"}
    inv = inv.sort_values("total_cost", ascending=False)
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    y = [lab[m] for m in inv["model"]]
    ax.barh(y, inv["holding_cost"], color=S[0], height=0.62, label="cost of holding stock", edgecolor="white",
            linewidth=1.5)
    ax.barh(y, inv["stockout_cost"], left=inv["holding_cost"], color=S[1], height=0.62,
            label="profit lost to empty shelves", edgecolor="white", linewidth=1.5)
    for i, (t, fr) in enumerate(zip(inv["total_cost"], inv["fill_rate"])):
        ax.text(t + 600, i, f"{gbp(t)}  ·  {fr:.0%} of demand served", va="center", fontsize=8, color=INK)
    ax.xaxis.set_major_formatter(gbp)
    ax.set_xlim(0, inv["total_cost"].max() * 1.55)
    ax.set_title("Stock cost over 26 weeks, by forecasting method")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.1), ncol=2, fontsize=8)
    ax.grid(axis="y", visible=False)
    save(fig, "inventory_cost")


if __name__ == "__main__":
    for fn in (pipeline, monthly, seasonality, pareto, cleaning, segments, k_choice, forecast_example,
               backtest_diagram, model_compare, inventory_sawtooth, inventory_cost):
        fn()
        print("ok", fn.__name__)

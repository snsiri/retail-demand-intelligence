"""Automatically generated business insights.

Each generator computes a finding from the processed data and renders it with a sentence template, so every
number in the text is traceable to the data (no free-text generation). Generators return None when the data
does not support the finding (e.g. fewer than two comparable years), so the list adapts to any dataset.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


@dataclass
class Insight:
    key: str
    topic: str            # Sales | Customers | Products | Forecasting | Inventory | Operations
    icon: str
    big: str              # headline number
    headline: str
    body: str
    score: float = 0.5    # 0..1 how notable (used to rank)
    data: dict = field(default_factory=dict)


def _gbp(x: float) -> str:
    a = abs(x)
    if a >= 1e6:
        return f"£{x / 1e6:.1f}M"
    if a >= 1e3:
        return f"£{x / 1e3:.0f}k"
    return f"£{x:,.0f}"


def comparable_years(sales: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, str] | None:
    """The last two years restricted to the calendar months complete in both (for fair YoY)."""
    s = sales.assign(year=sales["invoice_date"].dt.year, month=sales["invoice_date"].dt.month)
    last_day = s["invoice_date"].max()
    y1 = last_day.year
    if last_day.is_month_end is False and (last_day + pd.Timedelta(days=1)).month == last_day.month:
        max_month = last_day.month - 1          # current month is partial
    else:
        max_month = last_day.month
    cur = s[(s["year"] == y1) & (s["month"] <= max_month)]
    prev = s[(s["year"] == y1 - 1) & (s["month"] <= max_month)]
    if cur.empty or prev.empty or prev["month"].nunique() < max_month:
        return None
    label = f"Jan–{MONTHS[max_month - 1]} {y1} vs {y1 - 1}"
    return prev, cur, label


def yoy_growth(sales: pd.DataFrame) -> Insight | None:
    cy = comparable_years(sales)
    if cy is None:
        return None
    prev, cur, label = cy
    g = cur["revenue"].sum() / prev["revenue"].sum() - 1
    cat = pd.DataFrame({"prev": prev.groupby("category")["revenue"].sum(),
                        "cur": cur.groupby("category")["revenue"].sum()}).fillna(0)
    cat = cat[cat["prev"] > 0.01 * cat["prev"].sum()]
    cat["g"] = cat["cur"] / cat["prev"] - 1
    top, low = cat["g"].idxmax(), cat["g"].idxmin()
    return Insight("yoy", "Sales", "trend", f"{g:+.1%}", f"Revenue {'grew' if g >= 0 else 'fell'} {abs(g):.1%} "
                   f"year on year", f"{label}. Fastest-growing category: {top} ({cat.loc[top, 'g']:+.0%}); "
                   f"weakest: {low} ({cat.loc[low, 'g']:+.0%}).", score=0.6 + min(abs(g), 0.4),
                   data={"category_growth": cat["g"].sort_values().to_dict(), "label": label})


def country_growth(sales: pd.DataFrame, home: str = "United Kingdom") -> Insight | None:
    cy = comparable_years(sales)
    if cy is None:
        return None
    prev, cur, label = cy
    c = pd.DataFrame({"prev": prev.groupby("country")["revenue"].sum(),
                      "cur": cur.groupby("country")["revenue"].sum()}).fillna(0).drop(index=[home], errors="ignore")
    c = c[c["prev"] >= 20_000]
    if c.empty:
        return None
    c["abs"] = c["cur"] - c["prev"]
    c["g"] = c["cur"] / c["prev"] - 1
    best = c["abs"].idxmax()
    return Insight("country", "Sales", "globe", f"+{_gbp(c.loc[best, 'abs'])}",
                   f"{best} is the fastest-growing export market",
                   f"Revenue up {c.loc[best, 'g']:.0%} ({_gbp(c.loc[best, 'prev'])} → {_gbp(c.loc[best, 'cur'])}), "
                   f"{label}, the largest absolute gain outside the {home}.",
                   score=0.55, data={"growth": c["abs"].sort_values().tail(8).to_dict()})


def seasonality_peak(seasonality: pd.DataFrame) -> Insight | None:
    if seasonality.empty:
        return None
    s = seasonality.set_index("month")["seasonality_index"]
    peak, low = int(s.idxmax()), int(s.idxmin())
    run_up = [MONTHS[m - 1] for m in s.index if s[m] > 1.15]
    return Insight("season", "Sales", "calendar", f"{s[peak]:.2f}x", f"{MONTHS[peak - 1]} is peak season",
                   f"{MONTHS[peak - 1]} sells {s[peak]:.2f}x an average month and {MONTHS[low - 1]} only "
                   f"{s[low]:.2f}x. Above-average months: {', '.join(run_up)} - stock for Christmas must land "
                   f"by early autumn.", score=0.7 + min((s[peak] - 1) / 3, 0.3),
                   data={"index": {MONTHS[m - 1]: float(v) for m, v in s.items()}})


def trading_rhythm(sales: pd.DataFrame) -> Insight:
    s = sales.assign(dow=sales["invoice_date"].dt.dayofweek, hour=sales["invoice_date"].dt.hour)
    by_hour = s.groupby("hour")["revenue"].sum()
    by_dow = s.groupby("dow")["revenue"].sum().reindex(range(7), fill_value=0)
    ph = int(by_hour.idxmax())
    share = by_hour.loc[ph - 1: ph + 1].sum() / by_hour.sum()
    quiet = [DAYS[d] for d in range(7) if by_dow[d] < 0.01 * by_dow.sum()]
    body = (f"{share:.0%} of revenue lands between {ph - 1}:00 and {ph + 2}:00; the busiest day is "
            f"{DAYS[int(by_dow.idxmax())]}.")
    if quiet:
        body += f" Almost nothing is ordered on {' or '.join(quiet)}."
    return Insight("rhythm", "Operations", "clock", f"{ph}:00", f"Orders peak around {ph}:00", body, score=0.45,
                   data={"hour": by_hour.to_dict()})


def concentration(products: pd.DataFrame) -> Insight | None:
    if products.empty:
        return None
    a = (products["abc_class"] == "A").mean()
    top10 = products.nlargest(10, "revenue")["revenue"].sum() / products["revenue"].sum()
    return Insight("pareto", "Products", "package", f"{a:.0%}", f"{a:.0%} of products make 80% of revenue",
                   f"{len(products):,} products are sold, but the top 10 alone bring {top10:.1%} of revenue. "
                   "Focus forecasting and replenishment effort on the A class.", score=0.6)


def champions(profile: pd.DataFrame) -> Insight | None:
    if profile.empty:
        return None
    top = profile.sort_values("revenue_share", ascending=False).iloc[0]
    ratio = top["revenue_share"] / top["customer_share"]
    return Insight("champions", "Customers", "users", f"{top['revenue_share']:.0%}",
                   f"{top['customer_share']:.0%} of customers bring {top['revenue_share']:.0%} of revenue",
                   f"The {top['segment']} segment spends {ratio:.1f}x its share of the customer base: median "
                   f"{top['frequency_median']:.0f} orders and £{top['monetary_median']:,.0f} each. Losing a few of "
                   "them costs more than gaining many new customers.", score=0.75)


def revenue_at_risk(customers: pd.DataFrame, segment: str = "At Risk") -> Insight | None:
    g = customers[customers["segment"] == segment]
    if g.empty:
        return None
    annual = (g["monetary"] / g["tenure_days"].clip(lower=90) * 365).sum()
    return Insight("risk", "Customers", "alert", _gbp(annual), f"{_gbp(annual)} a year is drifting away",
                   f"{len(g):,} '{segment}' customers used to spend this much per year but have not ordered for a "
                   f"median of {g['recency'].median():.0f} days. A win-back campaign that recovers even 5% is worth "
                   f"about {_gbp(0.05 * annual)} a year in revenue.", score=0.8)


def best_bundle(rules: pd.DataFrame, names: dict, min_orders: int = 200) -> Insight | None:
    if rules.empty:
        return None
    r = rules[(rules["antecedent"] < rules["consequent"]) & (rules["pair_orders"] >= min_orders)]
    if r.empty:
        return None
    b = r.sort_values("lift", ascending=False).iloc[0]
    fr = r.sort_values("pair_orders", ascending=False).iloc[0]
    return Insight("bundle", "Products", "link", f"{b['lift']:.0f}x",
                   "A natural bundle hides in the baskets",
                   f"'{names.get(b['antecedent'], b['antecedent'])}' and '{names.get(b['consequent'], b['consequent'])}'"
                   f" are bought together {b['lift']:.0f}x more often than chance ({int(b['pair_orders'])} orders). "
                   f"Most frequent pair: '{names.get(fr['antecedent'], fr['antecedent'])}' + "
                   f"'{names.get(fr['consequent'], fr['consequent'])}' ({int(fr['pair_orders']):,} orders).",
                   score=0.65)


def returns(cancellations: pd.DataFrame, sales: pd.DataFrame, product_pattern: str = r"^\d{5}[A-Z]{0,2}$"
            ) -> Insight | None:
    """Product returns only: fee / postage / manual-adjustment codes are excluded."""
    if cancellations.empty:
        return None
    cancellations = cancellations[cancellations["stock_code"].astype(str).str.match(product_pattern)]
    if cancellations.empty:
        return None
    c = cancellations.assign(value=(cancellations["quantity"].abs() * cancellations["price"]))
    share = c["value"].sum() / sales["revenue"].sum()
    top = c.groupby("description")["value"].sum().nlargest(1)
    return Insight("returns", "Operations", "repeat", f"{share:.1%}", f"Returns reverse {share:.1%} of product sales",
                   f"{_gbp(c['value'].sum())} of products were cancelled or returned across "
                   f"{c['invoice'].nunique():,} credit notes. Largest by value: '{top.index[0]}' "
                   f"({_gbp(top.iloc[0])}).", score=0.4 + min(share * 5, 0.4))


def basket_size(sales: pd.DataFrame) -> Insight | None:
    cy = comparable_years(sales)
    if cy is None:
        return None
    prev, cur, label = cy
    a = prev.groupby("invoice")["stock_code"].nunique().mean()
    b = cur.groupby("invoice")["stock_code"].nunique().mean()
    v_a = prev["revenue"].sum() / prev["invoice"].nunique()
    v_b = cur["revenue"].sum() / cur["invoice"].nunique()
    return Insight("basket", "Sales", "cart", f"{b:.1f}", f"An order holds {b:.1f} different products on average",
                   f"Up from {a:.1f} ({label}); average order value moved from £{v_a:,.0f} to £{v_b:,.0f}. "
                   "These are wholesale-sized baskets - most buyers are shops, not consumers.", score=0.4)


def forecasting_verdict(fm: pd.DataFrame, dm: pd.DataFrame, labels: dict) -> Insight | None:
    if fm.empty:
        return None
    best = fm.iloc[0]
    base = fm[fm["model"] == "historical_average"]
    if base.empty:
        return None
    gain = 1 - best["WAPE"] / base["WAPE"].iat[0]
    ml = fm[fm["family"].isin(["ml", "machine learning", "ML"])] if "family" in fm else fm.iloc[0:0]
    p = dm.set_index("model")["p_value"].get(best["model"]) if not dm.empty else None
    sig = f" (Diebold-Mariano p = {p:.3f})" if p is not None and p == p else ""
    body = (f"{labels.get(best['model'], best['model'])} cuts forecast error {gain:.1%} versus the 12-week average"
            f"{sig}.")
    if not ml.empty:
        body += (f" The best machine-learning model ({labels.get(ml.iloc[0]['model'], ml.iloc[0]['model'])}, WAPE "
                 f"{ml['WAPE'].min():.1%}) does not beat it: with 2 years of weekly data, simple models win.")
    return Insight("forecast", "Forecasting", "target", f"-{gain:.1%}", "A simple model beats the baseline", body,
                   score=0.55)


def inventory_verdict(inv: pd.DataFrame, labels: dict) -> Insight | None:
    if inv.empty or "historical_average" not in set(inv["model"]):
        return None
    dep = inv[inv["model"] != "perfect_foresight"].sort_values("total_cost")
    best, base = dep.iloc[0], inv.set_index("model").loc["historical_average"]
    saving = 1 - best["total_cost"] / base["total_cost"]
    name = labels.get(best["model"], best["model"])
    stock = best["avg_inventory_value"] / base["avg_inventory_value"] - 1
    why = ("The saving comes from fewer lost sales, not leaner shelves: it holds "
           f"{stock:+.0%} more stock on average." if stock > 0.05 else
           f"It also ties up {abs(stock):.0%} less capital in stock." if stock < -0.05 else
           "Average stock value is about the same.")
    return Insight("inventory", "Inventory", "package", f"-{saving:.0%}",
                   f"The {name} stock policy costs {saving:.0%} less than the 12-week average",
                   f"Holding plus lost-margin cost is {_gbp(best['total_cost'])} vs {_gbp(base['total_cost'])}, and "
                   f"the fill rate moves from {base['fill_rate']:.1%} to {best['fill_rate']:.1%}. {why}", score=0.7)


def generate(sales, products, customers, profile, seasonality, rules, names, cancellations, fm, dm, inv,
             labels, product_pattern: str = r"^\d{5}[A-Z]{0,2}$") -> list[Insight]:
    gens = [lambda: yoy_growth(sales), lambda: seasonality_peak(seasonality), lambda: revenue_at_risk(customers),
            lambda: champions(profile), lambda: inventory_verdict(inv, labels), lambda: best_bundle(rules, names),
            lambda: concentration(products), lambda: country_growth(sales), lambda: forecasting_verdict(fm, dm, labels),
            lambda: trading_rhythm(sales), lambda: returns(cancellations, sales, product_pattern), lambda: basket_size(sales)]
    out = []
    for g in gens:
        try:
            i = g()
        except (KeyError, ValueError, IndexError, ZeroDivisionError):
            i = None
        if i is not None and np.isfinite(i.score):
            out.append(i)
    return sorted(out, key=lambda i: -i.score)

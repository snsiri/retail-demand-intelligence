"""Market-basket analysis: which products are bought together in the same order.

For every ordered pair (A -> B) among the most frequently ordered products:
  support    = share of all orders containing both A and B
  confidence = P(B in order | A in order)
  lift       = confidence / P(B)   (> 1: bought together more often than chance)

Computed exactly from a sparse order x product incidence matrix (X^T X gives every pair's co-occurrence count),
so there is no candidate pruning as in Apriori - just a minimum pair count to keep noise out.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

COLUMNS = ["antecedent", "consequent", "pair_orders", "support", "confidence", "lift"]


def product_pairs(sales: pd.DataFrame, top_n: int = 500, min_pair_orders: int = 20) -> pd.DataFrame:
    """Directed association rules A -> B (both directions listed), strongest lift first."""
    n_orders = sales["invoice"].nunique()
    top = sales.groupby("stock_code")["invoice"].nunique().nlargest(top_n).index
    s = sales.loc[sales["stock_code"].isin(top), ["invoice", "stock_code"]].drop_duplicates()
    if s.empty:
        return pd.DataFrame(columns=COLUMNS)

    invoices, inv_idx = np.unique(s["invoice"].to_numpy(), return_inverse=True)
    codes, code_idx = np.unique(s["stock_code"].to_numpy(), return_inverse=True)
    x = sparse.csr_matrix((np.ones(len(s), dtype=np.int32), (inv_idx, code_idx)),
                          shape=(len(invoices), len(codes)))
    item_orders = np.asarray(x.sum(axis=0)).ravel()           # orders containing each product
    co = (x.T @ x).tocoo()                                     # orders containing each pair
    keep = (co.row != co.col) & (co.data >= min_pair_orders)
    a, b, n_ab = co.row[keep], co.col[keep], co.data[keep].astype(float)

    out = pd.DataFrame({
        "antecedent": codes[a],
        "consequent": codes[b],
        "pair_orders": n_ab.astype(int),
        "support": n_ab / n_orders,
        "confidence": n_ab / item_orders[a],
        "lift": n_ab * n_orders / (item_orders[a] * item_orders[b]),
    })
    return out.sort_values(["lift", "pair_orders"], ascending=False, ignore_index=True)


def unique_pairs(rules: pd.DataFrame) -> pd.DataFrame:
    """One row per unordered pair (lift and pair count are symmetric), for 'top pairs' lists."""
    first = rules["antecedent"] < rules["consequent"]
    return rules.loc[first, ["antecedent", "consequent", "pair_orders", "support", "lift"]].reset_index(drop=True)

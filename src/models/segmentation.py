"""K-Means customer segmentation on log-transformed, standardised RFM features.

Model selection uses the silhouette score over a business-interpretable k range, and every
cluster is given a name from its centroid so the output is usable by a marketing team.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

FEATURES = ["recency", "frequency", "monetary"]


@dataclass
class SegmentationResult:
    model: Pipeline
    k: int
    labels: pd.Series               # cluster name per customer
    k_scores: pd.DataFrame          # model-selection table
    profile: pd.DataFrame           # per-segment business profile
    agreement_with_rfm_rules: float  # adjusted Rand index vs the classic RFM rules


def _pipeline(k: int, seed: int, n_init: int) -> Pipeline:
    return Pipeline([
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),  # RFM is heavily right-skewed
        ("scale", StandardScaler()),
        ("kmeans", KMeans(n_clusters=k, n_init=n_init, random_state=seed)),
    ])


def select_k(X: pd.DataFrame, k_range: tuple[int, int], seed: int, n_init: int, sample: int) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(seed)
    for k in range(k_range[0], k_range[1] + 1):
        pipe = _pipeline(k, seed, n_init).fit(X)
        Z = pipe[:-1].transform(X)
        labels = pipe["kmeans"].labels_
        idx = rng.choice(len(Z), size=min(sample, len(Z)), replace=False)
        rows.append({"k": k, "silhouette": silhouette_score(Z[idx], labels[idx]),
                     "davies_bouldin": davies_bouldin_score(Z, labels),
                     "calinski_harabasz": calinski_harabasz_score(Z, labels),
                     "inertia": pipe["kmeans"].inertia_})
    return pd.DataFrame(rows)


def name_clusters(centroids_z: pd.DataFrame) -> dict[int, str]:
    """Name clusters from standardised centroids. Recency is negated so that 'higher = better'."""
    names: dict[int, str] = {}
    for c, row in centroids_z.iterrows():
        r = -row["recency"]
        value = (row["frequency"] + row["monetary"]) / 2
        if r > 0 and value > 0.75:
            names[c] = "Champions"
        elif r > 0 and value > -0.25:
            names[c] = "Loyal Customers"
        elif r > 0:
            names[c] = "New / Promising"
        elif value > 0:
            names[c] = "At Risk"
        elif r > -1.0:
            names[c] = "Needs Attention"
        else:
            names[c] = "Hibernating / Lost"
    # Disambiguate duplicates by value, e.g. "Loyal Customers (high)" / "(low)"
    order = (centroids_z["frequency"] + centroids_z["monetary"]).sort_values(ascending=False)
    seen: dict[str, list[int]] = {}
    for c in order.index:
        seen.setdefault(names[c], []).append(c)
    for name, clusters in seen.items():
        if len(clusters) > 1:
            tags = ["high", "mid", "low"] if len(clusters) == 3 else ["high", "low"] if len(clusters) == 2 else \
                [str(i + 1) for i in range(len(clusters))]
            for c, t in zip(clusters, tags):
                names[c] = f"{name} ({t})"
    return names


def segment_customers(rfm: pd.DataFrame, cfg: dict, rfm_rule_labels: pd.Series | None = None) -> SegmentationResult:
    scfg = cfg["segmentation"]
    X = rfm[FEATURES].astype(float)
    k_scores = select_k(X, tuple(scfg["k_range"]), cfg["seed"], scfg["n_init"], scfg["silhouette_sample"])
    best_k = int(k_scores.loc[k_scores["silhouette"].idxmax(), "k"])
    model = _pipeline(best_k, cfg["seed"], scfg["n_init"]).fit(X)
    cluster = pd.Series(model["kmeans"].labels_, index=rfm.index)

    centroids_z = pd.DataFrame(model["kmeans"].cluster_centers_, columns=FEATURES)
    names = name_clusters(centroids_z)
    labels = cluster.map(names).rename("segment")

    df = rfm.assign(segment=labels)
    total_rev = df["monetary"].sum()
    profile = (df.groupby("segment")
               .agg(customers=("recency", "size"), recency_median=("recency", "median"),
                    frequency_median=("frequency", "median"), monetary_median=("monetary", "median"),
                    avg_order_value=("avg_order_value", "median"), revenue=("monetary", "sum"))
               .assign(customer_share=lambda d: d["customers"] / d["customers"].sum(),
                       revenue_share=lambda d: d["revenue"] / total_rev)
               .sort_values("revenue", ascending=False))

    ari = float("nan")
    if rfm_rule_labels is not None:
        ari = adjusted_rand_score(rfm_rule_labels.loc[rfm.index], labels)
    return SegmentationResult(model=model, k=best_k, labels=labels, k_scores=k_scores, profile=profile,
                              agreement_with_rfm_rules=ari)


SEGMENT_ACTIONS = {
    "Champions": "Reward and retain: early access, loyalty tier, ask for referrals.",
    "Loyal Customers": "Upsell / cross-sell higher-value lines; keep engagement steady.",
    "New / Promising": "Onboarding journey and a second-purchase incentive.",
    "At Risk": "Win-back campaign now: these were valuable but have gone quiet.",
    "Needs Attention": "Targeted reactivation offer based on past categories.",
    "Hibernating / Lost": "Low-cost reactivation only; exclude from expensive campaigns.",
}


def segment_action(name: str) -> str:
    return SEGMENT_ACTIONS.get(name.split(" (")[0], "")

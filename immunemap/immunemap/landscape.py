"""Module 3a: immune landscape (score, grouping, correlation, PCA)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster, leaves_list
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from .deconv import zscore_cols


def immune_score(est: pd.DataFrame) -> pd.Series:
    """Immune Infiltration Score = mean of per-cell-type z-scores across samples.

    Each cell-type column is z-scored over the cohort, then averaged per sample. Positive = more
    infiltrated than the cohort average. It is a relative, within-cohort score.
    """
    z = zscore_cols(est).dropna(axis=1, how="all")
    return z.mean(axis=1).rename("Immune score")


def _names(k):
    if k == 2:
        return ["Immune-low", "Immune-high"]
    if k == 3:
        return ["Immune-low", "Immune-intermediate", "Immune-high"]
    return [f"Group {i + 1}" + (" (lowest score)" if i == 0 else " (highest score)" if i == k - 1 else "")
            for i in range(k)]


def assign_groups(est: pd.DataFrame, score: pd.Series, method="kmeans", k=3, seed=0):
    """Return (groups as ordered Categorical Series, silhouette or None)."""
    z = zscore_cols(est).dropna(axis=1, how="all").fillna(0.0)
    if method == "score":
        qs = np.linspace(0, 1, k + 1)[1:-1]
        edges = [-np.inf] + list(score.quantile(qs)) + [np.inf]
        lab = pd.cut(score, bins=edges, labels=False, duplicates="drop")
        sil = None
    else:
        if method == "kmeans":
            raw = KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(z.values)
        else:
            raw = fcluster(linkage(z.values, "ward"), t=k, criterion="maxclust") - 1
        raw = pd.Series(raw, index=z.index)
        order = score.groupby(raw).mean().sort_values().index
        remap = {old: new for new, old in enumerate(order)}
        lab = raw.map(remap)
        try:
            sil = float(silhouette_score(z.values, lab.values)) if lab.nunique() > 1 else None
        except Exception:
            sil = None
    names = _names(int(lab.max()) + 1)
    groups = pd.Categorical(lab.map(lambda i: names[int(i)]), categories=[names[i] for i in sorted(lab.unique())], ordered=True)
    return pd.Series(groups, index=est.index, name="Immune group"), sil


def cell_correlation(est: pd.DataFrame):
    cols = [c for c in est.columns if est[c].nunique() > 1]
    n = len(cols)
    rho = pd.DataFrame(np.eye(n), index=cols, columns=cols)
    pv = pd.DataFrame(np.zeros((n, n)), index=cols, columns=cols)
    for i in range(n):
        for j in range(i + 1, n):
            r, p = spearmanr(est[cols[i]], est[cols[j]])
            rho.iat[i, j] = rho.iat[j, i] = r
            pv.iat[i, j] = pv.iat[j, i] = p
    return rho, pv


def pca_immune(est: pd.DataFrame):
    z = zscore_cols(est).dropna(axis=1, how="all").fillna(0.0)
    p = PCA(n_components=min(3, z.shape[1], z.shape[0] - 1), random_state=0)
    sc = p.fit_transform(z.values)
    scores = pd.DataFrame(sc, index=z.index, columns=[f"PC{i + 1}" for i in range(sc.shape[1])])
    loadings = pd.DataFrame(p.components_.T, index=z.columns, columns=scores.columns)
    return scores, p.explained_variance_ratio_, loadings


def leaf_order(z: pd.DataFrame) -> list:
    if z.shape[0] < 3:
        return list(z.index)
    return list(z.index[leaves_list(linkage(z.fillna(0).values, "ward"))])


def group_summary(est: pd.DataFrame, groups: pd.Series, score: pd.Series) -> pd.DataFrame:
    df = est.copy()
    df["Immune score"] = score
    out = df.groupby(groups, observed=True).mean()
    out.insert(0, "n samples", groups.value_counts().reindex(out.index))
    return out

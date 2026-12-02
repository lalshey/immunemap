"""Module 3b: differential expression and pathway analysis (MSigDB KEGG gene sets, offline)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind, hypergeom, kruskal, spearmanr

from .signatures import load_kegg, immune_kegg, all_signature_genes
from .utils import bh_fdr


def differential_expression(log2: pd.DataFrame, groups: pd.Series, high: str, low: str, exclude_signature=True):
    a = log2.loc[:, groups.index[groups == high]]
    b = log2.loc[:, groups.index[groups == low]]
    genes = log2.index
    if exclude_signature:
        genes = genes.difference(list(all_signature_genes()))
    a, b = a.loc[genes], b.loc[genes]
    t, p = ttest_ind(a.values, b.values, axis=1, equal_var=False, nan_policy="omit")
    res = pd.DataFrame({"gene": genes, "log2FC": a.mean(axis=1).values - b.mean(axis=1).values,
                        "mean_high": a.mean(axis=1).values, "mean_low": b.mean(axis=1).values,
                        "t": t, "p": p}).set_index("gene")
    res["FDR"] = bh_fdr(res["p"].values)
    return res.sort_values("p")


def ora(gene_list, background, gene_sets=None, min_set_size=10) -> pd.DataFrame:
    gene_sets = gene_sets or load_kegg()
    bg = set(background)
    hits = set(gene_list) & bg
    M, N = len(bg), len(hits)
    rows = []
    for name, genes in gene_sets.items():
        gs = set(genes) & bg
        k = len(hits & gs)
        if len(gs) < min_set_size:
            continue
        p = hypergeom.sf(k - 1, M, len(gs), N) if N > 0 else 1.0
        rows.append({"pathway": name, "set size (in data)": len(gs), "overlap": k,
                     "fold enrichment": (k / N) / (len(gs) / M) if N > 0 else np.nan,
                     "p": p, "genes": ", ".join(sorted(hits & gs))})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["FDR"] = bh_fdr(df["p"].values)
    return df.sort_values("p").reset_index(drop=True)


def pathway_scores(log2: pd.DataFrame, gene_sets=None, min_genes=10) -> pd.DataFrame:
    """Per-sample pathway activity = mean z-score (across samples) of the pathway's genes."""
    gene_sets = gene_sets or load_kegg()
    sd = log2.std(axis=1).replace(0, np.nan)
    z = log2.sub(log2.mean(axis=1), axis=0).div(sd, axis=0)
    out = {}
    for name, genes in gene_sets.items():
        g = [x for x in genes if x in z.index]
        if len(g) >= min_genes:
            out[name] = z.loc[g].mean(axis=0)
    return pd.DataFrame(out)


def compare_scores(scores: pd.DataFrame, groups: pd.Series, iis: pd.Series) -> pd.DataFrame:
    rows = []
    for c in scores.columns:
        samples = [scores.loc[groups.index[groups == g], c].dropna() for g in groups.cat.categories]
        samples = [s for s in samples if len(s) > 1]
        p = kruskal(*samples)[1] if len(samples) >= 2 else np.nan
        rho = spearmanr(scores[c], iis.loc[scores.index])[0]
        rows.append({"pathway": c, "Kruskal-Wallis p": p, "Spearman rho vs immune score": rho})
    df = pd.DataFrame(rows)
    df["FDR"] = bh_fdr(df["Kruskal-Wallis p"].values)
    return df.sort_values("Kruskal-Wallis p").reset_index(drop=True)

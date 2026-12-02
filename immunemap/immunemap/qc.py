"""Module 1: upload validation, preprocessing and QC."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from .signatures import all_signature_genes


def read_table(file, index_col=0, name=None) -> pd.DataFrame:
    name = (name or getattr(file, "name", "") or "").lower()
    if name.endswith(".csv"):
        sep, engine = ",", "c"
    elif name.endswith((".tsv", ".tab")):
        sep, engine = "\t", "c"
    else:
        sep, engine = None, "python"
    return pd.read_csv(file, sep=sep, engine=engine, index_col=index_col)


def validate_expression(raw: pd.DataFrame, genes_as_rows: bool = True):
    """Return (clean numeric df genes x samples, issues, summary)."""
    issues = []
    df = raw.copy() if genes_as_rows else raw.T.copy()
    df.index = df.index.astype(str).str.strip()
    df.columns = df.columns.astype(str).str.strip()

    ens = df.index.str.match(r"^ENS[A-Z]*G\d+")
    frac_ens = float(np.mean(ens)) if len(df) else 0.0
    if frac_ens > 0.5:
        df.index = df.index.str.replace(r"\.\d+$", "", regex=True)
    df.index = df.index.str.upper()

    num = df.apply(pd.to_numeric, errors="coerce")
    non_numeric = int((num.isna() & df.notna()).sum().sum())
    missing = int(num.isna().sum().sum())
    dup_genes = int(df.index.duplicated().sum())
    dup_samples = int(pd.Index(df.columns).duplicated().sum())
    negatives = int((num < 0).sum().sum())
    empty_samples = int((num.fillna(0).sum() == 0).sum())
    overlap = len(set(df.index) & all_signature_genes())

    if num.shape[1] < 3 or num.shape[0] < 50:
        issues.append(("error", f"Matrix is {num.shape[0]} genes x {num.shape[1]} samples. Need at least 50 genes and 3 samples."))
    if non_numeric:
        issues.append(("warning", f"{non_numeric} non-numeric cells were converted to missing values."))
    if missing:
        issues.append(("warning", f"{missing} missing values ({missing / num.size:.2%} of cells)."))
    if dup_genes:
        issues.append(("warning", f"{dup_genes} duplicated gene identifiers (will be averaged)."))
    if dup_samples:
        issues.append(("error", f"{dup_samples} duplicated sample names. Sample names must be unique."))
    if negatives:
        issues.append(("warning", f"{negatives} negative values. Fine for log/z-scored input, not for counts or TPM."))
    if empty_samples:
        issues.append(("warning", f"{empty_samples} samples have no signal (all zero/missing)."))
    if frac_ens > 0.5:
        issues.append(("warning", "Ensembl IDs detected (version suffix removed). The TIL10 signature uses HGNC gene symbols, so convert IDs to symbols first."))
    if overlap < 10:
        issues.append(("warning", f"Only {overlap} TIL10 signature genes found. Check that rows are HGNC gene symbols, or use a custom signature."))
    if not any(l == "error" for l, _ in issues):
        issues.append(("ok", f"Structure looks fine: {num.shape[0]} genes x {num.shape[1]} samples, {overlap} TIL10 signature genes found."))

    summary = dict(genes=num.shape[0], samples=num.shape[1], missing=missing, non_numeric=non_numeric,
                   dup_genes=dup_genes, dup_samples=dup_samples, negatives=negatives,
                   empty_samples=empty_samples, marker_overlap=overlap)
    return num, issues, summary


@dataclass
class Processed:
    linear: pd.DataFrame
    log2: pd.DataFrame
    steps: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def _quantile_norm(df: pd.DataFrame) -> pd.DataFrame:
    ranks = df.rank(method="first").astype(int) - 1
    mean_sorted = np.sort(df.values, axis=0).mean(axis=1)
    out = ranks.apply(lambda col: pd.Series(mean_sorted[col.values], index=col.index))
    return out


def preprocess(num: pd.DataFrame, input_type="tpm", min_expr=1.0, min_frac=0.2,
               max_missing=0.2, normalization="none") -> Processed:
    steps = []
    df = num.copy()
    n0 = df.shape[0]

    if df.index.duplicated().any():
        k = int(df.index.duplicated().sum())
        df = df.groupby(level=0).mean()
        steps.append(f"Collapsed {k} duplicated gene rows by averaging.")

    miss_frac = df.isna().mean(axis=1)
    drop = miss_frac > max_missing
    if drop.any():
        steps.append(f"Dropped {int(drop.sum())} genes with >{max_missing:.0%} missing values.")
    df = df.loc[~drop]
    if df.isna().any().any():
        k = int(df.isna().sum().sum())
        df = df.apply(lambda r: r.fillna(r.median()), axis=1)
        steps.append(f"Imputed {k} remaining missing values with the gene median.")

    if input_type == "counts":
        df = df.clip(lower=0)
        df = df / df.sum() * 1e6
        steps.append("Raw counts converted to CPM. Note: CPM is not gene-length normalised; TPM is preferred for deconvolution.")
    elif input_type == "log2":
        df = (np.power(2.0, df) - 1).clip(lower=0)
        steps.append("Input treated as log2(x+1) and back-transformed to linear scale.")
    else:
        df = df.clip(lower=0)
        steps.append("Input treated as TPM/FPKM (linear). Negative values clipped to 0.")

    pre = df.copy()  # for sample QC

    if normalization == "rescale":
        df = df / df.sum() * 1e6
        steps.append("Each sample rescaled to a total of 1e6.")
    elif normalization == "quantile":
        df = _quantile_norm(df)
        steps.append("Quantile normalisation applied across samples.")

    keep = (df > min_expr).mean(axis=1) >= min_frac
    steps.append(f"Low-expression filter: kept {int(keep.sum())} of {df.shape[0]} genes (expression > {min_expr} in at least {min_frac:.0%} of samples).")
    df = df.loc[keep]
    log2 = np.log2(df + 1)
    steps.append("Applied log2(x + 1) transform for visualisation, PCA, ssGSEA and statistics.")

    kept_markers = len(set(df.index) & all_signature_genes())
    stats = dict(genes_in=n0, genes_out=df.shape[0], samples=df.shape[1],
                 markers_kept=kept_markers, input_type=input_type, normalization=normalization,
                 min_expr=min_expr, min_frac=min_frac)
    proc = Processed(linear=df, log2=log2, steps=steps, stats=stats)
    proc.stats["pre_filter"] = pre
    return proc


def _robust_z(x: pd.Series) -> pd.Series:
    med = x.median()
    mad = (x - med).abs().median()
    if mad == 0:
        return pd.Series(0.0, index=x.index)
    return (x - med) / (1.4826 * mad)


def pca_scores(log2: pd.DataFrame, n_comp=5, top_genes=1000):
    var = log2.var(axis=1).sort_values(ascending=False)
    sel = var.index[:top_genes]
    X = log2.loc[sel].T
    n = min(n_comp, X.shape[0] - 1, X.shape[1])
    pca = PCA(n_components=n, random_state=0)
    sc = pca.fit_transform(X.values - X.values.mean(axis=0))
    return pd.DataFrame(sc, index=X.index, columns=[f"PC{i + 1}" for i in range(n)]), pca.explained_variance_ratio_


def sample_qc(proc: Processed, z_cut=3.5) -> pd.DataFrame:
    pre = proc.stats["pre_filter"]
    q = pd.DataFrame(index=pre.columns)
    q["detected_genes"] = (pre > 0).sum()
    q["total_signal"] = pre.sum()
    q["median_log2"] = np.log2(proc.linear + 1).median()
    pcs, _ = pca_scores(proc.log2, n_comp=2)
    q["PC1"], q["PC2"] = pcs["PC1"], pcs["PC2"] if "PC2" in pcs else 0.0
    flags = pd.DataFrame({
        "detected_genes": _robust_z(q["detected_genes"]).abs() > z_cut,
        "median_log2": _robust_z(q["median_log2"]).abs() > z_cut,
        "PCA": (_robust_z(q["PC1"]).abs() > z_cut) | (_robust_z(q["PC2"]).abs() > z_cut),
    })
    q["flag"] = flags.apply(lambda r: ", ".join(r.index[r]) if r.any() else "", axis=1)
    return q


def match_clinical(clin: pd.DataFrame, id_col: str, samples):
    c = clin.copy()
    c[id_col] = c[id_col].astype(str).str.strip()
    c = c.drop_duplicates(id_col).set_index(id_col)
    c.index.name = "sample"
    samples = list(samples)
    matched = [s for s in samples if s in c.index]
    info = dict(matched=len(matched), total_samples=len(samples), total_clinical=len(c),
                expr_only=[s for s in samples if s not in c.index],
                clin_only=[s for s in c.index if s not in set(samples)])
    return c.loc[matched], info

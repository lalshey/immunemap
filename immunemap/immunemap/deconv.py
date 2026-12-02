"""Module 2: immune-cell estimation engine (reference: quanTIseq TIL10 signature).

Three estimators, implemented locally in Python so the app needs no R or licensed software:
  - quanTIseq-style : non-negative least squares on TPM against the TIL10 signature, divided by
                      per-cell mRNA content, then normalised to relative fractions
  - nu-SVR          : CIBERSORT-style linear nu-support-vector regression on the same signature
  - ssGSEA          : rank-based enrichment of TIL10-derived marker sets (abundance-type score)

These follow the published approaches but are re-implementations, not the original software.
Check them against the FACS benchmark (Racle et al. 2017) on the Immune Cells page.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import spearmanr, pearsonr
from sklearn.svm import NuSVR

from .signatures import (load_til10, load_mrna_scaling, load_rmgenes, load_aberrant_genes, CELL_ORDER)

METHODS = {
    "quanTIseq": "quanTIseq-style constrained least squares (TIL10)",
    "nuSVR": "nu-SVR, CIBERSORT-style (TIL10)",
    "ssGSEA": "ssGSEA marker enrichment (TIL10-derived markers)",
}


def signature_to_markers(sig: pd.DataFrame, top=30, min_ratio=1.5) -> dict:
    sets = {}
    for c in sig.columns:
        other = sig.drop(columns=c).max(axis=1)
        ratio = sig[c] / (other + 1e-9)
        cand = ratio[ratio > min_ratio].sort_values(ascending=False).index[:top]
        if len(cand) < 3:
            cand = sig[c].sort_values(ascending=False).index[:min(top, 10)]
        sets[c] = list(cand)
    return sets


def active_signature(genes, custom_sig=None, tumour=True) -> pd.DataFrame:
    """Signature restricted to genes present in the data (and, for TIL10, quanTIseq's exclusion lists)."""
    gs = set(genes)
    if custom_sig is None:
        sig = load_til10()
        drop = set(load_rmgenes()) | (set(load_aberrant_genes()) if tumour else set())
        sig = sig.loc[[g for g in sig.index if g in gs and g not in drop]]
    else:
        sig = custom_sig.copy()
        sig.index = sig.index.astype(str).str.strip().str.upper()
        sig = sig[~sig.index.duplicated()]
        sig = sig.loc[[g for g in sig.index if g in gs]]
    if sig.shape[0] < 10:
        raise ValueError(f"Only {sig.shape[0]} signature genes overlap with the expression data (need at least 10). "
                         "Check that gene identifiers are HGNC symbols.")
    return sig


def marker_coverage(genes, tumour=True) -> pd.DataFrame:
    full = load_til10()
    sig = active_signature(genes, tumour=tumour)
    sets_full = signature_to_markers(full)
    present = set(sig.index)
    rows = []
    for c in full.columns:
        m = sets_full[c]
        rows.append({"cell type": c, "marker genes (TIL10-derived)": len(m),
                     "found in your data": sum(g in present for g in m)})
    return pd.DataFrame(rows)


def ssgsea(log2: pd.DataFrame, gene_sets: dict, alpha=0.25) -> pd.DataFrame:
    """Samples x gene sets enrichment scores (Barbie et al. 2009 style)."""
    gidx = {g: i for i, g in enumerate(log2.index)}
    X = log2.values
    n, m = X.shape
    idx_sets = {k: np.array([gidx[g] for g in v if g in gidx]) for k, v in gene_sets.items()}
    out = pd.DataFrame(index=log2.columns, columns=list(gene_sets), dtype=float)
    weight = (n - np.arange(n)).astype(float) ** alpha
    for j in range(m):
        order = np.argsort(-X[:, j], kind="stable")
        pos = np.empty(n, dtype=int)
        pos[order] = np.arange(n)
        for k, idx in idx_sets.items():
            if len(idx) == 0 or len(idx) >= n:
                continue
            hit = np.zeros(n, dtype=bool)
            hit[pos[idx]] = True
            w = np.where(hit, weight, 0.0)
            out.iat[j, out.columns.get_loc(k)] = float((np.cumsum(w) / w.sum() - np.cumsum(~hit) / (~hit).sum()).sum())
    return out


def _fit_nnls(S, Y):
    F = np.zeros((Y.shape[1], S.shape[1]))
    r = np.zeros(Y.shape[1]); e = np.zeros(Y.shape[1])
    for j in range(Y.shape[1]):
        f, _ = nnls(S, Y[:, j])
        pred = S @ f
        F[j] = f
        r[j] = np.corrcoef(Y[:, j], pred)[0, 1] if np.std(pred) > 0 else np.nan
        e[j] = np.sqrt(np.mean((Y[:, j] - pred) ** 2))
    return F, r, e


def _fit_svr(S, Y):
    Sz = (S - S.mean()) / (S.std() or 1.0)
    F = np.zeros((Y.shape[1], S.shape[1]))
    r = np.zeros(Y.shape[1]); e = np.zeros(Y.shape[1])
    for j in range(Y.shape[1]):
        y = Y[:, j]
        yz = (y - y.mean()) / (y.std() or 1.0)
        best = None
        for nu in (0.25, 0.5, 0.75):
            m = NuSVR(kernel="linear", nu=nu, C=1.0).fit(Sz, yz)
            err = np.sqrt(np.mean((yz - m.predict(Sz)) ** 2))
            if best is None or err < best[0]:
                best = (err, m)
        err, m = best
        f = np.clip(m.coef_.ravel(), 0, None)
        pred = Sz @ f
        s = f.sum()
        F[j] = f / s if s > 0 else 0.0
        r[j] = np.corrcoef(yz, pred)[0, 1] if np.std(pred) > 0 else np.nan
        e[j] = err
    return F, r, e


def estimate(method, linear, log2, custom_sig=None, tumour=True):
    """Return (estimates: samples x cell types, diagnostics DataFrame or None).

    `linear` must be TPM-like (linear scale, whole transcriptome), `log2` = log2(linear + 1).
    """
    sig = active_signature(log2.index, custom_sig, tumour)
    if method == "ssGSEA":
        return ssgsea(log2, signature_to_markers(sig)), None
    S = sig.values.astype(float)
    Y = linear.loc[sig.index].values.astype(float)
    if method == "quanTIseq":
        F, r, e = _fit_nnls(S, Y)
        signal = F.sum(axis=1)  # share of the mixture explained by immune signature (proxy for immune content)
        if custom_sig is None:
            scale = load_mrna_scaling().reindex(sig.columns).fillna(1.0).values
        else:
            scale = np.ones(S.shape[1])
        Fc = F / scale
        tot = Fc.sum(axis=1, keepdims=True)
        frac = np.divide(Fc, tot, out=np.zeros_like(Fc), where=tot > 0)
        est = pd.DataFrame(frac, index=log2.columns, columns=sig.columns)
        diag = pd.DataFrame({"fit_r": r, "rmse": e, "immune_signal": signal}, index=log2.columns)
        return est, diag
    if method == "nuSVR":
        F, r, e = _fit_svr(S, Y)
        est = pd.DataFrame(F, index=log2.columns, columns=sig.columns)
        return est, pd.DataFrame({"fit_r": r, "rmse": e}, index=log2.columns)
    raise ValueError(method)


def zscore_cols(df: pd.DataFrame) -> pd.DataFrame:
    sd = df.std(ddof=0).replace(0, np.nan)
    return (df - df.mean()) / sd


def consensus(estimates: dict) -> pd.DataFrame:
    common = set.intersection(*[set(v.columns) for v in estimates.values()])
    cols = [c for c in CELL_ORDER if c in common] or sorted(common)
    zs = [zscore_cols(v[cols].astype(float)) for v in estimates.values()]
    return sum(zs) / len(zs)


def compare_methods(estimates: dict) -> pd.DataFrame:
    rows = []
    for (a, ea), (b, eb) in itertools.combinations(estimates.items(), 2):
        for c in ea.columns.intersection(eb.columns):
            x, y = ea[c].astype(float), eb[c].astype(float)
            ok = x.notna() & y.notna()
            rho = spearmanr(x[ok], y[ok])[0] if ok.sum() > 3 and x[ok].nunique() > 1 and y[ok].nunique() > 1 else np.nan
            rows.append({"pair": f"{a} vs {b}", "cell type": c, "spearman": rho})
    return pd.DataFrame(rows)


# Racle FACS labels -> TIL10 cell types (CD4 FACS includes Tregs)
RACLE_MAP = {"B cell": ["B cells"], "NK cell": ["NK cells"], "T cell CD8+": ["CD8+ T cells"],
             "T cell CD4+": ["CD4+ T cells (non-Treg)", "Regulatory T cells"]}


def benchmark_against_facs(est: pd.DataFrame, facs_long: pd.DataFrame) -> pd.DataFrame:
    """Long table (sample, cell type, FACS, estimate). Both are renormalised to sum to 1 over the
    FACS-measured populations in each sample, so fractions of total cells and relative immune
    fractions are comparable."""
    fac = facs_long.pivot(index="sample", columns="cell_type", values="true_fraction")
    fac = fac.loc[[s for s in fac.index if s in est.index]]
    e = pd.DataFrame({k: est.loc[fac.index, [c for c in v if c in est.columns]].sum(axis=1) for k, v in RACLE_MAP.items()})
    fac_n = fac[e.columns].div(fac[e.columns].sum(axis=1), axis=0)
    e_n = e.div(e.sum(axis=1).replace(0, np.nan), axis=0)
    out = fac_n.reset_index().melt(id_vars="sample", var_name="cell type", value_name="FACS")
    out["estimate"] = [e_n.loc[s, c] for s, c in zip(out["sample"], out["cell type"])]
    return out


def benchmark_summary(bench: pd.DataFrame) -> dict:
    ok = bench.dropna()
    if len(ok) < 4:
        return {}
    return dict(pearson=float(pearsonr(ok["FACS"], ok["estimate"])[0]), spearman=float(spearmanr(ok["FACS"], ok["estimate"])[0]),
                rmse=float(np.sqrt(np.mean((ok["FACS"] - ok["estimate"]) ** 2))), n=len(ok))


def relative_view(est: pd.DataFrame, is_fraction: bool) -> pd.DataFrame:
    if is_fraction:
        return est
    mm = (est - est.min()) / (est.max() - est.min()).replace(0, np.nan)
    mm = mm.fillna(0) + 1e-6
    return mm.div(mm.sum(axis=1), axis=0)

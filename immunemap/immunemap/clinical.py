"""Module 4a: clinical association, Kaplan-Meier and Cox analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import multivariate_logrank_test

from .utils import bh_fdr


def categorical_columns(df: pd.DataFrame, max_levels=8, min_n=3):
    out = []
    for c in df.columns:
        s = df[c].dropna()
        if s.empty:
            continue
        if (s.dtype == object or str(s.dtype) in ("category", "string", "str", "bool")
                or (pd.api.types.is_integer_dtype(s) and s.nunique() <= max_levels)):
            vc = s.value_counts()
            if 2 <= len(vc) <= max_levels and (vc >= min_n).sum() >= 2:
                out.append(c)
    return out


def coerce_event(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    m = {"1": 1, "true": 1, "dead": 1, "deceased": 1, "event": 1, "yes": 1, "0": 0, "false": 0, "alive": 0,
         "living": 0, "censored": 0, "no": 0}
    return s.astype(str).str.strip().str.lower().map(m).astype(float)


def association(df: pd.DataFrame, cell_cols, var: str) -> pd.DataFrame:
    d = df[[var] + list(cell_cols)].dropna(subset=[var])
    levels = [l for l, n in d[var].value_counts().items() if n >= 2]
    d = d[d[var].isin(levels)]
    rows = []
    for c in cell_cols:
        samples = [d.loc[d[var] == l, c].dropna().values for l in levels]
        if len(samples) < 2 or any(len(s) < 2 for s in samples) or d[c].nunique() < 2:
            p, test = np.nan, ""
        elif len(samples) == 2:
            p, test = mannwhitneyu(samples[0], samples[1])[1], "Mann-Whitney U"
        else:
            p, test = kruskal(*samples)[1], "Kruskal-Wallis"
        row = {"cell type": c, "test": test, "p": p}
        for l, s in zip(levels, samples):
            row[f"median [{l}]"] = float(np.median(s)) if len(s) else np.nan
        rows.append(row)
    res = pd.DataFrame(rows)
    res["FDR"] = bh_fdr(res["p"].values)
    return res.sort_values("p").reset_index(drop=True)


def km_analysis(time: pd.Series, event: pd.Series, group: pd.Series):
    d = pd.DataFrame({"t": time, "e": event, "g": group.astype(str)}).dropna()
    d = d[d["t"] >= 0]
    curves, summary = {}, []
    for g, sub in d.groupby("g", observed=True):
        if len(sub) < 2:
            continue
        kmf = KaplanMeierFitter().fit(sub["t"], sub["e"], label=str(g))
        sf = kmf.survival_function_.iloc[:, 0]
        ci = kmf.confidence_interval_
        cens = sub.loc[sub["e"] == 0, "t"].values
        curves[str(g)] = dict(
            t=sf.index.values, s=sf.values, lo=ci.iloc[:, 0].values, hi=ci.iloc[:, 1].values,
            cens_t=cens, cens_s=kmf.survival_function_at_times(cens).values if len(cens) else np.array([]))
        med = kmf.median_survival_time_
        summary.append({"group": str(g), "n": len(sub), "events": int(sub["e"].sum()),
                        "median survival": None if not np.isfinite(med) else float(med)})
    p = np.nan
    if d["g"].nunique() >= 2:
        p = float(multivariate_logrank_test(d["t"], d["g"], d["e"]).p_value)
    return curves, pd.DataFrame(summary), p


def cox_analysis(df: pd.DataFrame, time_col, event_col, immune_cols, clin_cols, standardize=True, penalizer=0.05):
    d = pd.DataFrame({"T": df[time_col].astype(float), "E": coerce_event(df[event_col])})
    for c in immune_cols:
        x = df[c].astype(float)
        d[c] = (x - x.mean()) / x.std(ddof=0) if standardize and x.std(ddof=0) > 0 else x
    for c in clin_cols:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s) and not (s.nunique() <= 4):
            d[c] = s.astype(float)
        else:
            dm = pd.get_dummies(s.astype(str), prefix=c, drop_first=True, dtype=float)
            d = d.join(dm)
    d = d.dropna()
    d = d.loc[:, (d.nunique() > 1) | d.columns.isin(["T", "E"])]
    n_cov = d.shape[1] - 2
    if n_cov < 1:
        raise ValueError("No usable covariates after cleaning.")
    cph = CoxPHFitter(penalizer=penalizer).fit(d, duration_col="T", event_col="E")
    s = cph.summary
    res = pd.DataFrame({"HR": s["exp(coef)"], "HR lower 95%": s["exp(coef) lower 95%"],
                        "HR upper 95%": s["exp(coef) upper 95%"], "p": s["p"]})
    res.index.name = "covariate"
    info = dict(n=int(len(d)), events=int(d["E"].sum()), concordance=float(cph.concordance_index_),
                n_cov=n_cov, epv=float(d["E"].sum() / n_cov))
    return res.reset_index(), info

"""Module 4c: figures, key findings, PDF report and results bundle."""
from __future__ import annotations

import datetime as dt
import io
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

from .deconv import zscore_cols, relative_view
from .landscape import leaf_order, pca_immune
from .qc import pca_scores

PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860", "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130})


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def _group_colors(groups):
    cats = list(groups.cat.categories) if hasattr(groups, "cat") else sorted(groups.unique())
    return {g: PALETTE[i % len(PALETTE)] for i, g in enumerate(cats)}


def collect_figures(R: dict) -> dict:
    figs = {}
    proc, groups = R.get("proc"), R.get("groups")
    est, iis = R.get("est"), R.get("iis")

    if proc is not None:
        pcs, evr = pca_scores(proc.log2, n_comp=2)
        fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
        if groups is not None:
            gc = _group_colors(groups)
            for g, c in gc.items():
                idx = groups.index[groups == g]
                ax[0].scatter(pcs.loc[idx, "PC1"], pcs.loc[idx, "PC2"], s=14, color=c, label=g)
            ax[0].legend(frameon=False, fontsize=7)
        else:
            ax[0].scatter(pcs["PC1"], pcs["PC2"], s=14, color=PALETTE[0])
        ax[0].set_xlabel(f"PC1 ({evr[0]:.0%})"); ax[0].set_ylabel(f"PC2 ({evr[1]:.0%})")
        ax[0].set_title("Sample PCA (top variable genes)")
        cols = list(proc.log2.columns[:30])
        ax[1].boxplot([proc.log2[c].values for c in cols], showfliers=False, medianprops={"color": "black"})
        ax[1].set_xticks([]); ax[1].set_xlabel(f"samples (first {len(cols)})"); ax[1].set_ylabel("log2(x + 1)")
        ax[1].set_title("Expression distribution")
        figs["qc_overview"] = _png(fig)

    if est is not None:
        rel = relative_view(est, R.get("is_fraction", True))
        fig, ax = plt.subplots(figsize=(7, 3.2))
        if groups is not None:
            mean = rel.groupby(groups, observed=True).mean()
        else:
            mean = rel.mean().to_frame("All samples").T
        bottom = np.zeros(len(mean))
        for i, c in enumerate(mean.columns):
            ax.barh(mean.index.astype(str), mean[c].values, left=bottom, color=PALETTE[i % len(PALETTE)], label=c)
            bottom += mean[c].values
        ax.set_xlabel("mean relative composition"); ax.legend(frameon=False, fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left")
        ax.set_title(f"Immune composition ({R.get('primary_name', '')})")
        figs["composition"] = _png(fig)

        z = zscore_cols(est).dropna(axis=1, how="all").fillna(0)
        order = leaf_order(z)
        if groups is not None:
            pos = {s: i for i, s in enumerate(order)}
            order = sorted(order, key=lambda s: (list(groups.cat.categories).index(groups[s]), pos[s]))
        fig, ax = plt.subplots(figsize=(8, 3))
        im = ax.imshow(z.loc[order].T.values, aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3)
        ax.set_yticks(range(z.shape[1])); ax.set_yticklabels(z.columns, fontsize=7)
        ax.set_xticks([]); ax.set_xlabel("samples (ordered by group / clustering)")
        fig.colorbar(im, ax=ax, label="z-score", shrink=0.8)
        figs["heatmap"] = _png(fig)

    corr = R.get("corr")
    if corr is not None:
        fig, ax = plt.subplots(figsize=(5.2, 4.4))
        im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=60, ha="right", fontsize=7)
        ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.index, fontsize=7)
        fig.colorbar(im, ax=ax, label="Spearman rho", shrink=0.8)
        ax.set_title("Immune-cell correlations")
        figs["correlation"] = _png(fig)

    if est is not None and groups is not None:
        sc, evr, _ = pca_immune(est)
        fig, ax = plt.subplots(figsize=(4.8, 3.6))
        for g, c in _group_colors(groups).items():
            idx = groups.index[groups == g]
            ax.scatter(sc.loc[idx, "PC1"], sc.loc[idx, "PC2"], s=16, color=c, label=g)
        ax.set_xlabel(f"PC1 ({evr[0]:.0%})"); ax.set_ylabel(f"PC2 ({evr[1]:.0%})")
        ax.legend(frameon=False, fontsize=7); ax.set_title("PCA of immune-cell features")
        figs["immune_pca"] = _png(fig)

    de = R.get("de")
    if de is not None:
        fig, ax = plt.subplots(figsize=(4.8, 3.8))
        sig = (de["FDR"] < 0.05) & (de["log2FC"].abs() > 0.5)
        ax.scatter(de["log2FC"][~sig], -np.log10(de["p"][~sig]), s=6, color="#B0B0B0")
        ax.scatter(de["log2FC"][sig], -np.log10(de["p"][sig]), s=8, color=PALETTE[3])
        ax.axvline(0, color="k", lw=0.5)
        ax.set_xlabel("log2 fold change (high vs low)"); ax.set_ylabel("-log10 p")
        ax.set_title("Differential expression")
        figs["volcano"] = _png(fig)

    ora = R.get("ora")
    if ora is not None and len(ora):
        d = ora.sort_values("FDR").head(10).iloc[::-1]
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.barh(d["pathway"], -np.log10(d["FDR"].clip(lower=1e-300)), color=PALETTE[0])
        ax.axvline(-np.log10(0.05), color="k", ls="--", lw=0.7)
        ax.set_xlabel("-log10 FDR"); ax.set_title("Pathway over-representation")
        figs["pathways"] = _png(fig)

    km = R.get("km")
    if km is not None:
        curves, _, p = km["curves"], km["summary"], km["p"]
        fig, ax = plt.subplots(figsize=(5.4, 3.8))
        names = list(curves)
        for i, g in enumerate(names):
            c = curves[g]
            col = PALETTE[i % len(PALETTE)]
            ax.step(c["t"], c["s"], where="post", color=col, label=g)
            ax.fill_between(c["t"], c["lo"], c["hi"], step="post", color=col, alpha=0.12)
            if len(c["cens_t"]):
                ax.plot(c["cens_t"], c["cens_s"], "|", color=col, ms=6)
        ax.set_ylim(0, 1.02); ax.set_xlabel("time"); ax.set_ylabel("survival probability")
        ax.set_title(f"Kaplan-Meier ({km['label']}), log-rank p = {p:.3g}")
        ax.legend(frameon=False, fontsize=7)
        figs["km"] = _png(fig)

    cox = R.get("cox")
    if cox is not None:
        r = cox["res"].iloc[::-1]
        fig, ax = plt.subplots(figsize=(5.4, 0.45 * len(r) + 1.2))
        y = np.arange(len(r))
        ax.errorbar(r["HR"], y, xerr=[r["HR"] - r["HR lower 95%"], r["HR upper 95%"] - r["HR"]], fmt="o", color=PALETTE[0], capsize=2)
        ax.axvline(1, color="k", lw=0.6); ax.set_xscale("log")
        ax.set_yticks(y); ax.set_yticklabels(r["covariate"], fontsize=7)
        ax.set_xlabel("hazard ratio (95% CI)"); ax.set_title("Cox proportional hazards")
        figs["cox"] = _png(fig)

    ml = R.get("ml")
    if ml is not None:
        perf = ml["perf"]
        fig, ax = plt.subplots(figsize=(5.4, 3))
        m = perf["mean"][["balanced accuracy", "macro F1", "ROC AUC"]]
        m.plot.bar(ax=ax, color=PALETTE[:3], rot=0, width=0.75)
        ax.set_ylim(0, 1.05); ax.legend(frameon=False, fontsize=7); ax.set_title(f"Cross-validated performance ({ml['target']})")
        figs["ml_performance"] = _png(fig)
        imp = ml["importance"].head(15).iloc[::-1]
        fig, ax = plt.subplots(figsize=(5.4, 3.6))
        ax.barh(imp.index, imp.values, color=PALETTE[0])
        ax.set_xlabel(ml["importance_method"]); ax.set_title(f"Top features ({ml['best_model']})")
        ax.tick_params(axis="y", labelsize=7)
        figs["ml_importance"] = _png(fig)
    return figs


def _fmt(x):
    if isinstance(x, (float, np.floating)):
        return "" if not np.isfinite(x) else (f"{x:.3g}" if abs(x) < 1e4 else f"{x:.0f}")
    return str(x)


def key_findings(R: dict) -> list:
    out = []
    proc = R.get("proc")
    if proc is not None:
        out.append(f"Dataset: {proc.stats['samples']} samples and {proc.stats['genes_out']} genes passed preprocessing "
                   f"({proc.stats['markers_kept']} TIL10 signature genes retained).")
    est, groups, iis = R.get("est"), R.get("groups"), R.get("iis")
    if est is not None and R.get("is_fraction", True):
        top = est.mean().sort_values(ascending=False).head(3)
        out.append(f"Most abundant populations by mean relative fraction ({R.get('primary_name')}): " + ", ".join(f"{k} ({v:.2f})" for k, v in top.items()) + ".")
    if groups is not None and est is not None and iis is not None:
        counts = groups.value_counts().reindex(groups.cat.categories)
        out.append("Immune groups: " + ", ".join(f"{k} (n={v})" for k, v in counts.items()) + ".")
        hi, lo = groups.cat.categories[-1], groups.cat.categories[0]
        z = zscore_cols(est)
        diff = (z[groups == hi].mean() - z[groups == lo].mean()).sort_values(ascending=False).dropna()
        if len(diff):
            out.append(f"Largest differences, {hi} vs {lo} (z-score units): " + ", ".join(f"{k} ({v:+.2f})" for k, v in diff.head(3).items()) + ".")
    ora = R.get("ora")
    if ora is not None and len(ora):
        s = ora[ora["FDR"] < 0.05]
        out.append("Pathways over-represented among up-regulated genes (FDR < 0.05): " + (", ".join(s["pathway"].head(5)) if len(s) else "none") + ".")
    km = R.get("km")
    if km is not None:
        out.append(f"Survival by {km['label']}: log-rank p = {km['p']:.3g}. This is an association, not evidence of causation.")
    cox = R.get("cox")
    if cox is not None:
        s = cox["res"][cox["res"]["p"] < 0.05]
        out.append("Cox model (n={n}, events={events}, concordance={c:.2f}): ".format(n=cox["info"]["n"], events=cox["info"]["events"], c=cox["info"]["concordance"])
                   + (", ".join(f"{r.covariate} (HR {r.HR:.2f})" for r in s.itertuples()) if len(s) else "no covariate with p < 0.05") + ".")
    ml = R.get("ml")
    if ml is not None:
        b = ml["perf"]["mean"].loc[ml["best_model"]]
        out.append(f"Best model for '{ml['target']}': {ml['best_model']} (balanced accuracy {b['balanced accuracy']:.2f}, "
                   f"macro F1 {b['macro F1']:.2f}) using {ml['n_splits']}-fold cross-validation. Top feature: {ml['importance'].index[0]}.")
    return out


LIMITATIONS = [
    "Deconvolution outputs are computational estimates, not direct cell counts; different methods use different signatures and assumptions.",
    "Results depend on data quality, preprocessing and the reference signature used.",
    "Clinical associations are not proof of causation.",
    "Predictive models need independent validation before any claim of general utility.",
    "This report is for research and educational use, not for clinical diagnosis or treatment decisions.",
]


def _table(df, styles, max_rows=15, max_cols=8):
    df = df.head(max_rows).iloc[:, :max_cols]
    small = ParagraphStyle("c", parent=styles["BodyText"], fontSize=7, leading=8.5)
    data = [[Paragraph(f"<b>{c}</b>", small) for c in df.columns]]
    for _, r in df.iterrows():
        data.append([Paragraph(_fmt(v), small) for v in r.values])
    t = Table(data, repeatRows=1)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EDEDED")),
                           ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return t


def _img(png, width_cm=15):
    from PIL import Image as PILImage
    w, h = PILImage.open(io.BytesIO(png)).size
    width = width_cm * cm
    return Image(io.BytesIO(png), width=width, height=width * h / w)


def build_pdf(R: dict, figs: dict) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                            title="ImmuneMap analysis report")
    st = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=st["BodyText"], fontSize=9.5, leading=13)
    h1 = ParagraphStyle("h1", parent=st["Heading2"], spaceBefore=10)
    S = []
    S.append(Paragraph("ImmuneMap analysis report", st["Title"]))
    S.append(Paragraph(f"Generated {dt.date.today().isoformat()} | Source: {R.get('source', 'n/a')}", body))
    S.append(Spacer(1, 8))

    S.append(Paragraph("Key computational findings", h1))
    for f in key_findings(R):
        S.append(Paragraph("&bull; " + f.replace("&", "&amp;").replace("<", "&lt;"), body))

    proc = R.get("proc")
    S.append(Paragraph("1. Dataset summary and QC", h1))
    if proc is not None:
        s = proc.stats
        tbl = pd.DataFrame({"item": ["Genes in", "Genes after filtering", "Samples", "Input type", "Normalisation",
                                     "Low-expression filter", "Clinical samples matched"],
                            "value": [s["genes_in"], s["genes_out"], s["samples"], s["input_type"], s["normalization"],
                                      f"> {s['min_expr']} in >= {s['min_frac']:.0%} of samples",
                                      R.get("clin_matched", "none")]})
        S.append(_table(tbl, st))
        S.append(Spacer(1, 4))
        S.append(Paragraph("Processing steps: " + " ".join(proc.steps), body))
        qc = R.get("qc")
        if qc is not None:
            S.append(Paragraph(f"Samples flagged by QC: {int((qc['flag'] != '').sum())}.", body))
    if "qc_overview" in figs:
        S.append(_img(figs["qc_overview"]))

    if "composition" in figs:
        S.append(Paragraph("2. Immune-cell composition", h1))
        S.append(Paragraph(f"Primary estimate: {R.get('primary_name')}. Methods run: {', '.join(R.get('methods', []))}.", body))
        S.append(_img(figs["composition"], 14))
        S.append(_img(figs["heatmap"], 15))
        if R.get("agreement") is not None:
            ag = R["agreement"].groupby("pair")["spearman"].median().reset_index().rename(columns={"spearman": "median Spearman across cell types"})
            S.append(Paragraph("Agreement between methods:", body))
            S.append(_table(ag, st))

    if "correlation" in figs:
        S.append(Paragraph("3. Immune landscape", h1))
        S.append(Paragraph("Immune Infiltration Score = mean of per-cell-type z-scores across the cohort (relative, within-cohort).", body))
        if R.get("group_method"):
            S.append(Paragraph(f"Grouping: {R['group_method']}.", body))
        S.append(_img(figs["correlation"], 10))
        if "immune_pca" in figs:
            S.append(_img(figs["immune_pca"], 10))
        if R.get("group_summary") is not None:
            S.append(_table(R["group_summary"].reset_index(), st, max_cols=8))

    if "pathways" in figs or "volcano" in figs:
        S.append(Paragraph("4. Pathway analysis", h1))
        S.append(Paragraph("Over-representation of MSigDB KEGG gene sets (c2.cp.kegg v7.5.1) among genes up-regulated in the highest vs lowest immune group "
                           "(cell-type signature genes excluded where indicated).", body))
        if "volcano" in figs:
            S.append(_img(figs["volcano"], 9))
        if "pathways" in figs:
            S.append(_img(figs["pathways"], 13))
        if R.get("ora") is not None:
            S.append(_table(R["ora"].drop(columns=["genes"], errors="ignore"), st))

    if any(k in figs for k in ("km", "cox")) or R.get("assoc") is not None:
        S.append(Paragraph("5. Clinical associations", h1))
        if R.get("assoc") is not None:
            S.append(Paragraph(f"Immune-cell estimates versus '{R['assoc_var']}':", body))
            a = R["assoc"]
            S.append(_table(a[[c for c in a.columns if not c.startswith("median")]], st))
        if "km" in figs:
            S.append(_img(figs["km"], 11))
            S.append(_table(R["km"]["summary"], st))
        if "cox" in figs:
            S.append(_img(figs["cox"], 11))
            S.append(_table(R["cox"]["res"], st))

    if "ml_performance" in figs:
        S.append(Paragraph("6. Machine learning", h1))
        ml = R["ml"]
        S.append(Paragraph(f"Task: predict '{ml['target']}' from {ml['feature_desc']} ({ml['n_features']} features, {ml['n']} samples). "
                           f"{ml['n_splits']}-fold stratified cross-validation; values are fold means.", body))
        S.append(_table(ml["perf"]["mean"].round(3).reset_index().rename(columns={"index": "model"}), st))
        S.append(_img(figs["ml_performance"], 11))
        S.append(_img(figs["ml_importance"], 11))
        if ml.get("warning"):
            S.append(Paragraph("Note: " + ml["warning"], body))

    S.append(Paragraph("Limitations", h1))
    for l in LIMITATIONS:
        S.append(Paragraph("&bull; " + l, body))
    doc.build(S)
    return buf.getvalue()


def build_zip(R: dict, figs: dict, tables: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, png in figs.items():
            z.writestr(f"figures/{name}.png", png)
        for name, df in tables.items():
            z.writestr(f"tables/{name}.csv", df.to_csv())
        z.writestr("key_findings.txt", "\n".join(key_findings(R)))
    return buf.getvalue()

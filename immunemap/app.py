"""ImmuneMap: interactive bulk RNA-seq immune infiltration analysis (Streamlit).

Run with:  streamlit run app.py
"""
import importlib

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="ImmuneMap", layout="wide")

# Fail with a readable message (instead of a traceback) if a package is missing.
_missing = []
for _mod, _pip in [("plotly", "plotly"), ("scipy", "scipy"), ("sklearn", "scikit-learn"), ("lifelines", "lifelines"),
                   ("matplotlib", "matplotlib"), ("reportlab", "reportlab"), ("PIL", "pillow")]:
    try:
        importlib.import_module(_mod)
    except Exception:
        _missing.append(_pip)
if _missing:
    st.error("Missing Python packages: " + ", ".join(_missing))
    st.code("pip install -r requirements.txt")
    st.stop()

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from immunemap import clinical as clin_mod
from immunemap import deconv, landscape, ml as ml_mod, pathways, qc, report
from immunemap.signatures import CELL_ORDER, all_signature_genes, load_racle, load_kegg, immune_kegg

ss = st.session_state
MIN_GROUP_SAMPLES = 10

PALETTE = report.PALETTE
CELL_COLORS = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(CELL_ORDER)}
PAGES = ["Home", "Data & QC", "Immune Cells", "Immune Landscape", "Pathways", "Clinical Analysis", "ML Analysis", "Generate Report"]
DOWNSTREAM = ["est", "diag", "primary", "score", "groups", "group_method", "sil", "de", "de_args", "ora", "pscores", "pcompare",
               "assoc", "assoc_var", "km", "cox", "ml", "report_pdf", "report_zip"]


# ----------------------------------------------------------------------------- helpers
def reset_downstream():
    for k in DOWNSTREAM:
        ss.pop(k, None)


def dl_csv(df, name, label="Download CSV", key=None, index=True):
    st.download_button(label, df.to_csv(index=index).encode(), file_name=name, mime="text/csv", key=key or f"dl_{name}")


def need(*keys, msg):
    if any(ss.get(k) is None for k in keys):
        st.info(msg)
        return False
    return True


def plot(fig, **kw):
    fig.update_layout(template="simple_white", margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, **kw)


def primary_est():
    return ss["est"][ss["primary"]]


def is_fraction(name):
    return name != "ssGSEA" and not name.startswith("Consensus")


def merged():
    """Clinical table (matched samples) joined with immune estimates, score and group."""
    est = primary_est()
    df = est.copy()
    if ss.get("score") is not None:
        df["Immune score"] = ss["score"]
    if ss.get("groups") is not None:
        df["Immune group"] = ss["groups"]
    if ss.get("clin") is not None and len(ss["clin"]):
        df = ss["clin"].join(df, how="inner")
    return df


def group_options():
    opts = {}
    if ss.get("groups") is not None:
        opts["Immune group"] = ss["groups"]
    if ss.get("clin") is not None:
        for c in clin_mod.categorical_columns(ss["clin"]):
            opts[f"Clinical: {c}"] = ss["clin"][c].astype(str)
    return opts


def hex_rgba(h, a):
    h = h.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def load_racle_dataset():
    expr, facs = load_racle()
    ss["expr_raw"], ss["clin_raw"], ss["facs"] = expr.copy(), None, facs
    ss["source"] = "Racle et al. 2017, melanoma RNA-seq (GEO GSE93722)"
    ss["expr_sig"] = "racle"
    ss.pop("clin_sig", None)
    ss.pop("proc", None)
    reset_downstream()


@st.cache_data(show_spinner=False)
def cached_validate(raw, genes_as_rows):
    return qc.validate_expression(raw, genes_as_rows)


# ----------------------------------------------------------------------------- sidebar
def sidebar():
    st.sidebar.title("ImmuneMap")
    st.sidebar.caption("Bulk RNA-seq immune infiltration analysis")
    page = st.sidebar.radio("Navigation", PAGES, key="page")
    st.sidebar.divider()
    st.sidebar.caption("Progress")
    status = [
        ("Data loaded", ss.get("expr_raw") is not None),
        ("Preprocessed", ss.get("proc") is not None),
        ("Immune cells estimated", ss.get("est") is not None),
        ("Immune groups defined", ss.get("groups") is not None),
        ("Pathways", ss.get("ora") is not None),
        ("Clinical analysis", ss.get("km") is not None or ss.get("cox") is not None or ss.get("assoc") is not None),
        ("ML", ss.get("ml") is not None),
    ]
    for label, done in status:
        st.sidebar.write(("[x] " if done else "[ ] ") + label)
    st.sidebar.divider()
    st.sidebar.caption("Research and educational use only. Not for clinical decisions.")
    return page


# ----------------------------------------------------------------------------- pages
def page_home():
    st.title("ImmuneMap")
    st.subheader("An interactive bulk RNA-seq immune infiltration analysis platform")
    st.write("Upload a bulk RNA-seq expression matrix (and optional clinical data) and get an immune-cell profile, "
             "landscape, pathway view, clinical associations, interpretable ML and a downloadable report in one workflow.")

    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("**Workflow**")
        st.table(pd.DataFrame({
            "Step": ["1", "2", "3", "4", "5", "6"],
            "What happens": ["Upload expression + optional clinical data", "Validate, QC and preprocess",
                             "Estimate immune cells (deconvolution)", "Immune landscape and pathways",
                             "Clinical, survival and ML analysis", "Dashboard + downloadable report"],
            "Page": ["Data & QC", "Data & QC", "Immune Cells", "Immune Landscape / Pathways", "Clinical Analysis / ML Analysis", "Generate Report"],
        }).set_index("Step"))
    with c2:
        st.markdown("**Quick start**")
        st.write("**Real data only.** Upload a TCGA or GEO expression matrix (see Data & QC for how to get one with `get_tcga.py`). "
                 "To check the estimators, a small real benchmark is bundled: Racle et al. 2017 melanoma RNA-seq (4 samples) with FACS-measured cell fractions.")
        if st.button("Load Racle 2017 benchmark (real, 4 samples)", key="home_racle"):
            load_racle_dataset()
            st.success("Loaded. Go to Data & QC and click Run preprocessing.")
        st.caption("Input format: genes as rows, samples as columns, gene symbols (HGNC). CSV or TSV.")

    st.markdown("**Four-module architecture**")
    st.table(pd.DataFrame({
        "Module": ["1", "2", "3", "4"],
        "Component": ["Data Processing Engine", "Immune Estimation Engine", "Biological Interpretation Dashboard", "Prediction & Report Engine"],
        "Code": ["immunemap/qc.py", "immunemap/deconv.py", "immunemap/landscape.py, pathways.py", "immunemap/clinical.py, ml.py, report.py"],
        "Page(s)": ["Data & QC", "Immune Cells", "Immune Landscape, Pathways", "Clinical Analysis, ML Analysis, Generate Report"],
    }).set_index("Module"))

    with st.expander("Limitations"):
        for l in report.LIMITATIONS:
            st.write("- " + l)


def page_data():
    st.header("Data & QC")
    st.caption("Module 1: upload, validation, preprocessing and quality control")

    src = st.radio("Data source", ["Upload my own files (TCGA / GEO)", "Racle 2017 benchmark (real, 4 samples)"], horizontal=True, key="src_choice")
    if src.startswith("Racle"):
        if st.button("Load Racle 2017 benchmark", key="data_racle"):
            load_racle_dataset()
        st.caption("Real melanoma RNA-seq (TPM) from Racle et al., eLife 2017 (GSE93722) with FACS-measured fractions. Four samples are enough to benchmark "
                   "the estimators but too few for clustering, survival or ML.")
    else:
        with st.expander("How to get a real TCGA dataset"):
            st.markdown("Run this once in the VS Code terminal (needs internet). It downloads one TCGA cohort from the UCSC Xena GDC hub, "
                        "maps Ensembl IDs to gene symbols and writes two files you can upload here:")
            st.code("python get_tcga.py --project TCGA-SKCM --sample-types 06", language="bash")
            st.markdown("Upload `TCGA-SKCM_expression_log2tpm.csv` and `TCGA-SKCM_clinical.csv`, and choose **log2-transformed** below. "
                        "GEO datasets work too: use a TPM matrix with gene symbols as rows.")
        c1, c2 = st.columns(2)
        f = c1.file_uploader("Expression matrix (CSV / TSV)", type=["csv", "tsv", "txt", "tab"], key="up_expr")
        g = c2.file_uploader("Clinical metadata (optional)", type=["csv", "tsv", "txt", "tab"], key="up_clin")
        if f is not None:
            sig = (f.name, f.size)
            if ss.get("expr_sig") != sig:
                try:
                    ss["expr_raw"] = qc.read_table(f)
                    ss["expr_sig"], ss["source"] = sig, f.name
                    ss.pop("facs", None)
                    ss.pop("proc", None)
                    reset_downstream()
                except Exception as e:
                    st.error(f"Could not read the expression file: {e}")
        if g is not None:
            sig = (g.name, g.size)
            if ss.get("clin_sig") != sig:
                try:
                    ss["clin_raw"] = qc.read_table(g, index_col=None)
                    ss["clin_sig"] = sig
                    ss.pop("proc", None)
                    reset_downstream()
                except Exception as e:
                    st.error(f"Could not read the clinical file: {e}")

    raw = ss.get("expr_raw")
    if raw is None:
        st.info("Load a dataset to continue.")
        return

    st.subheader("1. Input settings and validation")
    c1, c2 = st.columns(2)
    orient = c1.radio("Matrix orientation", ["Genes are rows, samples are columns", "Samples are rows, genes are columns"], key="orient")
    itype = c2.radio("Values are", ["TPM / FPKM (linear)", "Raw counts", "log2-transformed"], key="itype")
    num, issues, vs = cached_validate(raw, orient.startswith("Genes"))
    for level, msg in issues:
        {"error": st.error, "warning": st.warning, "ok": st.success}[level](msg)
    if any(l == "error" for l, _ in issues):
        st.stop()
    m = st.columns(4)
    m[0].metric("Genes", f"{vs['genes']:,}")
    m[1].metric("Samples", vs["samples"])
    m[2].metric("Missing values", vs["missing"])
    m[3].metric("TIL10 genes found", vs["marker_overlap"])
    with st.expander("Preview (first 8 genes x 8 samples)"):
        st.dataframe(num.iloc[:8, :8])

    clin_raw = ss.get("clin_raw")
    id_col = None
    if clin_raw is not None:
        st.subheader("2. Clinical metadata")
        cols = list(clin_raw.columns)
        guess = next((i for i, c in enumerate(cols) if str(c).lower() in ("sample_id", "sample", "id", "barcode", "patient", "patient_id", "submitter_id")), 0)
        id_col = st.selectbox("Sample ID column", cols, index=guess, key="id_col")
        st.dataframe(clin_raw.head(5))

    st.subheader("3. Preprocessing")
    c1, c2, c3, c4 = st.columns(4)
    min_expr = c1.number_input("Min expression (linear)", 0.0, 100.0, 1.0, 0.5, key="min_expr")
    min_frac = c2.slider("In at least this fraction of samples", 0.0, 1.0, 0.2, 0.05, key="min_frac")
    max_missing = c3.slider("Max missing per gene", 0.0, 0.5, 0.2, 0.05, key="max_missing")
    norm = c4.selectbox("Normalisation", ["none", "rescale to 1e6 per sample", "quantile"], key="norm")
    if st.button("Run preprocessing", type="primary"):
        it = {"TPM / FPKM (linear)": "tpm", "Raw counts": "counts", "log2-transformed": "log2"}[itype]
        nm = {"none": "none", "rescale to 1e6 per sample": "rescale", "quantile": "quantile"}[norm]
        with st.spinner("Processing..."):
            reset_downstream()
            proc = qc.preprocess(num, it, min_expr, min_frac, max_missing, nm)
            ss["proc"] = proc
            ss["qc"] = qc.sample_qc(proc)
            if clin_raw is not None and id_col is not None:
                ss["clin"], ss["clin_info"] = qc.match_clinical(clin_raw, id_col, proc.log2.columns)
            else:
                ss["clin"], ss["clin_info"] = None, None

    proc = ss.get("proc")
    if proc is None:
        return
    st.divider()
    st.subheader("Results")
    t = st.tabs(["Summary", "Expression distribution", "Sample QC", "PCA", "Clinical match", "Download"])
    with t[0]:
        s = proc.stats
        m = st.columns(4)
        m[0].metric("Genes kept", f"{s['genes_out']:,}", f"{s['genes_out'] - s['genes_in']:,}")
        m[1].metric("Samples", s["samples"])
        m[2].metric("Markers retained", s["markers_kept"])
        m[3].metric("Flagged samples", int((ss["qc"]["flag"] != "").sum()))
        st.markdown("**Processing log**")
        for step in proc.steps:
            st.write("- " + step)
    with t[1]:
        cols = list(proc.log2.columns[:40])
        long = proc.log2[cols].melt(var_name="sample", value_name="log2(x+1)")
        plot(px.box(long, x="sample", y="log2(x+1)", points=False, title=f"Per-sample distribution (first {len(cols)} samples)",
                    color_discrete_sequence=[PALETTE[0]]))
        vals = proc.log2.values.ravel()
        plot(px.histogram(x=vals, nbins=60, labels={"x": "log2(x+1)"}, title="All values after preprocessing",
                          color_discrete_sequence=[PALETTE[0]]))
    with t[2]:
        q = ss["qc"]
        st.caption("Flags use a robust z-score (median/MAD) > 3.5 on detected genes, median expression, or PCA position.")
        plot(px.scatter(q.reset_index(names="sample"), x="detected_genes", y="median_log2", color=q["flag"].replace("", "ok").values,
                        hover_name="sample", title="Detected genes vs median expression"))
        st.dataframe(q)
        dl_csv(q, "sample_qc.csv", "Download sample QC")
    with t[3]:
        pcs, evr = qc.pca_scores(proc.log2)
        color_opts = ["None"] + (list(ss["clin"].columns) if ss.get("clin") is not None else [])
        col = st.selectbox("Colour by", color_opts, key="pca_color")
        d = pcs.copy()
        if col != "None":
            d[col] = ss["clin"][col].reindex(d.index).astype(str)
        plot(px.scatter(d.reset_index(names="sample"), x="PC1", y="PC2", color=None if col == "None" else col, hover_name="sample",
                        labels={"PC1": f"PC1 ({evr[0]:.0%})", "PC2": f"PC2 ({evr[1]:.0%})"}, title="PCA of samples (top 1000 variable genes)"))
    with t[4]:
        info = ss.get("clin_info")
        if info is None:
            st.info("No clinical data loaded. Clinical analysis will be unavailable.")
        else:
            m = st.columns(3)
            m[0].metric("Matched", f"{info['matched']} / {info['total_samples']}")
            m[1].metric("Expression-only samples", len(info["expr_only"]))
            m[2].metric("Clinical-only rows", len(info["clin_only"]))
            if info["matched"] == 0:
                st.error("No sample IDs match. Check the ID column and ID formatting (matching is exact, case-sensitive).")
            if info["expr_only"]:
                st.caption("Expression samples without clinical data: " + ", ".join(info["expr_only"][:15]) + (" ..." if len(info["expr_only"]) > 15 else ""))
            st.dataframe(ss["clin"].head(10))
    with t[5]:
        dl_csv(proc.linear, "clean_expression_linear.csv", "Clean expression (linear)")
        dl_csv(proc.log2, "clean_expression_log2.csv", "Clean expression (log2)")


def page_cells():
    st.header("Immune Cells")
    st.caption("Module 2: immune-cell estimation")
    if not need("proc", msg="Run preprocessing on the Data & QC page first."):
        return
    proc = ss["proc"]

    c1, c2 = st.columns([2, 3])
    methods = c1.multiselect("Methods", list(deconv.METHODS), default=list(deconv.METHODS), format_func=lambda m: deconv.METHODS[m], key="methods")
    sig_mode = c2.radio("Reference signature", ["quanTIseq TIL10 (published)", "Upload custom signature matrix"], horizontal=True, key="sig_mode")
    tumour = st.checkbox("Tumour data: drop genes quanTIseq flags as aberrantly expressed in tumours", True, key="tumour",
                         help="Removes 17 TIL10 genes (TIL10_TCGA_aberrant_immune_genes) that are expressed by tumour cells. Applies to the TIL10 signature only.")
    custom = None
    if sig_mode.startswith("Upload"):
        f = st.file_uploader("Signature matrix: genes as rows, cell types as columns, linear scale (e.g. TIL10 or LM22 if you have access)",
                             type=["csv", "tsv", "txt"], key="up_sig")
        if f is not None:
            custom = qc.read_table(f)
            st.caption(f"Loaded {custom.shape[0]} genes x {custom.shape[1]} cell types.")
    else:
        with st.expander("Signature coverage in your data"):
            try:
                st.dataframe(deconv.marker_coverage(proc.log2.index, tumour).set_index("cell type"))
            except ValueError as e:
                st.error(str(e))
            st.caption("TIL10 signature from quanTIseq (Finotello et al., Genome Medicine 2019). Gene symbols must match HGNC symbols.")

    if st.button("Run estimation", type="primary", disabled=not methods or (sig_mode.startswith("Upload") and custom is None)):
        est, diag = {}, {}
        try:
            with st.spinner("Estimating immune cells..."):
                for m in methods:
                    est[m], diag[m] = deconv.estimate(m, proc.linear, proc.log2, custom, tumour)
        except ValueError as e:
            st.error(str(e))
            return
        if len(est) >= 2:
            est["Consensus (mean z-score)"] = deconv.consensus(est)
        for k in ["score", "groups", "group_method", "sil", "de", "de_args", "ora", "pscores", "pcompare", "assoc", "assoc_var", "km", "cox", "ml", "report_pdf", "report_zip"]:
            ss.pop(k, None)
        ss["est"], ss["diag"] = est, diag
        ss["primary"] = "quanTIseq" if "quanTIseq" in est else ("nuSVR" if "nuSVR" in est else list(est)[0])
        ss["methods_run"] = methods

    if ss.get("est") is None:
        return
    est = ss["est"]
    names = list(est)
    default = names.index(ss["primary"]) if ss["primary"] in names else 0
    new_primary = st.selectbox("Primary estimate used for downstream analysis", names, index=default, key="primary_sel")
    if new_primary != ss["primary"]:
        ss["primary"] = new_primary
        for k in ["score", "groups", "de", "ora", "pscores", "pcompare", "assoc", "km", "cox", "ml", "report_pdf", "report_zip"]:
            ss.pop(k, None)
        st.rerun()
    name = ss["primary"]
    pe = est[name]
    frac = is_fraction(name)
    if not frac:
        st.caption("Enrichment scores and consensus z-scores are relative, within-cohort values, not cell fractions.")

    t = st.tabs(["Abundance matrix", "Stacked bars", "Heatmap", "Sample profile", "Cell-type comparison", "Method agreement"])
    with t[0]:
        st.dataframe(pe.round(4))
        dl_csv(pe, f"immune_estimates_{name.split()[0]}.csv", "Download this matrix")
        dfs = ss["diag"].get(name)
        if dfs is not None:
            st.caption("Model fit per sample (Pearson r between observed and fitted signature genes; low r means poor fit). "
                       "immune_signal (quanTIseq) = share of the signature-gene signal explained by immune cells, a rough proxy for immune content.")
            st.dataframe(dfs.round(3))
    with t[1]:
        rel = deconv.relative_view(pe, frac)
        order_by = rel.index
        if ss.get("score") is not None:
            order_by = ss["score"].sort_values().index
        elif "CD8+ T cells" in rel:
            order_by = rel.sort_values("CD8+ T cells").index
        long = rel.loc[order_by].reset_index(names="sample").melt(id_vars="sample", var_name="cell type", value_name="share")
        plot(px.bar(long, x="sample", y="share", color="cell type", color_discrete_map=CELL_COLORS, title="Per-sample immune composition",
                    category_orders={"sample": list(order_by)}))
        if not frac:
            st.caption("Enrichment scores were min-max scaled per cell type and normalised per sample for display only.")
    with t[2]:
        z = deconv.zscore_cols(pe).dropna(axis=1, how="all").fillna(0)
        order = landscape.leaf_order(z)
        fig = px.imshow(z.loc[order].T, aspect="auto", color_continuous_scale="RdBu_r", zmin=-3, zmax=3,
                        labels=dict(x="sample", y="", color="z-score"), title="Immune-cell z-scores (samples ordered by hierarchical clustering)")
        plot(fig)
    with t[3]:
        s = st.selectbox("Sample", list(pe.index), key="profile_sample")
        d = pd.DataFrame({"cell type": pe.columns, "sample": pe.loc[s].values, "cohort mean": pe.mean().values})
        fig = go.Figure()
        fig.add_bar(x=d["cell type"], y=d["sample"], name=s, marker_color=PALETTE[0])
        fig.add_scatter(x=d["cell type"], y=d["cohort mean"], name="cohort mean", mode="markers", marker=dict(color="black", symbol="diamond", size=9))
        fig.update_layout(title=f"Profile of {s}")
        plot(fig)
    with t[4]:
        opts = group_options()
        choice = st.selectbox("Group by", ["None"] + list(opts), key="cmp_group")
        long = pe.reset_index(names="sample").melt(id_vars="sample", var_name="cell type", value_name="value")
        if choice == "None":
            plot(px.box(long, x="cell type", y="value", points="all", color="cell type", color_discrete_map=CELL_COLORS, title="Distribution per cell type"))
        else:
            long["group"] = long["sample"].map(opts[choice]).astype(str)
            plot(px.box(long.dropna(subset=["group"]), x="cell type", y="value", color="group", title=f"Cell types by {choice}"))
        if choice == "None":
            st.caption("Immune-group and clinical groupings become available after the Immune Landscape step or when clinical data is loaded.")
    with t[5]:
        if len(ss["methods_run"]) < 2:
            st.info("Run at least two methods to compare them.")
        else:
            runs = {m: est[m] for m in ss["methods_run"]}
            ag = deconv.compare_methods(runs)
            ss["agreement"] = ag
            piv = ag.pivot(index="cell type", columns="pair", values="spearman")
            plot(px.imshow(piv, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, text_auto=".2f", aspect="auto",
                           title="Spearman correlation between methods (per cell type)"))
            st.caption("Low agreement is expected between an enrichment score (ssGSEA) and fraction-type methods; they measure different things. "
                       "With few samples these correlations are unstable.")
            c1, c2, c3 = st.columns(3)
            ma = c1.selectbox("Method X", list(runs), key="agr_a")
            mb = c2.selectbox("Method Y", [m for m in runs if m != ma], key="agr_b")
            cc = c3.selectbox("Cell type", list(pe.columns), key="agr_c")
            sc = pd.DataFrame({ma: runs[ma][cc], mb: runs[mb][cc]})
            plot(px.scatter(sc, x=ma, y=mb, hover_name=sc.index, trendline=None, title=f"{cc}: {ma} vs {mb}"))
        facs = ss.get("facs")
        if facs is not None:
            st.divider()
            st.markdown("**Benchmark against FACS (Racle et al. 2017, real data)**")
            st.caption("FACS fractions and estimates are both renormalised to sum to 1 over the four FACS-measured populations (B, CD4+ incl. Tregs, CD8+, NK) per sample. "
                       "Only 4 samples (16 points), so treat this as a sanity check, not a validation.")
            rows, benches = [], {}
            for m in ss["methods_run"]:
                b = deconv.benchmark_against_facs(est[m], facs)
                benches[m] = b
                rows.append({"method": m, **deconv.benchmark_summary(b)})
            st.dataframe(pd.DataFrame(rows).set_index("method").round(3))
            mb_ = st.selectbox("Show scatter for", list(benches), key="facs_method")
            b = benches[mb_]
            plot(px.scatter(b, x="FACS", y="estimate", color="cell type", symbol="sample", title=f"{mb_}: estimate vs FACS"))


def page_landscape():
    st.header("Immune Landscape")
    st.caption("Module 3: immune score, immune-infiltration groups, correlations")
    if not need("est", msg="Run immune-cell estimation first."):
        return
    pe, name = primary_est(), ss["primary"]
    st.write(f"Using primary estimate: **{name}**")
    if len(pe) < MIN_GROUP_SAMPLES:
        st.warning(f"Only {len(pe)} samples. Immune groups, clustering, pathway comparison, survival and ML need a real cohort "
                   f"(at least {MIN_GROUP_SAMPLES} samples, ideally 100+, e.g. a TCGA project). Only the correlation view is shown.")
        _corr_tab(pe)
        return

    c1, c2, c3 = st.columns(3)
    method = c1.selectbox("Grouping method", ["kmeans", "hierarchical", "score tertiles/median"], key="grp_method")
    k = c2.slider("Number of groups", 2, 5, 2, key="grp_k")
    if c3.button("Define groups", type="primary"):
        score = landscape.immune_score(pe)
        key = {"kmeans": "kmeans", "hierarchical": "hier", "score tertiles/median": "score"}[method]
        groups, sil = landscape.assign_groups(pe, score, key, k)
        ss["score"], ss["groups"], ss["sil"] = score, groups, sil
        ss["group_method"] = f"{method}, k = {k} on z-scored immune-cell estimates; groups ordered by immune score"
        for kk in ["de", "ora", "pscores", "pcompare", "assoc", "km", "cox", "ml", "report_pdf", "report_zip"]:
            ss.pop(kk, None)
    if ss.get("groups") is None:
        st.info("Click Define groups to compute the immune score and groups.")
        t = st.tabs(["Correlations"])
        with t[0]:
            _corr_tab(pe)
        return

    score, groups = ss["score"], ss["groups"]
    st.caption("Immune score = mean of per-cell-type z-scores across the cohort (relative within this dataset). Groups are data-driven and ordered by mean score.")
    t = st.tabs(["Groups & heatmap", "Immune score", "PCA", "Correlations", "Group summary"])
    gcols = {g: PALETTE[i % len(PALETTE)] for i, g in enumerate(groups.cat.categories)}
    with t[0]:
        m = st.columns(len(groups.cat.categories) + 1)
        for i, g in enumerate(groups.cat.categories):
            m[i].metric(g, int((groups == g).sum()))
        m[-1].metric("Silhouette", "n/a" if ss.get("sil") is None else f"{ss['sil']:.2f}")
        z = deconv.zscore_cols(pe).dropna(axis=1, how="all").fillna(0)
        order = landscape.leaf_order(z)
        pos = {s: i for i, s in enumerate(order)}
        cats = list(groups.cat.categories)
        order = sorted(order, key=lambda s: (cats.index(groups[s]), pos[s]))
        codes = [cats.index(groups[s]) for s in order]
        n = len(cats)
        cs = []
        for i, g in enumerate(cats):
            cs += [[i / n, gcols[g]], [(i + 1) / n, gcols[g]]]
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.06, 0.94], vertical_spacing=0.01)
        fig.add_trace(go.Heatmap(z=[codes], x=order, colorscale=cs, showscale=False, zmin=-0.5, zmax=n - 0.5,
                                 hovertext=[[groups[s] for s in order]], hoverinfo="text"), row=1, col=1)
        fig.add_trace(go.Heatmap(z=z.loc[order].T.values, x=order, y=list(z.columns), colorscale="RdBu_r", zmin=-3, zmax=3,
                                 colorbar=dict(title="z-score", len=0.8)), row=2, col=1)
        fig.update_yaxes(showticklabels=False, row=1, col=1)
        fig.update_xaxes(showticklabels=False)
        fig.update_layout(title="Samples grouped by immune infiltration (top bar = group)")
        plot(fig)
    with t[1]:
        d = pd.DataFrame({"sample": score.index, "score": score.values, "group": groups.astype(str).values}).sort_values("score")
        plot(px.bar(d, x="sample", y="score", color="group", color_discrete_map=gcols, title="Immune score per sample"))
        plot(px.box(d, x="group", y="score", points="all", color="group", color_discrete_map=gcols,
                    category_orders={"group": list(groups.cat.categories)}, title="Immune score by group"))
        dl_csv(pd.concat([score, groups], axis=1), "immune_score_groups.csv", "Download scores & groups")
    with t[2]:
        sc, evr, load = landscape.pca_immune(pe)
        d = sc.join(groups.astype(str).rename("group")).join(score)
        plot(px.scatter(d.reset_index(names="sample"), x="PC1", y="PC2", color="group", color_discrete_map=gcols, hover_name="sample",
                        labels={"PC1": f"PC1 ({evr[0]:.0%})", "PC2": f"PC2 ({evr[1]:.0%})"}, title="PCA of immune-cell features"))
        st.markdown("**Loadings**")
        st.dataframe(load.round(3))
        st.caption("UMAP is not included to keep installation light; PCA is shown instead.")
    with t[3]:
        _corr_tab(pe)
    with t[4]:
        gs = landscape.group_summary(pe, groups, score)
        ss["group_summary"] = gs
        st.dataframe(gs.round(3))
        dl_csv(gs, "group_summary.csv", "Download group summary")


def _corr_tab(pe):
    rho, pv = landscape.cell_correlation(pe)
    ss["corr"] = rho
    plot(px.imshow(rho, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, text_auto=".2f", aspect="auto", title="Spearman correlation between immune-cell estimates"))
    with st.expander("p-values"):
        st.dataframe(pv.round(4))


def page_pathways():
    st.header("Pathways")
    st.caption("Module 3: differential expression and pathway analysis")
    if not need("groups", msg="Define immune groups on the Immune Landscape page first."):
        return
    proc, groups = ss["proc"], ss["groups"]
    cats = list(groups.cat.categories)
    c1, c2, c3 = st.columns(3)
    high = c1.selectbox("Group A (numerator)", cats, index=len(cats) - 1, key="de_a")
    low = c2.selectbox("Group B (reference)", [c for c in cats if c != high], key="de_b")
    excl = c3.checkbox("Exclude cell-type signature genes", value=True, key="de_excl",
                       help="The groups were defined from signature-gene-based estimates, so these genes would trivially come out on top.")
    c1, c2, c3 = st.columns(3)
    lfc = c1.number_input("log2 fold-change cut-off", 0.0, 5.0, 0.5, 0.1, key="de_lfc")
    fdr = c2.number_input("FDR cut-off", 0.001, 0.5, 0.05, 0.01, key="de_fdr")
    imm_only = c3.checkbox("Immune-related KEGG sets only", True, key="imm_only",
                           help="Restricts testing to immune-related KEGG pathways (smaller multiple-testing burden). Untick to test all 186 KEGG sets.")
    if st.button("Run pathway analysis", type="primary"):
        de = pathways.differential_expression(proc.log2, groups, high, low, excl)
        up = de[(de["log2FC"] > lfc) & (de["FDR"] < fdr)].index
        ss["de"] = de
        ss["de_args"] = dict(high=high, low=low, excl=excl, lfc=lfc, fdr=fdr, n_up=len(up))
        sets = immune_kegg() if imm_only else load_kegg()
        ss["ora"] = pathways.ora(up, de.index, sets)
        ss["pscores"] = pathways.pathway_scores(proc.log2, sets)
        ss["pcompare"] = pathways.compare_scores(ss["pscores"], groups, ss["score"])
        for k in ["report_pdf", "report_zip"]:
            ss.pop(k, None)
    if ss.get("de") is None:
        return
    de, args = ss["de"], ss["de_args"]
    t = st.tabs(["Differential expression", "Over-representation", "Pathway activity", "Enrichr (optional, online)"])
    with t[0]:
        m = st.columns(3)
        m[0].metric("Genes tested", f"{len(de):,}")
        m[1].metric(f"Up in {args['high']}", args["n_up"])
        m[2].metric(f"Down in {args['high']}", int(((de['log2FC'] < -args['lfc']) & (de['FDR'] < args['fdr'])).sum()))
        d = de.reset_index()
        d["significant"] = np.where((d["FDR"] < args["fdr"]) & (d["log2FC"].abs() > args["lfc"]), "yes", "no")
        d["-log10 p"] = -np.log10(d["p"].clip(lower=1e-300))
        plot(px.scatter(d, x="log2FC", y="-log10 p", color="significant", hover_name="gene",
                        color_discrete_map={"yes": PALETTE[3], "no": "#BBBBBB"}, title=f"{args['high']} vs {args['low']}"))
        st.dataframe(de.head(200).round(4))
        dl_csv(de, "differential_expression.csv", "Download full DE table")
    with t[1]:
        o = ss["ora"]
        st.caption("Hypergeometric test of up-regulated genes against MSigDB KEGG gene sets (c2.cp.kegg v7.5.1); background = all tested genes; FDR over the sets tested.")
        if o is None or o.empty:
            st.info("No pathway had enough genes in the data.")
        else:
            d = o.copy()
            d["-log10 FDR"] = -np.log10(d["FDR"].clip(lower=1e-300))
            plot(px.bar(d.sort_values("-log10 FDR"), x="-log10 FDR", y="pathway", orientation="h", color_discrete_sequence=[PALETTE[0]], title="Over-represented pathways"))
            st.dataframe(o.round(4))
            dl_csv(o, "pathway_ora.csv", "Download", index=False)
    with t[2]:
        ps, pc = ss["pscores"], ss["pcompare"]
        st.caption("Pathway activity per sample = mean z-score of the pathway's genes. Heatmap shows the group mean.")
        top_p = pc["pathway"].head(25)
        gm = ps[top_p].groupby(groups, observed=True).mean().T
        plot(px.imshow(gm, color_continuous_scale="RdBu_r", color_continuous_midpoint=0, aspect="auto", text_auto=".2f", title="Mean pathway activity by immune group (top 25 by Kruskal-Wallis p)"))
        st.dataframe(pc.round(4))
        pick = st.selectbox("Pathway", list(ps.columns), key="path_pick")
        d = pd.DataFrame({"activity": ps[pick], "group": groups.astype(str)})
        plot(px.box(d, x="group", y="activity", points="all", color="group", category_orders={"group": list(groups.cat.categories)}, title=pick))
        dl_csv(ps, "pathway_scores.csv", "Download pathway scores")
    with t[3]:
        st.write("Sends your up-regulated gene list to the Enrichr web service through gseapy (needs internet and `pip install gseapy`). Lets you test libraries not bundled here, e.g. MSigDB Hallmark (interferon response) or GO.")
        lib = st.selectbox("Gene-set library", ["MSigDB_Hallmark_2020", "GO_Biological_Process_2023", "Reactome_2022"], key="enrichr_lib")
        if st.button("Run Enrichr"):
            try:
                import gseapy as gp
                up = de[(de["log2FC"] > args["lfc"]) & (de["FDR"] < args["fdr"])].index.tolist()
                if len(up) < 5:
                    st.warning("Fewer than 5 up-regulated genes; relax the cut-offs.")
                else:
                    res = gp.enrichr(gene_list=up, gene_sets=[lib], organism="human", outdir=None).results
                    st.dataframe(res[["Term", "Overlap", "P-value", "Adjusted P-value", "Genes"]].head(25))
            except ImportError:
                st.error("gseapy is not installed. Run: pip install gseapy")
            except Exception as e:
                st.error(f"Enrichr request failed: {e}")


def page_clinical():
    st.header("Clinical Analysis")
    st.caption("Module 4: immune features vs clinical variables and survival")
    if not need("est", msg="Run immune-cell estimation first."):
        return
    if ss.get("clin") is None or len(ss["clin"]) < 5:
        st.info("Clinical data with at least 5 matched samples is required. Load it on the Data & QC page and re-run preprocessing.")
        return
    df = merged()
    cell_cols = list(primary_est().columns)
    clin_cols = [c for c in ss["clin"].columns]
    feat_cols = cell_cols + (["Immune score"] if "Immune score" in df else [])
    t = st.tabs(["Associations", "Kaplan-Meier", "Cox regression"])

    with t[0]:
        cats = clin_mod.categorical_columns(df[clin_cols + (["Immune group"] if "Immune group" in df else [])])
        if not cats:
            st.info("No categorical clinical variables found.")
        else:
            var = st.selectbox("Clinical variable", cats, key="assoc_var_sel")
            if st.button("Test associations", key="assoc_btn"):
                ss["assoc"] = clin_mod.association(df, feat_cols, var)
                ss["assoc_var"] = var
                ss.pop("report_pdf", None)
            if ss.get("assoc") is not None and ss.get("assoc_var") == var:
                a = ss["assoc"]
                st.dataframe(a.round(4))
                st.caption("Mann-Whitney U (2 groups) or Kruskal-Wallis (3+), Benjamini-Hochberg FDR across cell types. Associations only; no causal claim.")
                cell = st.selectbox("Plot cell type", feat_cols, index=feat_cols.index(a.iloc[0]["cell type"]), key="assoc_cell")
                d = df[[var, cell]].dropna()
                d[var] = d[var].astype(str)
                plot(px.box(d.sort_values(var), x=var, y=cell, points="all", color=var, title=f"{cell} by {var}"))

    with t[1]:
        num_cols = [c for c in clin_cols if pd.api.types.is_numeric_dtype(ss["clin"][c])]
        if len(num_cols) < 2:
            st.info("Survival analysis needs a numeric time column and an event column.")
        else:
            c1, c2, c3 = st.columns(3)
            tcol = c1.selectbox("Time column", num_cols, index=next((i for i, c in enumerate(num_cols) if "time" in c.lower() or "month" in c.lower() or "day" in c.lower() or "os" in c.lower()), 0), key="km_t")
            ecol = c2.selectbox("Event column (1 = event)", clin_cols, index=next((i for i, c in enumerate(clin_cols) if "event" in c.lower() or "status" in c.lower()), 0), key="km_e")
            how = c3.selectbox("Group samples by", ["Immune group", "High/low split: Immune score"] + [f"High/low split: {c}" for c in cell_cols] + [f"Clinical: {c}" for c in clin_mod.categorical_columns(ss["clin"])], key="km_by")
            pct = 50
            if how.startswith("High/low"):
                pct = st.slider("Cut-off percentile (above = high)", 10, 90, 50, 5, key="km_pct")
            ci = st.checkbox("Show 95% CI", True, key="km_ci")
            if how == "Immune group" and "Immune group" not in df:
                st.info("Define immune groups on the Immune Landscape page, or choose another grouping.")
            elif st.button("Run Kaplan-Meier", type="primary"):
                ev = clin_mod.coerce_event(df[ecol])
                if how == "Immune group":
                    g = df["Immune group"].astype(str)
                elif how.startswith("High/low"):
                    col = how.split(": ", 1)[1]
                    cut = df[col].quantile(pct / 100)
                    g = pd.Series(np.where(df[col] > cut, "High", "Low"), index=df.index)
                else:
                    g = df[how.split(": ", 1)[1]].astype(str)
                curves, summ, p = clin_mod.km_analysis(df[tcol], ev, g)
                ss["km"] = dict(curves=curves, summary=summ, p=p, label=how, ci=ci)
                ss.pop("report_pdf", None)
            km = ss.get("km")
            if km:
                fig = go.Figure()
                for i, (g, c) in enumerate(km["curves"].items()):
                    col = PALETTE[i % len(PALETTE)]
                    fig.add_scatter(x=c["t"], y=c["s"], mode="lines", line=dict(shape="hv", color=col, width=2), name=g, legendgroup=g)
                    if ci:
                        fig.add_scatter(x=np.r_[c["t"], c["t"][::-1]], y=np.r_[c["hi"], c["lo"][::-1]], fill="toself", fillcolor=hex_rgba(col, 0.12),
                                        line=dict(width=0), hoverinfo="skip", showlegend=False, legendgroup=g)
                    if len(c["cens_t"]):
                        fig.add_scatter(x=c["cens_t"], y=c["cens_s"], mode="markers", marker=dict(symbol="line-ns-open", color=col, size=8),
                                        showlegend=False, legendgroup=g, hoverinfo="skip")
                fig.update_layout(title=f"Kaplan-Meier: {km['label']} (log-rank p = {km['p']:.3g})", xaxis_title="time", yaxis_title="survival probability", yaxis_range=[0, 1.02])
                plot(fig)
                st.dataframe(km["summary"], hide_index=True)
                if km["summary"]["events"].sum() < 10:
                    st.warning("Fewer than 10 events in total; the log-rank test has little power.")

    with t[2]:
        num_cols = [c for c in clin_cols if pd.api.types.is_numeric_dtype(ss["clin"][c])]
        if len(num_cols) < 2:
            st.info("Cox regression needs a numeric time column and an event column.")
        else:
            c1, c2 = st.columns(2)
            tcol = c1.selectbox("Time column", num_cols, key="cx_t", index=next((i for i, c in enumerate(num_cols) if "time" in c.lower() or "month" in c.lower() or "os" in c.lower()), 0))
            ecol = c2.selectbox("Event column", clin_cols, key="cx_e", index=next((i for i, c in enumerate(clin_cols) if "event" in c.lower() or "status" in c.lower()), 0))
            imm = st.multiselect("Immune covariates", feat_cols, default=["Immune score"] if "Immune score" in feat_cols else feat_cols[:1], key="cx_imm")
            cl = st.multiselect("Clinical covariates (categorical ones are one-hot encoded)", [c for c in clin_cols if c not in (tcol, ecol)], key="cx_cl")
            c1, c2 = st.columns(2)
            std = c1.checkbox("Standardise immune covariates (HR per 1 SD)", True, key="cx_std")
            pen = c2.number_input("Ridge penalty", 0.0, 1.0, 0.05, 0.01, key="cx_pen")
            if st.button("Fit Cox model", type="primary"):
                try:
                    res, info = clin_mod.cox_analysis(df, tcol, ecol, imm, cl, std, pen)
                    ss["cox"] = dict(res=res, info=info)
                    ss.pop("report_pdf", None)
                except Exception as e:
                    st.error(f"Cox model failed: {e}")
            cox = ss.get("cox")
            if cox:
                r, info = cox["res"], cox["info"]
                m = st.columns(4)
                m[0].metric("Samples", info["n"]); m[1].metric("Events", info["events"])
                m[2].metric("Concordance", f"{info['concordance']:.2f}"); m[3].metric("Events per covariate", f"{info['epv']:.1f}")
                if info["epv"] < 10:
                    st.warning("Fewer than ~10 events per covariate: estimates are unstable. Use fewer covariates.")
                fig = go.Figure(go.Scatter(x=r["HR"], y=r["covariate"], mode="markers", marker=dict(color=PALETTE[0], size=9),
                                           error_x=dict(type="data", symmetric=False, array=r["HR upper 95%"] - r["HR"], arrayminus=r["HR"] - r["HR lower 95%"])))
                fig.add_vline(x=1, line_width=1, line_color="black")
                fig.update_xaxes(type="log", title="hazard ratio (95% CI)")
                fig.update_layout(title="Cox proportional hazards")
                plot(fig)
                st.dataframe(r.round(4), hide_index=True)
                st.caption("Proportional-hazards assumption is not tested here. Report as association.")


def page_ml():
    st.header("ML Analysis")
    st.caption("Module 4: interpretable classification")
    if not need("est", msg="Run immune-cell estimation first."):
        return
    proc = ss["proc"]
    df = merged()
    targets = {}
    if "Immune group" in df:
        targets["Immune group"] = df["Immune group"].astype(str)
    if ss.get("clin") is not None:
        for c in clin_mod.categorical_columns(ss["clin"]):
            targets[c] = ss["clin"][c].astype(str)
    if not targets:
        st.info("Define immune groups (Immune Landscape) or load clinical data with a categorical variable to create a prediction task.")
        return
    c1, c2 = st.columns(2)
    target = c1.selectbox("Prediction target", list(targets), key="ml_target")
    fs = c2.selectbox("Features", ["Immune-cell estimates", "Top variable genes", "Both"], index=2, key="ml_fs")
    y = targets[target]
    y = y[y.map(y.value_counts()) >= 5]
    st.caption("Class counts: " + ", ".join(f"{k}: {v}" for k, v in y.value_counts().items()))
    c1, c2, c3 = st.columns(3)
    n_genes = c1.slider("Number of variable genes", 10, 200, 50, 10, key="ml_ng", disabled=fs == "Immune-cell estimates")
    folds = c2.slider("CV folds", 3, 10, 5, key="ml_k")
    models = c3.multiselect("Models", ml_mod.MODELS, default=ml_mod.MODELS, key="ml_models")
    excl = st.checkbox("Exclude cell-type signature genes from gene features", True, key="ml_excl")
    warn = None
    if target == "Immune group" and fs != "Top variable genes":
        warn = "The target (immune group) was derived from the same immune-cell features, so performance is circular and inflated."
        st.warning(warn)
    elif target == "Immune group" and not excl:
        warn = "Signature genes drive the immune-cell estimates that define the groups, so including them inflates performance."
        st.warning(warn)
    if y.nunique() < 2 or len(y) < 20:
        st.warning("Need at least 2 classes with 5+ samples each and 20+ samples in total.")
        return
    if st.button("Train and evaluate", type="primary", disabled=not models):
        with st.spinner("Cross-validating..."):
            key = {"Immune-cell estimates": "immune", "Top variable genes": "genes", "Both": "both"}[fs]
            X = ml_mod.build_features(primary_est(), proc.log2, key, n_genes, all_signature_genes() if excl else [])
            X = X.loc[y.index]
            out, classes, yi, ns = ml_mod.cross_validate_models(X, y, models, folds)
            perf = ml_mod.summarise(out)
            best = perf["mean"]["balanced accuracy"].idxmax()
            imp, imp_method = ml_mod.feature_importance(best, X, yi)
            ss["ml"] = dict(target=target, feature_desc=fs.lower(), n_features=X.shape[1], n=len(y), n_splits=ns, perf=perf, out=out,
                            classes=classes, best_model=best, importance=imp, importance_method=imp_method, warning=warn,
                            has_roc=len(classes) == 2)
            ss.pop("report_pdf", None)
    r = ss.get("ml")
    if not r:
        return
    st.divider()
    st.subheader(f"Results: {r['target']} ({r['n']} samples, {r['n_features']} features, {r['n_splits']}-fold CV)")
    mean, sd = r["perf"]["mean"], r["perf"]["sd"]
    show = mean.round(3).astype(str) + " +/- " + sd.round(3).astype(str)
    st.dataframe(show)
    long = mean.reset_index(names="model").melt(id_vars="model", var_name="metric", value_name="value")
    plot(px.bar(long[long["metric"] != "MCC"], x="metric", y="value", color="model", barmode="group", color_discrete_sequence=PALETTE, title="Cross-validated metrics (fold mean)"))
    st.caption("Accuracy alone can mislead with imbalanced classes, so balanced accuracy, macro F1, MCC and ROC AUC are reported.")
    t = st.tabs(["Confusion matrix", "ROC curve", "Feature importance"])
    with t[0]:
        mname = st.selectbox("Model", list(r["out"]), index=list(r["out"]).index(r["best_model"]), key="ml_cm_model")
        cm = pd.DataFrame(r["out"][mname]["cm"], index=[f"true {c}" for c in r["classes"]], columns=[f"pred {c}" for c in r["classes"]])
        plot(px.imshow(cm, text_auto=True, color_continuous_scale="Blues", title=f"{mname}: out-of-fold predictions"))
    with t[1]:
        if not r["has_roc"]:
            st.info("ROC curve is shown for binary targets only. Multiclass AUC is reported as one-vs-rest macro average.")
        else:
            fig = go.Figure()
            for i, (m, res) in enumerate(r["out"].items()):
                fpr, tpr = res["roc"]
                fig.add_scatter(x=fpr, y=tpr, mode="lines", name=f"{m} (AUC {mean.loc[m, 'ROC AUC']:.2f})", line=dict(color=PALETTE[i]))
            fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dot", color="grey"), showlegend=False)
            fig.update_layout(xaxis_title="false positive rate", yaxis_title="true positive rate", title="Out-of-fold ROC")
            plot(fig)
    with t[2]:
        imp = r["importance"].head(20).iloc[::-1]
        st.caption(f"Model: {r['best_model']} (best balanced accuracy), fitted on all samples. Method: {r['importance_method']}.")
        plot(px.bar(x=imp.values, y=imp.index, orientation="h", labels={"x": r["importance_method"], "y": ""}, color_discrete_sequence=[PALETTE[0]], title="Top features"))
        dl_csv(r["importance"].rename("importance").to_frame(), "feature_importance.csv", "Download importance")
    st.warning("Cross-validation on one cohort is not independent validation. Validate on an external dataset (e.g. GEO) before drawing general conclusions.")


def build_results():
    R = dict(proc=ss.get("proc"), qc=ss.get("qc"), source=ss.get("source"))
    if ss.get("clin_info"):
        R["clin_matched"] = f"{ss['clin_info']['matched']} / {ss['clin_info']['total_samples']}"
    if ss.get("est") is not None:
        R.update(est=primary_est(), primary_name=ss["primary"], is_fraction=is_fraction(ss["primary"]),
                 methods=ss.get("methods_run", []), agreement=ss.get("agreement") if len(ss.get("methods_run", [])) > 1 else None)
    for k in ["iis", "groups", "de", "ora", "km", "cox", "ml", "assoc", "assoc_var", "group_method", "group_summary", "corr"]:
        src = {"iis": "score"}.get(k, k)
        if ss.get(src) is not None:
            R[k] = ss[src]
    return R


def page_report():
    st.header("Generate Report")
    st.caption("Module 4: automated PDF report and results bundle")
    if not need("proc", msg="Run preprocessing first."):
        return
    R = build_results()
    avail = pd.DataFrame({"Section": ["Dataset summary & QC", "Immune-cell composition", "Immune landscape", "Pathway analysis", "Clinical associations", "Survival (KM)", "Cox regression", "Machine learning"],
                          "Included": ["yes", "yes" if "est" in R else "no", "yes" if "groups" in R else "no", "yes" if "ora" in R else "no",
                                       "yes" if "assoc" in R else "no", "yes" if "km" in R else "no", "yes" if "cox" in R else "no", "yes" if "ml" in R else "no"]}).set_index("Section")
    st.table(avail)
    st.caption("Sections appear when the corresponding analysis has been run. Go back and run the missing ones to include them.")
    if st.button("Generate report", type="primary"):
        with st.spinner("Building figures and PDF..."):
            figs = report.collect_figures(R)
            tables = {"clean_expression_log2": R["proc"].log2}
            if "est" in R:
                tables["immune_estimates"] = R["est"]
            if "groups" in R:
                tables["immune_score_groups"] = pd.concat([ss["score"], ss["groups"]], axis=1)
            if "de" in R:
                tables["differential_expression"] = R["de"]
            if "ora" in R:
                tables["pathway_ora"] = R["ora"]
            if "km" in R:
                tables["km_summary"] = R["km"]["summary"]
            if "cox" in R:
                tables["cox"] = R["cox"]["res"]
            if "ml" in R:
                tables["ml_performance"] = R["ml"]["perf"]["mean"]
                tables["ml_feature_importance"] = R["ml"]["importance"].rename("importance").to_frame()
            ss["report_pdf"] = report.build_pdf(R, figs)
            ss["report_zip"] = report.build_zip(R, figs, tables)
            ss["report_findings"] = report.key_findings(R)
    if ss.get("report_pdf"):
        st.success("Report ready.")
        c1, c2 = st.columns(2)
        c1.download_button("Download PDF report", ss["report_pdf"], "immunemap_report.pdf", "application/pdf")
        c2.download_button("Download figures + tables (ZIP)", ss["report_zip"], "immunemap_results.zip", "application/zip")
        st.markdown("**Key findings in this report**")
        for f in ss.get("report_findings", []):
            st.write("- " + f)


PAGE_FUNCS = {"Home": page_home, "Data & QC": page_data, "Immune Cells": page_cells, "Immune Landscape": page_landscape,
              "Pathways": page_pathways, "Clinical Analysis": page_clinical, "ML Analysis": page_ml, "Generate Report": page_report}

PAGE_FUNCS[sidebar()]()

"""Download one real TCGA cohort from the UCSC Xena GDC hub and write ImmuneMap-ready files.

    python get_tcga.py --project TCGA-SKCM --sample-types 06     (metastatic melanoma)
    python get_tcga.py --project TCGA-LUAD                       (primary tumours, sample type 01)

Outputs (in --out, default ./data_tcga):
    <project>_expression_log2tpm.csv   genes (HGNC symbols) x samples, log2(TPM + 1)  -> choose "log2-transformed" in the app
    <project>_clinical.csv             sample_id, OS_months, OS_event (+ stage / age / gender when available)

Source: GDC TCGA data re-processed with the STAR pipeline, hosted at https://xenabrowser.net (UCSC Xena GDC hub).
NOTE: this script needs internet access. If a download fails, open https://xenabrowser.net/datapages/ , pick
"GDC TCGA <cancer> (<code>)", and download the same files manually ("STAR - TPM", "Survival data", "Phenotype");
then upload them in the app. File names on the hub can change, which is why the base URL is configurable.
"""
import argparse
import gzip
import io
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "https://gdc-hub.s3.us-east-1.amazonaws.com/download/"
PROBEMAP = "gencode.v36.annotation.gtf.gene.probemap"


def fetch(url, dest: Path):
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  using cached {dest.name}")
        return dest
    print(f"  downloading {url}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ImmuneMap/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
    except Exception as e:
        dest.unlink(missing_ok=True)
        sys.exit(f"Download failed: {e}\nTry the manual route described at the top of this script.")
    return dest


def read_tsv(path: Path, **kw):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        return pd.read_csv(f, sep="\t", **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True, help="e.g. TCGA-SKCM, TCGA-LUAD, TCGA-BRCA")
    ap.add_argument("--sample-types", default="01", help="comma list of TCGA sample-type codes (01 primary, 06 metastatic)")
    ap.add_argument("--out", default="data_tcga")
    ap.add_argument("--base-url", default=BASE)
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(exist_ok=True, parents=True)
    cache = out / "raw"; cache.mkdir(exist_ok=True)
    p = a.project
    print("Downloading...")
    f_expr = fetch(f"{a.base_url}{p}.star_tpm.tsv.gz", cache / f"{p}.star_tpm.tsv.gz")
    f_surv = fetch(f"{a.base_url}{p}.survival.tsv.gz", cache / f"{p}.survival.tsv.gz")
    f_clin = fetch(f"{a.base_url}{p}.clinical.tsv.gz", cache / f"{p}.clinical.tsv.gz")
    f_map = fetch(f"{a.base_url}{PROBEMAP}", cache / PROBEMAP)

    print("Reading expression (this can take a minute)...")
    expr = read_tsv(f_expr, index_col=0)  # Xena values are log2(TPM + 1)
    codes = {c.strip() for c in a.sample_types.split(",")}
    keep = [c for c in expr.columns if c.split("-")[3][:2] in codes]
    if not keep:
        sys.exit(f"No samples with sample-type code(s) {codes}. Example column: {expr.columns[0]}")
    expr = expr[keep]
    # one vial per patient: keep the first
    patient = pd.Series([c[:12] for c in expr.columns], index=expr.columns)
    expr = expr.loc[:, ~patient.duplicated()]

    pm = read_tsv(f_map, index_col=0)
    name_col = "gene" if "gene" in pm.columns else pm.columns[0]
    sym = pm[name_col].reindex(expr.index)
    ok = sym.notna() & ~sym.astype(str).str.startswith("ENSG")
    expr = expr[ok.values]
    expr.index = sym[ok].astype(str).str.upper().values
    expr = expr.groupby(level=0).mean()  # duplicate symbols: average (in log space)
    expr.index.name = "gene"
    expr.to_csv(out / f"{p}_expression_log2tpm.csv", float_format="%.4f")
    print(f"Expression: {expr.shape[0]} genes x {expr.shape[1]} samples")

    surv = read_tsv(f_surv)
    sid = "sample" if "sample" in surv.columns else surv.columns[0]
    surv = surv.set_index(sid)
    clin = pd.DataFrame(index=expr.columns)
    clin["OS_months"] = (pd.to_numeric(surv.get("OS.time"), errors="coerce").reindex(clin.index) / 30.44).round(2)
    clin["OS_event"] = pd.to_numeric(surv.get("OS"), errors="coerce").reindex(clin.index)
    if clin["OS_months"].isna().all():  # try patient-level match
        s2 = surv.copy(); s2.index = [str(i)[:12] for i in s2.index]
        pid = [c[:12] for c in clin.index]
        clin["OS_months"] = (pd.to_numeric(s2.get("OS.time"), errors="coerce").reindex(pid).values / 30.44).round(2)
        clin["OS_event"] = pd.to_numeric(s2.get("OS"), errors="coerce").reindex(pid).values

    try:
        ph = read_tsv(f_clin)
        key = "sample" if "sample" in ph.columns else ph.columns[0]
        ph = ph.drop_duplicates(key).set_index(key)
        for want, pats in {"stage": ["ajcc_pathologic_stage", "pathologic_stage"], "gender": ["gender"],
                           "age_days": ["age_at_diagnosis", "age_at_index"]}.items():
            col = next((c for c in ph.columns if any(c.startswith(x) for x in pats)), None)
            if col is not None:
                clin[want] = ph[col].reindex(clin.index).values
        if "age_days" in clin:
            a_ = pd.to_numeric(clin["age_days"], errors="coerce")
            clin["age_years"] = (a_ / 365.25).round(1) if a_.median() > 200 else a_
            clin = clin.drop(columns="age_days")
    except Exception as e:
        print(f"  (clinical phenotype columns skipped: {e})")

    clin.index.name = "sample_id"
    clin = clin.dropna(subset=["OS_months", "OS_event"], how="all")
    clin.reset_index().to_csv(out / f"{p}_clinical.csv", index=False)
    print(f"Clinical: {len(clin)} samples with survival data; columns: {', '.join(clin.columns)}")
    print(f"\nDone. Upload the two files from {out.resolve()} in the app (expression: log2-transformed).")


if __name__ == "__main__":
    main()

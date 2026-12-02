# ImmuneMap

Interactive bulk RNA-seq immune infiltration analysis (Streamlit). No simulated data: every reference and every dataset is published.

## Run it in VS Code
```
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```
If the app shows an error, copy the **full traceback** from the terminal.

## Get a real cohort (TCGA)
```
python get_tcga.py --project TCGA-SKCM --sample-types 06
```
Writes `data_tcga/TCGA-SKCM_expression_log2tpm.csv` and `..._clinical.csv` (UCSC Xena GDC hub, needs internet).
Upload both on **Data & QC**, choose **log2-transformed**. Other projects: `TCGA-LUAD`, `TCGA-BRCA`, ... (primary tumours: omit `--sample-types`).
GEO works too: any matrix with HGNC gene symbols as rows and TPM (or counts/log2) values.

## What is real in this project
| Item | Source |
| --- | --- |
| Immune signature (TIL10), mRNA scaling, gene exclusion lists | quanTIseq, Finotello et al., Genome Medicine 2019 (via the immunedeconv repo) |
| Pathway gene sets | MSigDB c2.cp.kegg v7.5.1 |
| Benchmark data | Racle et al., eLife 2017 (GEO GSE93722): melanoma RNA-seq + FACS fractions (4 samples) |
| Cohort data | TCGA / GEO, downloaded by you |

## Code layout (four modules)
| Module | File(s) | Page(s) |
| --- | --- | --- |
| 1. Data processing | `immunemap/qc.py` | Data & QC |
| 2. Immune estimation | `immunemap/deconv.py`, `signatures.py` | Immune Cells |
| 3. Interpretation | `immunemap/landscape.py`, `pathways.py` | Immune Landscape, Pathways |
| 4. Prediction & report | `immunemap/clinical.py`, `ml.py`, `report.py` | Clinical, ML, Report |

## Limitations to state in your documentation
- The three estimators are Python re-implementations of the quanTIseq, CIBERSORT and ssGSEA ideas using the published TIL10 signature. They are not the original software. Compare against the official tools before publishing.
- The Racle benchmark has only 4 samples. It is a sanity check, not a validation.
- Immune groups come from the immune estimates, so predicting them from the same features is circular (the ML page warns).
- Clustering, survival and ML need a real cohort (100+ samples). The app blocks them below 10 samples.
- `get_tcga.py` and the optional Enrichr tab need internet and were not run in the build environment.
- UMAP and PPI network analysis (optional in the brief) are not included.
- Research and educational use only.

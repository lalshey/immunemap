# ImmuneMap

Interactive web app for bulk RNA-seq immune infiltration analysis, built with Streamlit. Upload an expression matrix and optional clinical data to get immune-cell estimates, immune groups, pathway analysis, survival analysis, ML classification and a downloadable PDF report. All reference data and datasets are published, none are simulated.

## Features
- Validation, QC and preprocessing (none / rescale / quantile normalisation)
- Immune-cell estimation (quanTIseq-style, nuSVR, ssGSEA, consensus), custom signature upload, method agreement and FACS benchmark
- Immune score and infiltration groups (k-means, hierarchical, score split)
- Differential expression, KEGG over-representation, pathway activity scores, optional Enrichr
- Clinical associations, Kaplan-Meier and Cox survival analysis
- Cross-validated ML classification with feature importance
- PDF report and ZIP of figures and tables

## Run locally
```
git clone https://github.com/lalshey/immunemap.git
cd immunemap
python -m venv .venv
.venv\Scripts\activate          # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

## Get a real cohort (TCGA)
```
python get_tcga.py --project TCGA-SKCM --sample-types 06
```
Writes `data_tcga/TCGA-SKCM_expression_log2tpm.csv` and `..._clinical.csv` (UCSC Xena GDC hub, needs internet).
Upload both on **Data & QC** and choose **log2-transformed**. Other projects: `TCGA-LUAD`, `TCGA-BRCA`, etc. (for primary tumours, omit `--sample-types`).
GEO works too: any matrix with HGNC gene symbols as rows and TPM, counts or log2 values.

## App pages
| Page | What it does |
| --- | --- |
| Data & QC | Upload, validation, preprocessing, sample QC, PCA, clinical matching |
| Immune Cells | Deconvolution, abundance plots, method agreement, FACS benchmark |
| Immune Landscape | Immune score, infiltration groups, correlations |
| Pathways | Differential expression, KEGG ORA, pathway activity, Enrichr |
| Clinical Analysis | Associations, Kaplan-Meier, Cox regression |
| ML Analysis | Cross-validated classifiers, ROC, feature importance |
| Generate Report | PDF report and ZIP bundle |

## Data sources
| Item | Source |
| --- | --- |
| Immune signature (TIL10), mRNA scaling, gene exclusion lists | quanTIseq, Finotello et al., Genome Medicine 2019 (via the immunedeconv repo) |
| Pathway gene sets | MSigDB c2.cp.kegg v7.5.1 |
| Benchmark data | Racle et al., eLife 2017 (GEO GSE93722): melanoma RNA-seq + FACS fractions (4 samples) |
| Cohort data | TCGA / GEO, downloaded by the user |

## Code layout
| Module | File(s) | Page(s) |
| --- | --- | --- |
| 1. Data processing | `immunemap/qc.py` | Data & QC |
| 2. Immune estimation | `immunemap/deconv.py`, `signatures.py` | Immune Cells |
| 3. Interpretation | `immunemap/landscape.py`, `pathways.py` | Immune Landscape, Pathways |
| 4. Prediction & report | `immunemap/clinical.py`, `ml.py`, `report.py` | Clinical, ML, Report |

## Limitations
- The estimators are Python re-implementations of the quanTIseq, CIBERSORT and ssGSEA ideas using the published TIL10 signature, not the original software. Compare against the official tools before relying on results.
- The Racle benchmark has only 4 samples: a sanity check, not a validation.
- Immune groups are derived from the immune estimates, so predicting them from the same features is circular (the ML page warns about this).
- Clustering, survival and ML need a real cohort (100+ samples ideal). Immune groups need at least 10 samples, ML needs at least 20 with 5+ per class.
- Enrichr and `get_tcga.py` need an internet connection.
- UMAP and PPI network analysis are not included.
- Research and educational use only. Not for clinical decisions.

## Author
Lakshitha Manivannane , B.Tech Bioinfromatics , SIMATS Engineering, Chennai
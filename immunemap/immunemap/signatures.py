"""Published reference resources used by ImmuneMap (nothing here is simulated).

- TIL10 signature, mRNA-content scaling and gene exclusion lists: quanTIseq
  (Finotello et al., Genome Medicine 2019), taken from the immunedeconv repository.
- KEGG pathway gene sets: MSigDB c2.cp.kegg v7.5.1 (Subramanian et al. 2005; Liberzon et al. 2011).
- Racle et al. 2017 (eLife, GEO GSE93722): melanoma bulk RNA-seq (TPM) with FACS-measured fractions.
"""
from functools import lru_cache
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / "data"

NAME_MAP = {
    "B.cells": "B cells",
    "Macrophages.M1": "Macrophages M1",
    "Macrophages.M2": "Macrophages M2",
    "Monocytes": "Monocytes",
    "Neutrophils": "Neutrophils",
    "NK.cells": "NK cells",
    "T.cells.CD4": "CD4+ T cells (non-Treg)",
    "T.cells.CD8": "CD8+ T cells",
    "Tregs": "Regulatory T cells",
    "Dendritic.cells": "Dendritic cells",
}
CELL_ORDER = list(NAME_MAP.values())

IMMUNE_KEGG_KEYWORDS = [
    "T_CELL_RECEPTOR", "B_CELL_RECEPTOR", "CYTOKINE_CYTOKINE", "JAK_STAT", "TOLL_LIKE", "NOD_LIKE", "RIG_I",
    "ANTIGEN_PROCESSING", "COMPLEMENT", "CHEMOKINE", "NATURAL_KILLER", "LEUKOCYTE_TRANSENDOTHELIAL", "FC_GAMMA",
    "FC_EPSILON", "HEMATOPOIETIC_CELL_LINEAGE", "INTESTINAL_IMMUNE", "PRIMARY_IMMUNODEFICIENCY", "CYTOSOLIC_DNA",
    "ALLOGRAFT", "GRAFT_VERSUS_HOST", "AUTOIMMUNE", "LEISHMANIA", "TYPE_I_DIABETES",
]


@lru_cache(maxsize=1)
def load_til10() -> pd.DataFrame:
    """Signature matrix: genes x cell types (TPM-scale values)."""
    s = pd.read_csv(DATA / "TIL10_signature.txt", sep="\t", index_col=0)
    s.index = s.index.astype(str).str.strip().str.upper()
    s = s.rename(columns=NAME_MAP)
    return s[~s.index.duplicated()][CELL_ORDER]


@lru_cache(maxsize=1)
def load_mrna_scaling() -> pd.Series:
    s = pd.read_csv(DATA / "TIL10_mRNA_scaling.txt", sep="\t", header=None, index_col=0).iloc[:, 0]
    s.index = [NAME_MAP.get(i.strip(), i.strip()) for i in s.index]
    return s


def _gene_list(name):
    return [g.strip().upper() for g in (DATA / name).read_text().splitlines() if g.strip()]


def load_rmgenes():
    return _gene_list("TIL10_rmgenes.txt")


def load_aberrant_genes():
    return _gene_list("TIL10_TCGA_aberrant_immune_genes.txt")


@lru_cache(maxsize=1)
def load_kegg() -> dict:
    sets = {}
    for line in (DATA / "c2.cp.kegg.v7.5.1.symbols.gmt").read_text().splitlines():
        parts = line.rstrip("\n").split("\t")
        if len(parts) > 3:
            sets[parts[0]] = [g.upper() for g in parts[2:]]
    return sets


def immune_kegg(sets=None) -> dict:
    sets = sets or load_kegg()
    return {k: v for k, v in sets.items() if any(w in k for w in IMMUNE_KEGG_KEYWORDS)}


def all_signature_genes() -> set:
    return set(load_til10().index)


@lru_cache(maxsize=1)
def load_racle():
    """Real melanoma RNA-seq (TPM) with FACS fractions. Returns (expression genes x samples, facs long table)."""
    expr = pd.read_csv(DATA / "racle_expression_tpm.csv", index_col=0)
    expr.index = expr.index.astype(str).str.upper()
    expr = expr[~expr.index.duplicated()]
    return expr, pd.read_csv(DATA / "racle_facs.csv")

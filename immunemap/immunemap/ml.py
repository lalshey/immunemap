"""Module 4b: interpretable machine learning."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             matthews_corrcoef, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:  # pragma: no cover
    HAS_XGB = False
try:
    import shap
    HAS_SHAP = True
except Exception:  # pragma: no cover
    HAS_SHAP = False

MODELS = ["Logistic Regression", "Random Forest"] + (["XGBoost"] if HAS_XGB else [])


def make_model(name, seed=0):
    if name == "Logistic Regression":
        clf = LogisticRegression(max_iter=3000, C=0.5, class_weight="balanced")
    elif name == "Random Forest":
        clf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=-1)
    elif name == "XGBoost":
        clf = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1, subsample=0.8,
                            colsample_bytree=0.8, eval_metric="logloss", random_state=seed, n_jobs=1)
    else:
        raise ValueError(name)
    return Pipeline([("scale", StandardScaler()), ("clf", clf)])


def build_features(est: pd.DataFrame, log2: pd.DataFrame, feature_set: str, n_genes=50, exclude_genes=()):
    """feature_set: 'immune', 'genes' or 'both'. Gene selection is unsupervised (variance), so no label leakage."""
    parts = []
    if feature_set in ("immune", "both"):
        f = est.copy()
        f.columns = [f"[cell] {c}" for c in f.columns]
        parts.append(f)
    if feature_set in ("genes", "both"):
        g = log2.drop(index=[x for x in exclude_genes if x in log2.index])
        top = g.var(axis=1).sort_values(ascending=False).index[:n_genes]
        gf = g.loc[top].T
        gf.columns = [f"[gene] {c}" for c in gf.columns]
        parts.append(gf)
    X = pd.concat(parts, axis=1).astype(float)
    return X.loc[:, X.nunique() > 1]


def cross_validate_models(X: pd.DataFrame, y: pd.Series, models, n_splits=5, seed=0):
    le = LabelEncoder().fit(y.astype(str))
    yi = le.transform(y.astype(str))
    classes = list(le.classes_)
    k = len(classes)
    min_class = np.bincount(yi).min()
    n_splits = int(max(2, min(n_splits, min_class)))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    out = {}
    for name in models:
        folds, oof = [], np.zeros((len(yi), k))
        for tr, te in skf.split(X, yi):
            m = make_model(name, seed).fit(X.iloc[tr], yi[tr])
            proba = m.predict_proba(X.iloc[te])
            oof[te] = proba
            pred = proba.argmax(axis=1)
            try:
                auc = (roc_auc_score(yi[te], proba[:, 1]) if k == 2
                       else roc_auc_score(yi[te], proba, multi_class="ovr", average="macro", labels=list(range(k))))
            except Exception:
                auc = np.nan
            folds.append({"accuracy": accuracy_score(yi[te], pred),
                          "balanced accuracy": balanced_accuracy_score(yi[te], pred),
                          "macro F1": f1_score(yi[te], pred, average="macro"),
                          "MCC": matthews_corrcoef(yi[te], pred),
                          "ROC AUC": auc})
        fd = pd.DataFrame(folds)
        pred_all = oof.argmax(axis=1)
        res = dict(folds=fd, oof=oof, pred=pred_all,
                   cm=confusion_matrix(yi, pred_all, labels=list(range(k))))
        if k == 2:
            fpr, tpr, _ = roc_curve(yi, oof[:, 1])
            res["roc"] = (fpr, tpr)
        out[name] = res
    return out, classes, yi, n_splits


def feature_importance(name, X: pd.DataFrame, yi, seed=0, max_samples=200):
    """Fit on all data and explain with SHAP (fallback: permutation importance). Returns (Series, method)."""
    model = make_model(name, seed).fit(X, yi)
    scaler, clf = model.named_steps["scale"], model.named_steps["clf"]
    Xs = scaler.transform(X)
    if HAS_SHAP:
        try:
            sub = Xs[:max_samples]
            if name == "Logistic Regression":
                sv = shap.LinearExplainer(clf, Xs).shap_values(sub)
            else:
                sv = shap.TreeExplainer(clf).shap_values(sub)
            if isinstance(sv, list):
                imp = np.stack([np.abs(s) for s in sv]).mean(axis=(0, 1))
            else:
                a = np.abs(np.asarray(sv))
                imp = a.mean(axis=0) if a.ndim == 2 else a.mean(axis=(0, 2))
            if len(imp) == X.shape[1]:
                return pd.Series(imp, index=X.columns).sort_values(ascending=False), "mean |SHAP value|"
        except Exception:
            pass
    r = permutation_importance(model, X, yi, scoring="balanced_accuracy", n_repeats=10, random_state=seed)
    return pd.Series(r.importances_mean, index=X.columns).sort_values(ascending=False), "permutation importance (balanced accuracy drop)"


def summarise(results: dict) -> dict:
    mean = pd.DataFrame({m: r["folds"].mean() for m, r in results.items()}).T
    sd = pd.DataFrame({m: r["folds"].std() for m, r in results.items()}).T
    return {"mean": mean, "sd": sd}

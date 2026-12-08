import time
import warnings

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline


# map each one-hot column back to its original feature
def _onehot_to_original(preprocessor):
    names = []
    for name, transformer, cols in preprocessor.transformers_:
        if name == "remainder":
            continue
        if hasattr(transformer, "categories_"):
            for col, cats in zip(cols, transformer.categories_):
                names += [col] * len(cats)
        else:
            names += list(cols)
    return names


def explain_groupwise(model, X, groups, reference=None, sample_size=5000, seed=0):
    t0 = time.time()
    groups = pd.Series(np.asarray(groups).astype(str), index=X.index)

    # stratified sample
    if len(X) > sample_size:
        idx = (groups.groupby(groups, group_keys=False)
                .apply(lambda s: s.sample(frac=sample_size / len(X), random_state=seed))).index
        X, groups = X.loc[idx], groups.loc[idx]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        is_forest = isinstance(model, Pipeline) and "Forest" in type(model[-1]).__name__
        if is_forest:
            # TreeSHAP for random forest (fast)
            Xt = model[:-1].transform(X)
            sv = shap.TreeExplainer(model[-1]).shap_values(Xt, check_additivity=False)
            sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if sv.ndim == 3 else sv)
            # sum the one-hot columns back to one value per feature
            original = _onehot_to_original(model[0])
            shap_df = pd.DataFrame(sv, columns=original, index=X.index).T.groupby(level=0).sum().T
            shap_df = shap_df[[c for c in X.columns if c in shap_df.columns]]
            method = "TreeSHAP"
        else:
            # other models: slower, only uses predict_proba
            background = X.sample(min(50, len(X)), random_state=seed)
            explainer = shap.Explainer(lambda d: model.predict_proba(
                pd.DataFrame(d, columns=X.columns))[:, 1], background)
            shap_df = pd.DataFrame(explainer(X).values, columns=X.columns, index=X.index)
            method = "model-agnostic SHAP"

    score = pd.Series(model.predict_proba(X)[:, 1], index=X.index)
    mean_score = score.groupby(groups).mean()
    mean_shap = shap_df.groupby(groups).mean().T
    if reference is None:
        reference = mean_score.idxmax()

    # SHAP is additive, so the difference of mean SHAP values adds up to the score gap
    decomposition = {}
    for g in mean_shap.columns:
        if g == reference:
            continue
        contrib = (mean_shap[g] - mean_shap[reference]).sort_values(key=abs, ascending=False)
        decomposition[g] = pd.DataFrame({
            "contribution": contrib,
            "share_of_gap": contrib / (mean_score[g] - mean_score[reference]),
        })

    info = {"method": method, "sample_size": len(X), "seconds": time.time() - t0,
            "reference": reference, "mean_score": mean_score.to_dict()}
    return decomposition, info
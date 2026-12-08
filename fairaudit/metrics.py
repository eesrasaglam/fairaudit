import numpy as np
import pandas as pd

METRIC_NAMES = ["impact_ratio", "statistical_parity_difference",
                "equal_opportunity_difference", "equalized_odds_difference"]


def group_counts(y_true, y_pred, groups):
    d = pd.DataFrame({"g": np.asarray(groups).astype(str),
            "y": np.asarray(y_true).astype(int),
            "p": np.asarray(y_pred).astype(int)})
    d["TP"] = (d.y == 1) & (d.p == 1)
    d["FP"] = (d.y == 0) & (d.p == 1)
    d["FN"] = (d.y == 1) & (d.p == 0)
    d["TN"] = (d.y == 0) & (d.p == 0)
    c = d.groupby("g")[["TP", "FP", "FN", "TN"]].sum().astype(int)
    c["n"] = c[["TP", "FP", "FN", "TN"]].sum(axis=1)
    return c


# NaN instead of an error when dividing by 0
def safe_div(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.divide(a, b, out=np.full_like(a, np.nan), where=b > 0)


def rates(c):
    return pd.DataFrame({
        "n": c["n"],
        "selection_rate": safe_div(c.TP + c.FP, c.n),
        "tpr": safe_div(c.TP, c.TP + c.FN),
        "fpr": safe_div(c.FP, c.FP + c.TN),
    }, index=c.index)


def compute_metrics(y_true, y_pred, groups, reference=None):
    r = rates(group_counts(y_true, y_pred, groups))
    if reference is None:  # highest selection rate by default
        reference = r["selection_rate"].idxmax()
    ref = r.loc[reference]
    pairwise = pd.DataFrame({
        "impact_ratio": safe_div(r.selection_rate, ref.selection_rate),
        "statistical_parity_difference": r.selection_rate - ref.selection_rate,
        "equal_opportunity_difference": r.tpr - ref.tpr,
        "equalized_odds_difference": np.fmax((r.tpr - ref.tpr).abs(), (r.fpr - ref.fpr).abs()),
    }, index=r.index)
    return r, pairwise, reference
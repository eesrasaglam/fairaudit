import warnings

import numpy as np
import pandas as pd

from .metrics import compute_metrics, group_counts


# stratified bootstrap: all metrics only need TP/FP/FN/TN, so the counts of each
# group are drawn from a multinomial instead of resampling rows
def bootstrap_ci(y_true, y_pred, groups, reference=None, n_boot=1000, alpha=0.05, seed=0):
    r, pw, ref = compute_metrics(y_true, y_pred, groups, reference)
    c = group_counts(y_true, y_pred, groups)[["TP", "FP", "FN", "TN"]]
    rng = np.random.default_rng(seed)

    sims = np.empty((n_boot, len(c), 4))
    for i, (_, row) in enumerate(c.iterrows()):
        n = row.sum()
        sims[:, i, :] = rng.multinomial(n, row / n, size=n_boot)

    TP, FP, FN, TN = (sims[..., k] for k in range(4))
    j = list(c.index).index(ref)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # 0/0 in small groups
        sr = (TP + FP) / (TP + FP + FN + TN)
        tpr = TP / (TP + FN)
        fpr = FP / (FP + TN)
        boot = {
            "selection_rate": sr,
            "impact_ratio": sr / sr[:, [j]],
            "statistical_parity_difference": sr - sr[:, [j]],
            "equal_opportunity_difference": tpr - tpr[:, [j]],
            "equalized_odds_difference": np.fmax(np.abs(tpr - tpr[:, [j]]),
                np.abs(fpr - fpr[:, [j]])),
        }
        rows = []
        for m, arr in boot.items():
            lo = np.nanpercentile(arr, 100 * alpha / 2, axis=0)
            hi = np.nanpercentile(arr, 100 * (1 - alpha / 2), axis=0)
            point = r["selection_rate"] if m == "selection_rate" else pw[m]
            for i, g in enumerate(c.index):
                rows.append({"group": g, "metric": m, "value": point[g],
                "ci_low": lo[i], "ci_high": hi[i], "n": int(r.loc[g, "n"])})
    return pd.DataFrame(rows), ref
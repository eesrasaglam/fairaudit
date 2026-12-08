import numpy as np
import pandas as pd

ORDER = {"significant": 0, "possible": 1, "insufficient_data": 2, "ok": 3}


# significant: estimate and the whole CI are beyond the threshold
# possible: estimate is beyond the threshold but the CI still includes it
def classify(metric, value, lo, hi, ir_threshold=0.8, diff_threshold=0.1):
    if value is None or np.isnan(value):
        return "insufficient_data"
    if metric == "impact_ratio":
        if value < ir_threshold:
            return "significant" if hi < ir_threshold else "possible"
        return "ok"
    # SPD, EOD, EOdds
    if abs(value) >= diff_threshold:
        whole_ci_beyond = lo >= diff_threshold or hi <= -diff_threshold
        return "significant" if whole_ci_beyond else "possible"
    return "ok"


def detect(ci_table, reference, attribute, ir_threshold=0.8, diff_threshold=0.1,
        min_group_size=30):
    f = ci_table[(ci_table.group != reference) & (ci_table.metric != "selection_rate")].copy()
    ref_n = ci_table.loc[ci_table.group == reference, "n"].iloc[0]
    f["status"] = [
        "insufficient_data" if (row.n < min_group_size or ref_n < min_group_size)
        else classify(row.metric, row.value, row.ci_low, row.ci_high,
                ir_threshold, diff_threshold)
        for row in f.itertuples()
    ]
    f.insert(0, "attribute", attribute)
    f["reference"] = reference
    return f.sort_values(by="status", key=lambda s: s.map(ORDER)).reset_index(drop=True)
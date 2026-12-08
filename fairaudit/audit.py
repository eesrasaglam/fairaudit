import time

import numpy as np
import pandas as pd

from .bootstrap import bootstrap_ci
from .detection import detect


def make_intersection(df, columns):
    return df[list(columns)].astype(str).agg(" & ".join, axis=1)


def run_audit(df, y_pred, target, sensitive, intersections=(), reference=None,
            n_boot=1000, ir_threshold=0.8, diff_threshold=0.1, min_group_size=30, seed=0):
    t0 = time.time()
    reference = reference or {}
    y_pred = np.asarray(y_pred)

    # single attributes + intersections
    columns = {s: df[s].astype(str) for s in sensitive}
    for combo in intersections:
        columns[" x ".join(combo)] = make_intersection(df, combo)

    findings, tables = [], {}
    for name, groups in columns.items():
        ci, ref = bootstrap_ci(df[target], y_pred, groups, reference.get(name),
                               n_boot=n_boot, seed=seed)
        tables[name] = ci
        findings.append(detect(ci, ref, name, ir_threshold, diff_threshold, min_group_size))

    findings = pd.concat(findings, ignore_index=True)
    return findings, tables, time.time() - t0
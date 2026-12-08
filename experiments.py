import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from fairaudit.audit import run_audit
from fairaudit.data import add_age_group, split_data
from fairaudit.explain import explain_groupwise
from fairaudit.models import rate_matched_threshold, train_model
from fairaudit.synthetic import generate_recruitment_data

warnings.filterwarnings("ignore")
OUT = Path("results")
OUT.mkdir(exist_ok=True)
FEATS = ["age", "education_level", "experience_years", "career_gap", "skill_score"]
pd.set_option("display.width", 160)


def ir_finding(d, pred):
    f, _, _ = run_audit(d, pred, "shortlisted", ["gender"], reference={"gender": "male"})
    return f[f.metric == "impact_ratio"].iloc[0]


# E2: bias detection
print("E2 – bias detection, 100 synthetic datasets per scenario ...")
rows = []
for ir in (1.0, 0.85, 0.70):
    for seed in range(100):
        d = generate_recruitment_data(10_000, ir, seed=1000 + seed)
        r = ir_finding(d, d["shortlisted"])
        rows.append(dict(setting="historical decisions", injected_ir=ir, seed=seed,
                        observed_ir=r.value, status=r.status))
# models trained on the biased data, with and without gender
for with_gender in (False, True):
    feats = FEATS + (["gender"] if with_gender else [])
    for ir in (1.0, 0.85, 0.70):
        for seed in range(20):
            d = generate_recruitment_data(10_000, ir, seed=5000 + seed)
            tr, va, te = split_data(d, "shortlisted", "gender", seed=seed)
            m, _ = train_model("logreg", tr[feats], tr.shortlisted, va[feats], va.shortlisted)
            thr = rate_matched_threshold(m.predict_proba(va[feats])[:, 1], tr.shortlisted.mean())
            pred = (m.predict_proba(te[feats])[:, 1] >= thr).astype(int)
            r = ir_finding(te, pred)
            rows.append(dict(setting=f"LR model, {'sees' if with_gender else 'no'} gender",
                            injected_ir=ir, seed=seed, observed_ir=r.value, status=r.status))
e2 = pd.DataFrame(rows)
e2.to_csv(OUT / "e2_detection_runs.csv", index=False)
e2_sum = (e2.assign(detected=e2.status == "significant", possible=e2.status == "possible")
            .groupby(["setting", "injected_ir"])
            .agg(runs=("seed", "size"), mean_ir=("observed_ir", "mean"),
                detection_rate=("detected", "mean"), possible_rate=("possible", "mean"))
            .round(3))
e2_sum.to_csv(OUT / "e2_detection_summary.csv")
print(e2_sum, "\n")

# E3: small groups
print("E3 – confidence intervals for small groups ...")
rows = []
rng = np.random.default_rng(11)
for ir in (1.0, 0.70):
    pop = generate_recruitment_data(400_000, ir, seed=7)
    sr = pop.groupby("gender").shortlisted.mean()
    true_ir = sr["female"] / sr["male"]
    f_idx = pop.index[pop.gender == "female"].to_numpy()
    m_idx = pop.index[pop.gender == "male"].to_numpy()
    for size in (50, 100, 500, 1000):
        for rep in range(200):
            idx = np.r_[rng.choice(f_idx, size, replace=False), rng.choice(m_idx, size, replace=False)]
            d = pop.loc[idx]
            r = ir_finding(d, d["shortlisted"])
            rows.append(dict(injected_ir=ir, true_ir=true_ir, group_size=size, value=r.value,
                            ci_low=r.ci_low, ci_high=r.ci_high, status=r.status))
e3 = pd.DataFrame(rows)
e3["ci_width"] = e3.ci_high - e3.ci_low
e3["covered"] = (e3.ci_low <= e3.true_ir) & (e3.true_ir <= e3.ci_high)
e3_sum = (e3.assign(significant=e3.status == "significant", possible=e3.status == "possible")
            .groupby(["injected_ir", "group_size"])
            .agg(true_ir=("true_ir", "first"), mean_ir=("value", "mean"),
                mean_ci_width=("ci_width", "mean"), coverage=("covered", "mean"),
                significant=("significant", "mean"), possible=("possible", "mean"))
            .round(3))
e3_sum.to_csv(OUT / "e3_small_groups.csv")
print(e3_sum, "\n")

# E4: SHAP
print("E4 – SHAP: does it find gender when the model uses it? ...")
rows = []
d = generate_recruitment_data(50_000, 0.70, seed=1)
tr, va, te = split_data(d, "shortlisted", "gender")
for with_gender in (False, True):
    feats = FEATS + (["gender"] if with_gender else [])
    m, _ = train_model("rf", tr[feats], tr.shortlisted, va[feats], va.shortlisted)
    dec, info = explain_groupwise(m, te[feats], te.gender, reference="male", sample_size=5000)
    c = dec["female"].contribution
    gap = (info["mean_score"]["female"] - info["mean_score"]["male"]) * 100
    rows.append(dict(model_sees_gender=with_gender, gap_points=round(gap, 2),
                    top_feature=c.abs().idxmax(), top_share=round(dec["female"].share_of_gap.iloc[0], 2),
                    seconds=round(info["seconds"], 1)))
e4 = pd.DataFrame(rows)
e4.to_csv(OUT / "e4_shap.csv", index=False)
print(e4, "\n")

# E5: runtime
print("E5 – run time of a full audit on 50,000 rows ...")
d = add_age_group(generate_recruitment_data(50_000, 0.70, seed=2))
times = []
for _ in range(5):
    _, _, secs = run_audit(d, d.shortlisted, "shortlisted", ["gender", "age_group"],
                        intersections=[("gender", "age_group")], n_boot=1000)
    times.append(secs)
print(f"mean {np.mean(times):.2f} s, max {np.max(times):.2f} s  (target <= 60 s)\n")
pd.DataFrame({"run": range(1, 6), "seconds": times}).to_csv(OUT / "e5_runtime.csv", index=False)
print("Done. Results saved in the 'results' folder.")
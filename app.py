import itertools

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from fairaudit.report import build_pdf

from fairaudit.audit import make_intersection, run_audit
from fairaudit.data import add_age_group, load_adult, split_data
from fairaudit.explain import explain_groupwise
from fairaudit.models import rate_matched_threshold, train_model
from fairaudit.synthetic import generate_recruitment_data
from fairaudit.text import BADGES, DISCLAIMER, LABELS, describe

st.set_page_config(page_title="FairAudit", layout="wide")
BLUE, RED = "#2a78d6", "#e34948"

ADULT_FEATS = ["age", "workclass", "education", "education-num", "marital-status", "occupation",
            "relationship", "capital-gain", "capital-loss", "hours-per-week", "native-country"]
SYN_FEATS = ["age", "education_level", "experience_years", "career_gap", "skill_score"]


@st.cache_resource(show_spinner="Training the model to audit...")
def load_demo(name, kind, injected_ir):
    if name == "adult":
        df, target, feats, strat = add_age_group(load_adult()), "income", ADULT_FEATS, "sex"
    else:
        df = add_age_group(generate_recruitment_data(50_000, injected_ir, seed=1))
        target, feats, strat = "shortlisted", SYN_FEATS, "gender"
    train, val, test = split_data(df, target, strat)
    model, scores = train_model(kind, train[feats], train[target], val[feats], val[target])
    # 0.5 for adult, for hiring keep the same shortlist rate as in the training data
    thr = 0.5 if name == "adult" else rate_matched_threshold(
        model.predict_proba(val[feats])[:, 1], train[target].mean())
    test = test.copy()
    test["prediction"] = (model.predict_proba(test[feats])[:, 1] >= thr).astype(int)
    return test, model, feats, target, scores


# sidebar
st.sidebar.title("FairAudit")
st.sidebar.caption("Bias audit for hiring models")
source = st.sidebar.radio("Data", ["Demo: synthetic hiring", "Demo: Adult (UCI)", "Upload CSV"])
model, feats = None, []

if source == "Upload CSV":
    file = st.sidebar.file_uploader("Candidate data with the model's decisions", type="csv")
    if file is None:
        st.info("Upload a CSV with one row per candidate: sensitive attributes, the true outcome "
                "and the model's 0/1 decision.")
        st.stop()
    df = pd.read_csv(file)
    target = st.sidebar.selectbox("True outcome column", df.columns)
    pred_col = st.sidebar.selectbox("Model decision column", df.columns)
    default_sens = []
    default_inter = []

else:
    kind = st.sidebar.selectbox("Model to audit", ["rf", "logreg"],
                                format_func={"rf": "Random Forest", "logreg": "Logistic Regression"}.get)
    if source == "Demo: synthetic hiring":
        ir = st.sidebar.slider("Injected gender bias (impact ratio)", 0.5, 1.0, 0.7, 0.05,
                    help="1.0 = no bias injected into the historical decisions")
        df, model, feats, target, scores = load_demo("synthetic", kind, ir)
        default_sens = ["gender", "age_group"]
        default_inter = ["gender x age_group"]
    else:
        df, model, feats, target, scores = load_demo("adult", kind, None)
        default_sens = ["sex", "race", "age_group"]
        default_inter = ["sex x age_group"]
    pred_col = "prediction"
    st.sidebar.caption(f"Model AUC on validation data: {scores['val_auc']:.3f}. "
                    "The model does not see the sensitive attributes.")

st.sidebar.divider()
options = [c for c in df.columns if c not in (target, pred_col)]
sens = st.sidebar.multiselect("Sensitive attributes", options,
                            default=[c for c in default_sens if c in options])
pairs = [" x ".join(p) for p in itertools.combinations(sens, 2)]
inter = st.sidebar.multiselect("Intersections", pairs, default=[p for p in default_inter if p in pairs])

with st.sidebar.expander("Reference groups"):
    st.caption("Default: the largest group, because a small reference group makes every "
            "comparison unreliable. You can switch to the four-fifths default "
            "(highest selection rate).")
    reference = {}
    for s in sens:
        opts = ["(highest selection rate)"] + sorted(df[s].astype(str).unique())
        largest = df[s].astype(str).value_counts().idxmax()
        choice = st.selectbox(s, opts, index=opts.index(largest), key=f"ref_{s}")
        if choice != "(highest selection rate)":
            reference[s] = choice
with st.sidebar.expander("Thresholds"):
    ir_thr = st.number_input("Impact ratio threshold", 0.5, 1.0, 0.8, 0.05)
    diff_thr = st.number_input("Difference threshold", 0.01, 0.5, 0.1, 0.01)
    min_n = st.number_input("Minimum group size", 5, 1000, 30, 5)

if not sens:
    st.warning("Select at least one sensitive attribute.")
    st.stop()

# audit
intersections = [tuple(p.split(" x ")) for p in inter]
findings, tables, secs = run_audit(df, df[pred_col], target, sens, intersections, reference,
                                ir_threshold=ir_thr, diff_threshold=diff_thr,
                                min_group_size=int(min_n))

st.title("Hiring model bias audit")
st.caption(f"{len(df):,} candidates · audit computed in {secs:.2f} s")
st.info(DISCLAIMER, icon="ℹ️")

sig = findings[findings.status == "significant"]
pos = findings[findings.status == "possible"]
c1, c2, c3 = st.columns(3)
c1.metric("Significant findings", len(sig))
c2.metric("Possible concerns", len(pos))
c3.metric("Overall selection rate", f"{df[pred_col].mean():.1%}")

tab1, tab2, tab3, tab4 = st.tabs(["1 · Is there a bias?", "2 · How large is it?",
                                "3 · What causes it?", "4 · Report"])

# tab 1
with tab1:
    rows = []
    for attr in findings.attribute.unique():
        f = findings[findings.attribute == attr]
        worst = next((s for s in ["significant", "possible", "insufficient_data"]
                    if (f.status == s).any()), "ok")
        ir_rows = f[(f.metric == "impact_ratio") & (f.status != "insufficient_data")]
        w = ir_rows.loc[ir_rows.value.idxmin()] if len(ir_rows) else None
        rows.append({"Attribute": attr, "Reference": f.reference.iloc[0],
                    "Most affected group": w.group if w is not None else "-",
                    "Impact ratio": round(w.value, 3) if w is not None else None,
                    "95% CI": f"[{w.ci_low:.3f}, {w.ci_high:.3f}]" if w is not None else "-",
                    "Status": BADGES[worst]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    sig_ir = sig[sig.metric == "impact_ratio"]
    sig_other = sig[sig.metric != "impact_ratio"]
    if len(sig_ir):
        st.subheader("Significant findings (four-fifths rule)")
        for row in sig_ir.itertuples():
            st.markdown(f"- **{row.attribute}**: {describe(row)}")
    if len(sig_other):
        with st.expander(f"Other significant findings – parity and error-rate metrics ({len(sig_other)})"):
            for row in sig_other.itertuples():
                st.markdown(f"- **{row.attribute} · {LABELS[row.metric]}**: {describe(row)}")
                
    if len(pos):
        with st.expander(f"Possible concerns ({len(pos)})"):
            for row in pos.itertuples():
                st.markdown(f"- **{row.attribute} · {LABELS[row.metric]}**: {describe(row)}")

# tab 2
with tab2:
    attr = st.selectbox("Attribute", list(tables), key="t2")
    t = tables[attr]
    ir = t[t.metric == "impact_ratio"].sort_values("value")
    fig = go.Figure(go.Scatter(
        x=ir.value, y=ir.group, mode="markers", marker=dict(size=11, color=BLUE),
        error_x=dict(type="data", symmetric=False, array=ir.ci_high - ir.value,
                    arrayminus=ir.value - ir.ci_low, thickness=2, width=0),
        customdata=ir[["n", "ci_low", "ci_high"]],
        hovertemplate="<b>%{y}</b><br>Impact ratio %{x:.3f} "
                    "[%{customdata[1]:.3f}, %{customdata[2]:.3f}]<br>n = %{customdata[0]}<extra></extra>"))
    fig.add_vline(x=ir_thr, line_dash="dash", line_color=RED, annotation_text=f"{ir_thr} guideline")
    fig.update_layout(height=120 + 55 * len(ir), margin=dict(l=10, r=10, t=30, b=40),
                    xaxis_title="Impact ratio vs reference group (dot = estimate, line = 95% CI)")
    st.plotly_chart(fig, width="stretch")

    sr = t[t.metric == "selection_rate"][["group", "n", "value", "ci_low", "ci_high"]]
    st.dataframe(sr.rename(columns={"value": "selection_rate"}).round(3), hide_index=True)

    if " x " in attr:
        a, b = attr.split(" x ")
        st.markdown(f"**Within each {b}:** selection rate of each {a} group relative to the "
                    f"best {a} group in the same {b}")
        sel = df.groupby([b, a])[pred_col].mean().unstack(a)
        st.dataframe((sel.div(sel.max(axis=1), axis=0)).round(3), width="stretch")

    st.markdown("**All comparisons**")
    show = findings[findings.attribute == attr].copy()
    show["metric"] = show.metric.map(LABELS)
    show["status"] = show.status.map(BADGES)
    st.dataframe(show[["group", "metric", "value", "ci_low", "ci_high", "n", "status"]].round(3),
                hide_index=True, width="stretch")

# tab 3 - SHAP
with tab3:
    if model is None:
        st.info("Explanations need the model itself (its predict_proba). "
                "With uploaded decisions only, this tab is not available.")
    else:
        attr = st.selectbox("Attribute", list(tables), key="t3")
        groups = (make_intersection(df, attr.split(" x ")) if " x " in attr
                else df[attr].astype(str))
        key = (source, attr, reference.get(attr))
        if st.session_state.get("shap_key") != key:
            with st.spinner("Computing SHAP explanations..."):
                ref = findings[findings.attribute == attr].reference.iloc[0]
                st.session_state["shap"] = explain_groupwise(model, df[feats], groups, reference=ref)
                st.session_state["shap_key"] = key
        dec, info = st.session_state["shap"]
        grp = st.selectbox(f"Group (compared with {info['reference']})", list(dec))
        d = dec[grp].sort_values("contribution", key=abs)
        vals = d.contribution * 100
        fig = go.Figure(go.Bar(x=vals, y=d.index, orientation="h",
                            marker_color=[RED if v < 0 else BLUE for v in vals],
                            text=[f"{v:+.2f}" for v in vals], textposition="outside",
                            hovertemplate="%{y}: %{x:+.2f} points<extra></extra>"))
        fig.update_layout(height=120 + 40 * len(d), margin=dict(l=10, r=40, t=20, b=40),
                        xaxis_title=f"Contribution to the score gap, {grp} minus "
                                    f"{info['reference']} (percentage points)")
        st.plotly_chart(fig, width="stretch")
        gap = (info["mean_score"][grp] - info["mean_score"][info["reference"]]) * 100
        # features in the same direction as the gap and explaining at least 10% of it
        same_dir = d.contribution[(d.contribution * gap > 0) &
                                  (d.contribution.abs() * 100 >= 0.1 * abs(gap))]
        top = same_dir.abs().sort_values(ascending=False).index[:3]
        st.markdown(f"On average the model gives **{grp}** candidates a score **{abs(gap):.1f} points "
                    f"{'lower' if gap < 0 else 'higher'}** than **{info['reference']}** candidates. "
                    f"The features that account for most of this gap are **{', '.join(top)}**.")
        st.caption(f"{info['method']} on {info['sample_size']:,} candidates ({info['seconds']:.1f} s). "
                "These are associations in the model's behaviour, not proof of the cause.")
        
# tab 4 - pdf report
with tab4:
    st.write("The PDF report answers the same three questions and explains every flagged finding "
            "in plain language, with its confidence interval and top contributing features.")
    if st.button("Generate PDF report"):
        with st.spinner("Computing explanations and building the PDF..."):
            ir = findings[findings.metric == "impact_ratio"]
            flagged_attrs = ir[ir.status.isin(["significant", "possible"])].attribute.unique()
            explanations = {}
            if model is not None:
                for a in flagged_attrs:
                    g = make_intersection(df, a.split(" x ")) if " x " in a else df[a].astype(str)
                    ref = findings[findings.attribute == a].reference.iloc[0]
                    explanations[a] = explain_groupwise(model, df[feats], g, reference=ref,
                                                        sample_size=3000)
            st.session_state["pdf"] = build_pdf(findings, tables, explanations,
                                                data_name=source, model_name=source,
                                                ir_threshold=ir_thr)
    if "pdf" in st.session_state:
        st.download_button("Download audit report (PDF)", st.session_state["pdf"],
                        file_name="bias_audit_report.pdf", mime="application/pdf")
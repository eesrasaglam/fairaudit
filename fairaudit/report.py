import datetime as dt
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt             # noqa: E402
from fpdf import FPDF                       # noqa: E402

from .text import DISCLAIMER, LABELS, describe  # noqa: E402

BLUE, RED, GREY = "#2a78d6", "#e34948", "#52514e"
STATUS = {"significant": ("SIGNIFICANT", (190, 40, 40)),
        "possible": ("POSSIBLE CONCERN", (190, 90, 20)),
        "ok": ("WITHIN THRESHOLD", (20, 120, 20)),
        "insufficient_data": ("INSUFFICIENT DATA", (110, 110, 110))}
METRIC_HELP = {
    "impact_ratio": "A group's selection rate divided by the reference group's rate. "
                    "Below 0.80 (the four-fifths rule) suggests adverse impact.",
    "statistical_parity_difference": "Difference in selection rates, in percentage points.",
    "equal_opportunity_difference": "Among truly qualified candidates, the difference in the "
                                    "share the model selects.",
    "equalized_odds_difference": "Whether the model makes mistakes equally often for both groups.",
}


# fpdf's built-in fonts only support latin-1
def clean(text):
    text = str(text)
    for a, b in {"–": "-", "—": "-", "·": "-", "’": "'", "≥": ">="}.items():
        text = text.replace(a, b)
    return text.encode("latin-1", "replace").decode("latin-1")


def top_features(d, gap_points, k=3):
    c = d["contribution"]
    keep = c[(c * gap_points > 0) & (c.abs() * 100 >= 0.1 * abs(gap_points))]
    return keep.abs().sort_values(ascending=False).index[:k].tolist()


def _png(fig):
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=160)
    plt.close(fig)
    buf.seek(0)
    return buf


def _style(ax):
    ax.tick_params(labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def ir_chart(table, threshold):
    ir = table[table.metric == "impact_ratio"].sort_values("value")
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(ir) + 1.1))
    ax.errorbar(ir.value, range(len(ir)),
                xerr=[(ir.value - ir.ci_low).clip(lower=0), (ir.ci_high - ir.value).clip(lower=0)],
                fmt="o", color=BLUE, elinewidth=2, capsize=0, markersize=6)
    ax.axvline(threshold, color=RED, ls="--", lw=1.2)
    ax.set_yticks(range(len(ir)), [f"{g} (n={n})" for g, n in zip(ir.group, ir.n)])
    ax.set_xlabel("Impact ratio vs reference group (dot = estimate, line = 95% CI)", fontsize=8)
    _style(ax)
    return _png(fig)


def shap_chart(d, group, reference):
    d = d.sort_values("contribution", key=abs)
    vals = d["contribution"] * 100
    fig, ax = plt.subplots(figsize=(7, 0.4 * len(d) + 1.1))
    ax.barh(range(len(d)), vals, color=[RED if v < 0 else BLUE for v in vals], height=0.6)
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set_yticks(range(len(d)), d.index)
    span = max(vals.abs().max(), 0.1) * 1.35
    ax.set_xlim(-span, span)
    for i, v in enumerate(vals):
        ax.text(v, i, f" {v:+.2f} ", va="center", ha="left" if v >= 0 else "right", fontsize=7)
    ax.set_xlabel(f"Contribution to the score gap, {group} minus {reference} (percentage points)",
                fontsize=8)
    _style(ax)
    return _png(fig)


class _PDF(FPDF):
    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(120)
        self.cell(0, 8, f"FairAudit - bias audit report - page {self.page_no()}", align="C")


def build_pdf(findings, tables, explanations=None, data_name="", model_name="", ir_threshold=0.8):
    explanations = explanations or {}
    pdf = _PDF()
    pdf.set_auto_page_break(True, 15)
    pdf.add_page()
    W = pdf.epw

    def write(text, size=10, style="", h=5.5, rgb=(0, 0, 0), fill=False):
        pdf.set_font("Helvetica", style, size)
        pdf.set_text_color(*rgb)
        pdf.multi_cell(W, h, clean(text), new_x="LMARGIN", new_y="NEXT", fill=fill)
        pdf.set_text_color(0)

    def heading(text):
        pdf.ln(3)
        write(text, 14, "B", 8, (42, 120, 214))
        pdf.ln(1)

    ir_rows = findings[findings.metric == "impact_ratio"]
    flagged = ir_rows[ir_rows.status.isin(["significant", "possible"])]

    write("Bias Audit Report - Hiring Model", 18, "B", 9)
    write(f"Model: {model_name}   |   Data: {data_name}   |   "
        f"Generated: {dt.datetime.now():%d %B %Y, %H:%M}", 9, rgb=(90, 90, 90))
    pdf.ln(2)
    pdf.set_fill_color(253, 240, 230)
    write("Important: " + DISCLAIMER, 9, h=5, fill=True)

    heading("1. Is there a bias?")
    n_sig = (flagged.status == "significant").sum()
    n_pos = (flagged.status == "possible").sum()
    if n_sig:
        write(f"Yes. Under the four-fifths rule the audit found {n_sig} statistically significant "
            f"disparity(ies) and {n_pos} possible concern(s).")
    elif n_pos:
        write(f"Possibly. Nothing is statistically significant, but {n_pos} result(s) cross the "
            "threshold with a confidence interval that still includes it.")
    else:
        write("No significant disparity was found for the attributes and thresholds used.")
    pdf.set_font("Helvetica", "", 9)
    with pdf.table(col_widths=(32, 34, 40, 20, 34, 34), text_align="LEFT", line_height=6) as tbl:
        tbl.row([clean(x) for x in ["Attribute", "Reference", "Most affected group",
                                    "Impact ratio", "95% CI", "Status"]])
        for attr in ir_rows.attribute.unique():
            f = ir_rows[(ir_rows.attribute == attr) & (ir_rows.status != "insufficient_data")]
            if not len(f):
                continue
            w = f.loc[f.value.idxmin()]
            tbl.row([clean(x) for x in [attr, w.reference, w.group, f"{w.value:.3f}",
                                        f"[{w.ci_low:.3f}, {w.ci_high:.3f}]", STATUS[w.status][0]]])

    heading("2. How large is it?")
    for attr, t in tables.items():
        write(attr, 11, "B", 6)
        pdf.image(ir_chart(t, ir_threshold), w=W)
        pdf.ln(2)

    heading("3. What causes it? - every flagged finding explained")
    if not len(flagged):
        write("No finding needs an explanation.")
    for row in flagged.itertuples():
        label, rgb = STATUS[row.status]
        write(f"{row.attribute}: {row.group} compared with {row.reference}", 11, "B", 6)
        write(f"{label} - impact ratio {row.value:.3f}, 95% CI [{row.ci_low:.3f}, {row.ci_high:.3f}]",
            9, "B", 5, rgb)
        write(describe(row))
        dec_info = explanations.get(row.attribute)
        if dec_info and row.group in dec_info[0]:
            dec, info = dec_info
            gap = (info["mean_score"][row.group] - info["mean_score"][info["reference"]]) * 100
            feats = top_features(dec[row.group], gap)
            write(f"Top contributing features: {', '.join(feats) if feats else '-'}. "
                f"On average the model scores this group {abs(gap):.1f} points "
                f"{'lower' if gap < 0 else 'higher'}. These are associations in the model's "
                "behaviour, not proof of the cause; a feature that differs strongly between "
                "groups may act as a proxy for the protected attribute.", 9)
            pdf.image(shap_chart(dec[row.group], row.group, info["reference"]), w=W * 0.85)
        else:
            write("No feature explanation available (the model itself was not provided).", 9,
                rgb=(110, 110, 110))
        pdf.ln(3)

    heading("4. What the metrics mean")
    for k, v in METRIC_HELP.items():
        write(f"{LABELS[k]}: {v}", 9)
    write("Different fairness definitions cannot all be met at once when base rates differ, so "
        "several metrics are reported side by side instead of a single score. Significant = the "
        "estimate and its whole 95% confidence interval are beyond the threshold; possible "
        "concern = the estimate is beyond the threshold but the interval includes it.", 9)
    heading("5. Limitations")
    write("- The audit uses only the model's decisions and the historical outcomes. If historical "
        "outcomes are biased, error-rate metrics inherit that bias.\n"
        "- Explanations describe how the model uses features, not why groups differ.\n"
        "- Small groups and intersectional subgroups have wide confidence intervals.", 9)
    pdf.ln(2)
    write(DISCLAIMER, 9, "B", 5, fill=True)
    return bytes(pdf.output())
LABELS = {
    "impact_ratio": "Impact ratio",
    "statistical_parity_difference": "Statistical parity difference",
    "equal_opportunity_difference": "Equal opportunity difference",
    "equalized_odds_difference": "Equalized odds difference",
}
BADGES = {"significant": "🔴 Significant", "possible": "🟠 Possible concern",
        "ok": "🟢 Within threshold", "insufficient_data": "⚪ Insufficient data"}

DISCLAIMER = ("This audit is technical evidence produced by an automated tool. It is not a legal "
            "certificate and does not by itself prove or rule out discrimination.")


def describe(row):
    g, r, v, lo, hi = row.group, row.reference, row.value, row.ci_low, row.ci_high
    if row.status == "insufficient_data":
        return f"There are too few '{g}' candidates (n = {row.n}) to draw a reliable conclusion."

    if row.metric == "impact_ratio":
        text = (f"'{g}' candidates are selected at {v:.0%} of the rate of '{r}' candidates "
                f"(95% CI: {lo:.0%} to {hi:.0%}).")
    elif row.metric == "statistical_parity_difference":
        text = (f"The selection rate of '{g}' candidates is {abs(v) * 100:.1f} percentage points "
                f"{'lower' if v < 0 else 'higher'} than that of '{r}' candidates.")
    elif row.metric == "equal_opportunity_difference":
        text = (f"Among truly qualified candidates, '{g}' candidates are selected "
                f"{abs(v) * 100:.1f} points {'less' if v < 0 else 'more'} often than '{r}' candidates.")
    else:
        text = f"The model's error rates for '{g}' and '{r}' candidates differ by up to {v * 100:.1f} points."

    if row.status == "significant":
        text += " This is beyond the threshold and very unlikely to be due to chance."
    elif row.status == "possible":
        text += (" This crosses the threshold, but the confidence interval still includes it, "
                "so it is a possible concern that needs more data.")
    else:
        text += " This is within the threshold."
    return text
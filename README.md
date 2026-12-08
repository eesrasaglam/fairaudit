# FairAudit – Ethical and Bias-Aware AI Auditing Tool for Hiring Algorithms

AIN 4311 Special Topics in Artificial Intelligence Engineering – term project
Esra Sağlam (2200421), Bahçeşehir University

**Live demo:** https://fairaudit-2200421.streamlit.app

A model-agnostic tool that audits a hiring model using only its decisions. It computes five
fairness metrics with bootstrap confidence intervals, flags significant bias, analyses
intersectional subgroups, explains the disparities with group-wise SHAP values, and presents the
results in an interactive dashboard and a plain-language PDF audit report.

## Installation

Python 3.11 or newer is required (developed with Python 3.14 on macOS).

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The Adult dataset (`adult.data`, `adult.test`) must be in the `data/` folder. It can be downloaded
from the UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/2/adult

## Usage

**Dashboard** (run from the project folder):

```bash
streamlit run app.py
```

Then open http://localhost:8501. The sidebar offers two demo datasets (synthetic hiring data with an
adjustable amount of injected bias, and the UCI Adult data) and an option to upload a CSV file with
the decisions of any model. Tab 4 generates the PDF audit report.

**Experiments** (Sections 8 and 10 of the report, about 5 minutes):

```bash
python experiments.py
```

The results are printed and saved as CSV files in the `results/` folder.

**Python API:**

```python
from fairaudit.audit import run_audit

findings, tables, seconds = run_audit(
    df, y_pred, target="income",
    sensitive=["sex", "race", "age_group"],
    intersections=[("sex", "age_group")],
    reference={"race": "White"},
)
```

## Project structure

| File | Sub-system | Responsibility | Requirement |
|---|---|---|---|
| `fairaudit/data.py` | Engine | Load and clean Adult, age groups, stratified 60/20/20 split, preprocessing | FR1 |
| `fairaudit/synthetic.py` | Engine | Synthetic recruitment data with controllable injected bias | FR10 |
| `fairaudit/models.py` | Engine | Baseline models (Logistic Regression, Random Forest) | FR2 |
| `fairaudit/metrics.py` | Engine | Selection rate, impact ratio, SPD, EOD, equalized odds | FR3 |
| `fairaudit/bootstrap.py` | Engine | Stratified bootstrap 95% confidence intervals | FR4 |
| `fairaudit/detection.py` | Engine | Significant / possible / ok / insufficient-data rule | FR5 |
| `fairaudit/audit.py` | Engine | Full audit incl. intersectional groups in one call | FR1–FR6 |
| `fairaudit/explain.py` | Explanation | Group-wise SHAP decomposition of the score gap | FR7 |
| `fairaudit/text.py` | Reporting | Plain-language sentences for findings | PR5 |
| `fairaudit/report.py` | Reporting | PDF audit report | FR9 |
| `app.py` | Reporting | Streamlit dashboard | FR8 |
| `experiments.py` | – | Experiments for PR2–PR5 | – |
| `01_adult.ipynb` | – | Exploration notebook (data loading, quality checks, first tests) | – |

## Results (summary)

| Requirement | Target | Result |
|---|---|---|
| PR1 | Metrics match Fairlearn within 1e-6 | Difference 0 in all 10 checks |
| PR2 | Audit of 50,000 rows ≤ 60 s | 1.03 s |
| PR3 | ≥ 95% detection at IR 0.70, ≤ 5% false alarms | 98% detection, 0% false alarms |
| PR4 | SHAP on 5,000 rows ≤ 60 s | 4.7–9.3 s |
| PR5 | Every flagged finding explained | Yes (PDF report) |

## Disclaimer

The audit is technical evidence produced by an automated tool. It is not a legal certificate and
does not by itself prove or rule out discrimination.

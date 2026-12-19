"""Renders the model card (the dict served as JSON) as a styled HTML page.

Every value comes from the card itself, and is escaped, so the page can never
disagree with `/model-card.json`.
"""
from __future__ import annotations

from html import escape

CHECKING_LABELS = {
    "negative": "Overdrawn (A11)", "0_to_200": "Low balance (A12)",
    "200_plus": "Healthy balance (A13)", "none": "No checking account (A14)",
}
FAIRNESS_TITLES = {"personal_status_sex": "Sex", "age_group": "Age group", "foreign_worker": "Foreign worker"}
SMALL_GROUP = 30

CSS = """
:root { --bg:#f6f5f2; --card:#fff; --ink:#1d1d1f; --muted:#6b6b70; --line:#e4e2dc;
        --accent:#2f5d50; --accent-soft:#e3eee9; --warn:#a8461f; --warn-soft:#f8e9e1; --radius:14px; }
* { box-sizing:border-box; }
body { margin:0; font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--ink); }
header { padding:20px 28px; display:flex; justify-content:space-between; align-items:baseline; border-bottom:1px solid var(--line); background:var(--card); }
header h1 { font-size:18px; margin:0; letter-spacing:-.01em; }
header nav a { color:var(--muted); margin-left:18px; text-decoration:none; font-size:14px; }
header nav a:hover { color:var(--ink); }
main { max-width:860px; margin:28px auto 40px; padding:0 20px; display:grid; gap:22px; }
.top { display:flex; justify-content:space-between; align-items:baseline; gap:12px; flex-wrap:wrap; }
.top h2.page { margin:0; font-size:24px; text-transform:none; letter-spacing:-.01em; color:var(--ink); }
.raw { font-size:13px; color:var(--muted); text-decoration:none; border-bottom:1px solid var(--line); }
.raw:hover { color:var(--ink); }
.card { background:var(--card); border:1px solid var(--line); border-radius:var(--radius); padding:22px; }
h2 { font-size:15px; margin:0 0 14px; text-transform:uppercase; letter-spacing:.06em; color:var(--muted); font-weight:600; }
p { margin:0 0 10px; } p:last-child { margin-bottom:0; }
.muted { color:var(--muted); font-size:14px; }
.stats { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; margin:4px 0 16px; }
.stat { background:var(--bg); border-radius:10px; padding:12px 14px; }
.stat b { display:block; font-size:22px; letter-spacing:-.01em; }
.stat span { font-size:13px; color:var(--muted); }
table { width:100%; border-collapse:collapse; font-size:14px; margin:8px 0; }
th, td { text-align:left; padding:9px 10px; border-bottom:1px solid var(--line); }
th { font-weight:600; color:var(--muted); font-size:13px; }
td.num, th.num { text-align:right; font-variant-numeric:tabular-nums; }
tr.chosen td { background:var(--accent-soft); color:var(--accent); font-weight:600; }
.tag { display:inline-block; padding:2px 9px; border-radius:99px; font-size:12px; font-weight:600; background:var(--accent-soft); color:var(--accent); }
.tag.warn { background:var(--warn-soft); color:var(--warn); }
.note { background:var(--warn-soft); color:var(--warn); border-radius:10px; padding:10px 14px; font-size:14px; margin-top:10px; }
.ok { background:var(--accent-soft); color:var(--accent); border-radius:10px; padding:10px 14px; font-size:14px; margin-top:10px; }
ul { padding-left:18px; margin:6px 0; } li { margin:4px 0; }
.cm td.good { color:var(--accent); font-weight:600; } .cm td.bad { color:var(--warn); font-weight:600; }
footer { text-align:center; color:var(--muted); font-size:13px; padding:0 0 30px; }
"""


def _e(value: object) -> str:
    return escape(str(value))


def _pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}%"


def _title(key: str) -> str:
    return _e(key.replace("_", " ").capitalize())


def _overview(card: dict) -> str:
    comp = card["model_comparison"]
    chosen = card["model"]
    rows = "".join(
        f'<tr class="{"chosen" if name == chosen else ""}"><td>{_title(name)}{" (shipped)" if name == chosen else ""}</td>'
        f'<td class="num">{v["cv_roc_auc"]:.3f}</td></tr>' for name, v in comp.items())
    lr, gb = comp["logistic_regression"]["cv_roc_auc"], comp["gradient_boosting"]["cv_roc_auc"]
    cost = card["cost_matrix"]
    return f"""<section class="card"><h2>Overview &amp; model selection</h2>
  <p>A credit-risk model for a pay-in-4 checkout. It is trained on <b>{_e(card["dataset"])}</b> and
  decides approve or decline in real time, with reasons the shopper can read. Last trained {_e(card["trained_at"][:10])}.</p>
  <table><tr><th>Model (5-fold cross-validation)</th><th class="num">ROC AUC</th></tr>{rows}</table>
  <p>Gradient boosting scored {gb - lr:.3f} higher in cross-validation, but <b>logistic regression is what ships</b>.
  A credit decision has to be explainable, and a linear model's explanation is exact: each factor's contribution to the
  log-odds adds up to the score, rather than approximating it.</p>
  <p>The approval threshold (<b>approve below {_pct(card["decision_threshold"], 0)} estimated default risk</b>) minimises the dataset's
  cost matrix, where approving someone who defaults costs {cost["false_approve"]:g}x more than declining someone who would have paid
  ({cost["false_decline"]:g}). It was chosen on out-of-fold training predictions only.</p>
  <p class="muted">Inputs: {_e(", ".join(f.replace("_", " ") for f in card["features_used"]))}.<br>
  Never used: {_e(", ".join(f.replace("_", " ") for f in card["features_excluded"]))}.</p>
</section>"""


def _performance(card: dict) -> str:
    t = card["test_set"]
    c = t["confusion"]
    stat = lambda value, label: f'<div class="stat"><b>{value}</b><span>{label}</span></div>'  # noqa: E731
    return f"""<section class="card"><h2>Holdout test performance</h2>
  <p class="muted">Evaluated once, at the end, on {t["n"]} applicants the model never saw in training.</p>
  <div class="stats">
    {stat(f"{t['roc_auc']:.3f}", "ROC AUC")}
    {stat(f"{t['brier_score']:.3f}", "Brier score (lower is better)")}
    {stat(_pct(t["approval_rate"]), "Approval rate")}
    {stat(_pct(t["default_rate_among_approved"]), f"Default rate among approved (overall {_pct(t['default_rate_overall'], 0)})")}
  </div>
  <table><tr><th>Expected cost per applicant</th><th class="num">Cost</th></tr>
    <tr class="chosen"><td>With this model</td><td class="num">{t["expected_cost_per_applicant"]:.2f}</td></tr>
    <tr><td>Approve everyone (baseline)</td><td class="num">{t["expected_cost_if_approve_all"]:.2f}</td></tr></table>
  <table class="cm"><tr><th>Confusion matrix</th><th class="num">Declined</th><th class="num">Approved</th></tr>
    <tr><td>Would have defaulted</td><td class="num good">{c["declined_defaulters"]}</td><td class="num bad">{c["approved_defaulters"]}</td></tr>
    <tr><td>Would have repaid</td><td class="num bad">{c["declined_good"]}</td><td class="num good">{c["approved_good"]}</td></tr></table>
</section>"""


def _fairness(card: dict) -> str:
    rows = []
    for key, title in FAIRNESS_TITLES.items():
        block = card["fairness_check"].get(key)
        if not block:
            continue
        ratio = block["approval_rate_ratio_min_over_max"]
        groups = list(block["groups"].items())
        for i, (name, g) in enumerate(groups):
            small = ' <span class="tag warn">small sample</span>' if g["n"] < SMALL_GROUP else ""
            first = i == 0
            ratio_cell = (f'<td class="num" rowspan="{len(groups)}"><span class="tag {"" if ratio >= 0.8 else "warn"}">{ratio:.2f}</span></td>'
                          if first else "")
            rows.append(f'<tr><td>{_e(title) if first else ""}</td><td>{_title(name)}{small}</td><td class="num">{g["n"]}</td>'
                        f'<td class="num">{_pct(g["approval_rate"])}</td><td class="num">{_pct(g["default_rate_actual"])}</td>{ratio_cell}</tr>')
    age = card["fairness_check"].get("age_group")
    age_note = ""
    if age:
        g = age["groups"]
        young, old = g.get("under_25"), g.get("25_plus")
        if young and old:
            age_note = (f'<div class="note">Under-25s are approved at {_pct(young["approval_rate"], 0)} against {_pct(old["approval_rate"], 0)} '
                        f'for 25 and over, although age is not an input. Their actual default rate is also much higher '
                        f'({_pct(young["default_rate_actual"], 0)} vs {_pct(old["default_rate_actual"], 0)}), so the model picks it up through '
                        f'correlated features. In production this would be monitored and reviewed, not assumed away.</div>')
    return f"""<section class="card"><h2>Fairness audit</h2>
  <p class="muted">These attributes are not model inputs and the API rejects them. We still measure approval rates by group on the test set.
  The ratio is the lowest group approval rate divided by the highest (1.00 is parity; below 0.80 is flagged).</p>
  <table><tr><th>Attribute</th><th>Group</th><th class="num">n</th><th class="num">Approval rate</th><th class="num">Actual default rate</th><th class="num">Min / max ratio</th></tr>
  {"".join(rows)}</table>{age_note}
</section>"""


def _quirks(card: dict) -> str:
    q = card.get("dataset_quirks_and_production_caveats", {}).get("no_checking_account")
    if not q:
        return ""
    rows = "".join(
        f'<tr class="{"chosen" if k == "none" else ""}"><td>{_e(CHECKING_LABELS.get(k, k))}</td><td class="num">{_pct(v)}</td></tr>'
        for k, v in sorted(q["default_rate_by_checking_account"].items(), key=lambda kv: kv[1]))
    return f"""<section class="card"><h2>Dataset quirks &amp; production caveats</h2>
  <p><b>"No checking account" looks safe.</b> {_e(q["what"])} It is {q["n_no_account"]} applicants, with a default rate of
  {_pct(q["default_rate_no_account"])} against {_pct(q["default_rate_overall"], 0)} overall.</p>
  <table><tr><th>Checking account</th><th class="num">Actual default rate</th></tr>{rows}</table>
  <p>{_e(q["why"])}</p>
  <div class="ok"><b>In production.</b> {_e(q["production"])}</div>
  <p style="margin-top:10px"><b>In this demo.</b> {_e(q["in_this_demo"])}</p>
</section>"""


def _limitations(card: dict) -> str:
    items = "".join(f"<li>{_e(x)}</li>" for x in card["limitations"])
    return f'<section class="card"><h2>Limitations</h2><ul>{items}</ul></section>'


def render(card: dict) -> str:
    body = "".join([_overview(card), _performance(card), _fairness(card), _quirks(card), _limitations(card)])
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Model card · Pay in 4</title>
<style>{CSS}</style>
</head>
<body>
<header>
  <h1>Pay in 4 · checkout demo</h1>
  <nav><a href="/">Checkout</a><a href="/docs">API docs</a><a href="/model-card">Model card</a></nav>
</header>
<main>
  <div class="top"><h2 class="page">Model card</h2><a class="raw" href="/model-card.json">View raw JSON</a></div>
  {body}
</main>
<footer>Portfolio project. Not a real lender.</footer>
</body>
</html>
"""

import os
import pickle

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "svm.pkl")
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# (column name, label, [(value, text), ...]); check these match your training encoding
CHOICES = [
    ("Gender", "Gender", [(1, "Male"), (0, "Female")]),
    ("Married", "Married", [(1, "Yes"), (0, "No")]),
    ("Dependents", "Dependents", [(0, "0"), (1, "1"), (2, "2"), (3, "3 or more")]),
    ("Education", "Education", [(0, "Graduate"), (1, "Not graduate")]),
    ("Self_Employed", "Self-employed", [(0, "No"), (1, "Yes")]),
    ("Credit_History", "Credit history", [(1, "Meets guidelines"), (0, "Does not meet guidelines")]),
    ("Property_Area", "Property area", [(2, "Urban"), (1, "Semiurban"), (0, "Rural")]),
]
# (column name, label, placeholder, minimum)
NUMBERS = [
    ("ApplicantIncome", "Applicant income (monthly)", "5000", 0),
    ("CoapplicantIncome", "Co-applicant income (monthly)", "1500", 0),
    ("LoanAmount", "Loan amount (in thousands)", "128", 1),
    ("Loan_Amount_Term", "Loan term (months)", "360", 1),
]

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Loan eligibility check</title>
<link href="https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700&display=swap" rel="stylesheet">
<style>
:root{--ink:#10233f;--paper:#eef2f7;--card:#fff;--line:#cbd5e3;--blue:#2450d6;--yes:#0f7a52;--no:#b3352c}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font-family:Sora,system-ui,sans-serif}
main{max-width:1000px;margin:0 auto;padding:32px 20px;display:grid;grid-template-columns:1fr 2fr;gap:28px;align-items:start}
aside{background:var(--ink);color:#fff;border-radius:20px;padding:28px;position:sticky;top:20px}
h1{margin:0 0 12px;font-size:2rem;line-height:1.15}
aside p{line-height:1.6;color:#c7d3e8}
.result{margin-top:24px;padding:20px;border-radius:14px;background:#fff;color:var(--ink)}
.result strong{display:block;font-size:1.5rem;margin-bottom:6px}
.yes{border-left:10px solid var(--yes)}.yes strong{color:var(--yes)}
.no{border-left:10px solid var(--no)}.no strong{color:var(--no)}
form{background:var(--card);border-radius:20px;padding:28px;display:grid;grid-template-columns:1fr 1fr;gap:18px}
label{display:grid;gap:6px;font-size:.85rem;font-weight:600}
input,select{width:100%;padding:12px;border:1px solid var(--line);border-radius:10px;font:inherit;font-weight:400;background:#fff;color:var(--ink)}
input:focus,select:focus,button:focus-visible{outline:3px solid #9bb3f5;outline-offset:1px}
button{grid-column:1/-1;padding:15px;border:0;border-radius:10px;background:var(--blue);color:#fff;font:inherit;font-weight:700;cursor:pointer}
@media(max-width:760px){main{grid-template-columns:1fr}aside{position:static}}
@media(max-width:480px){form{grid-template-columns:1fr;padding:20px}}
</style>
</head>
<body>
<main>
<aside>
  <h1>Loan eligibility check</h1>
  <p>Enter the applicant's details to see what the model predicts. This is a demo, not a lending decision.</p>
  <div aria-live="polite">
  {% if result == "Y" %}<div class="result yes"><strong>Likely approved</strong>The model predicts approval.</div>
  {% elif result == "N" %}<div class="result no"><strong>Likely rejected</strong>The model predicts rejection.</div>
  {% elif error %}<div class="result no"><strong>Check your entries</strong>{{ error }}</div>{% endif %}
  </div>
</aside>
<form method="post">
  {% for name, label, hint, low in numbers %}
  <label>{{ label }}
    <input type="number" step="any" min="{{ low }}" name="{{ name }}" placeholder="e.g. {{ hint }}" value="{{ form.get(name, '') }}" required>
  </label>
  {% endfor %}
  {% for name, label, options in choices %}
  <label>{{ label }}
    <select name="{{ name }}">
      {% for value, text in options %}<option value="{{ value }}" {% if form.get(name) == value|string %}selected{% endif %}>{{ text }}</option>{% endfor %}
    </select>
  </label>
  {% endfor %}
  <button type="submit">Check eligibility</button>
</form>
</main>
</body>
</html>"""


@app.route("/", methods=["GET", "POST"])
def home():
    result = error = None
    if request.method == "POST":
        try:
            row = {}
            for name, label, options in CHOICES:
                value = int(request.form[name])
                if value not in [v for v, _ in options]:
                    raise ValueError
                row[name] = value
            for name, label, _, low in NUMBERS:
                value = float(request.form[name])
                if not low <= value < float("inf"):
                    raise ValueError
                row[name] = value
            data = pd.DataFrame([row])[list(model.feature_names_in_)]
            result = model.predict(data)[0]
        except (KeyError, ValueError):
            error = "Fill in every field with a valid, non-negative number."
    return render_template_string(PAGE, choices=CHOICES, numbers=NUMBERS,
                                  form=request.form, result=result, error=error)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))

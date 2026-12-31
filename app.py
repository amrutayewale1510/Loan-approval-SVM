import os
import pickle

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "svm.pkl")
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# Dropdowns: (field, label, [(value sent to the model, text shown)])
# These codes assume alphabetical label encoding. Match them to your training notebook.
SELECTS = [
    ("Gender", "Gender", [(1, "Male"), (0, "Female")]),
    ("Married", "Married", [(1, "Yes"), (0, "No")]),
    ("Dependents", "Dependents", [(0, "0"), (1, "1"), (2, "2"), (3, "3+")]),
    ("Education", "Education", [(0, "Graduate"), (1, "Not Graduate")]),
    ("Self_Employed", "Self Employed", [(0, "No"), (1, "Yes")]),
    ("Credit_History", "Credit History", [(1, "Meets guidelines"), (0, "Does not meet guidelines")]),
    ("Property_Area", "Property Area", [(0, "Rural"), (1, "Semiurban"), (2, "Urban")]),
]

# Number boxes: (field, label, example, minimum)
NUMBERS = [
    ("ApplicantIncome", "Applicant Income (monthly)", 5000, 0),
    ("CoapplicantIncome", "Co-applicant Income (monthly)", 1500, 0),
    ("LoanAmount", "Loan Amount (in thousands)", 128, 1),
    ("Loan_Amount_Term", "Loan Term (months)", 360, 1),
]

PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Loan Eligibility Predictor</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: system-ui, "Segoe UI", Roboto, sans-serif; min-height: 100vh;
         background: linear-gradient(135deg, #1e3a8a, #6d28d9); padding: 32px 16px; color: #1f2937; }
  .card { max-width: 760px; margin: auto; background: #fff; border-radius: 20px; overflow: hidden;
          box-shadow: 0 24px 60px rgba(0,0,0,.3); }
  header { padding: 28px 32px; background: #f5f3ff; border-bottom: 1px solid #e5e7eb; }
  h1 { font-size: 1.7rem; color: #312e81; }
  header p { margin-top: 6px; color: #6b7280; }
  form { padding: 28px 32px; display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
  label { display: block; font-size: .85rem; font-weight: 600; margin-bottom: 6px; }
  input, select { width: 100%; padding: 11px 12px; font-size: 1rem; border: 1px solid #d1d5db;
                  border-radius: 10px; background: #fff; }
  input:focus, select:focus { outline: 3px solid #c4b5fd; border-color: #7c3aed; }
  button { grid-column: 1 / -1; padding: 14px; font-size: 1.05rem; font-weight: 700; color: #fff; border: 0;
           border-radius: 12px; cursor: pointer; background: linear-gradient(90deg, #4f46e5, #7c3aed); }
  button:hover { filter: brightness(1.1); }
  .result { margin: 24px 32px 0; padding: 18px; border-radius: 12px; text-align: center;
            font-size: 1.2rem; font-weight: 700; }
  .yes { background: #dcfce7; color: #166534; }
  .no, .error { background: #fee2e2; color: #991b1b; }
  footer { padding: 0 32px 24px; text-align: center; font-size: .8rem; color: #9ca3af; }
  @media (max-width: 600px) { form { grid-template-columns: 1fr; padding: 22px; } header { padding: 22px; } }
</style>
</head>
<body>
  <main class="card">
    <header>
      <h1>&#127974; Loan Eligibility Predictor</h1>
      <p>Enter the applicant's details to get a prediction from the SVM model.</p>
    </header>

    {% if result %}<div class="result {{ kind }}">{{ result }}</div>{% endif %}

    <form method="post" action="/">
      {% for name, label, options in selects %}
      <div>
        <label for="{{ name }}">{{ label }}</label>
        <select id="{{ name }}" name="{{ name }}">
          {% for value, text in options %}
          <option value="{{ value }}" {% if form.get(name) == value|string %}selected{% endif %}>{{ text }}</option>
          {% endfor %}
        </select>
      </div>
      {% endfor %}
      {% for name, label, example, minimum in numbers %}
      <div>
        <label for="{{ name }}">{{ label }}</label>
        <input id="{{ name }}" name="{{ name }}" type="number" step="any" min="{{ minimum }}" required
               placeholder="e.g. {{ example }}" value="{{ form.get(name, '') }}">
      </div>
      {% endfor %}
      <button type="submit">Check Eligibility</button>
    </form>
    <footer>Demo project. This is not a real loan decision.</footer>
  </main>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    result, kind = None, None
    if request.method == "POST":
        try:
            values = {}
            for name, _, options in SELECTS:
                value = int(request.form[name])
                if value not in [v for v, _ in options]:
                    raise ValueError
                values[name] = value
            for name, _, _, minimum in NUMBERS:
                value = float(request.form[name])
                if not minimum <= value < float("inf"):
                    raise ValueError
                values[name] = value

            # Same column order as during training
            data = pd.DataFrame([values])[list(model.feature_names_in_)]
            if model.predict(data)[0] == "Y":
                result, kind = "Loan likely to be APPROVED", "yes"
            else:
                result, kind = "Loan likely to be REJECTED", "no"
        except (KeyError, ValueError):
            result, kind = "Please fill in every field with a valid value.", "error"

    return render_template_string(PAGE, selects=SELECTS, numbers=NUMBERS,
                                  form=request.form, result=result, kind=kind)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))

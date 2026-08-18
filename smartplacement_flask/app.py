import json
import math
import pickle
from pathlib import Path

from flask import Flask, render_template, request, jsonify

BASE_DIR = Path(__file__).resolve().parent

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Load trained model + precomputed data once at startup
# ---------------------------------------------------------------------------
with open(BASE_DIR / "model" / "model.pkl", "rb") as f:
    MODEL = pickle.load(f)

with open(BASE_DIR / "data" / "analytics.json") as f:
    ANALYTICS = json.load(f)

with open(BASE_DIR / "data" / "students.json") as f:
    STUDENTS = json.load(f)


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------
def standardize(raw_values):
    return [
        (v - m) / s
        for v, m, s in zip(raw_values, MODEL["scaler_mean"], MODEL["scaler_scale"])
    ]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


def predict(raw_values):
    z = standardize(raw_values)
    logit = dot(z, MODEL["clf_coef"]) + MODEL["clf_intercept"]
    p_placed = sigmoid(logit)
    p_not = 1 - p_placed
    placed = p_placed >= 0.5

    salary = None
    if placed:
        salary = dot(z, MODEL["reg_coef"]) + MODEL["reg_intercept"]
        salary = max(2.5, round(salary, 2))

    contribs = [
        {
            "name": MODEL["labels"][feat],
            "value": round(zi * coef, 3),
        }
        for feat, zi, coef in zip(MODEL["features"], z, MODEL["clf_coef"])
    ]
    contribs.sort(key=lambda c: abs(c["value"]), reverse=True)

    return {
        "placed": placed,
        "prob_placed": round(p_placed * 100, 1),
        "prob_not_placed": round(p_not * 100, 1),
        "salary": salary,
        "top_factors": contribs[:4],
    }


# ---------------------------------------------------------------------------
# Dashboard-level summary numbers (also reused on the dashboard page)
# ---------------------------------------------------------------------------
def dashboard_stats():
    return {
        "total": ANALYTICS["total"],
        "placed": ANALYTICS["placed"],
        "not_placed": ANALYTICS["not_placed"],
        "placement_rate": ANALYTICS["placement_rate"],
        "not_placed_rate": round(100 - ANALYTICS["placement_rate"], 2),
        "avg_salary_placed": ANALYTICS["avg_salary_placed"],
    }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def dashboard():
    return render_template(
        "dashboard.html",
        active="dashboard",
        stats=dashboard_stats(),
        salary_labels=ANALYTICS["salary_dist_labels"],
        salary_counts=ANALYTICS["salary_dist_counts"],
    )


@app.route("/predict", methods=["GET", "POST"])
def predict_page():
    result = None
    form_values = {
        "cgpa": 8.45,
        "internships": 2,
        "projects": 3,
        "aptitude": 78,
        "soft_skills": 8,
        "backlogs": 0,
        "extra_curricular": 7,
        "communication": 8,
    }

    if request.method == "POST":
        try:
            form_values = {
                "cgpa": float(request.form.get("cgpa", 0)),
                "internships": float(request.form.get("internships", 0)),
                "projects": float(request.form.get("projects", 0)),
                "aptitude": float(request.form.get("aptitude", 0)),
                "soft_skills": float(request.form.get("soft_skills", 0)),
                "backlogs": float(request.form.get("backlogs", 0)),
                "extra_curricular": float(request.form.get("extra_curricular", 0)),
                "communication": float(request.form.get("communication", 0)),
            }
            raw = [
                form_values["cgpa"],
                form_values["internships"],
                form_values["projects"],
                form_values["aptitude"],
                form_values["soft_skills"],
                1 if form_values["backlogs"] >= 1 else 0,
                form_values["extra_curricular"],
                form_values["communication"],
            ]
            result = predict(raw)
        except (ValueError, TypeError):
            result = None

    return render_template(
        "predict.html",
        active="predict",
        form_values=form_values,
        result=result,
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON endpoint used by the fetch()-based inline prediction on the Predict page."""
    data = request.get_json(force=True)
    try:
        raw = [
            float(data.get("cgpa", 0)),
            float(data.get("internships", 0)),
            float(data.get("projects", 0)),
            float(data.get("aptitude", 0)),
            float(data.get("soft_skills", 0)),
            1 if float(data.get("backlogs", 0)) >= 1 else 0,
            float(data.get("extra_curricular", 0)),
            float(data.get("communication", 0)),
        ]
    except (TypeError, ValueError):
        return jsonify({"error": "invalid input"}), 400

    return jsonify(predict(raw))


@app.route("/students")
def students_page():
    query = request.args.get("q", "").strip().lower()
    status = request.args.get("status", "all")
    tier = request.args.get("tier", "all")
    page = max(1, int(request.args.get("page", 1)))
    per_page = 10

    rows = STUDENTS
    if status != "all":
        rows = [r for r in rows if str(r["PlacementStatus"]) == status]
    if tier != "all":
        rows = [r for r in rows if r["CollegeTier"] == tier]
    if query:
        rows = [
            r for r in rows
            if query in str(r["StudentID"]).lower()
            or query in r["City"].lower()
            or query in r["Stream"].lower()
            or query in r["Gender"].lower()
        ]

    total_rows = len(rows)
    total_pages = max(1, math.ceil(total_rows / per_page))
    page = min(page, total_pages)
    start = (page - 1) * per_page
    page_rows = rows[start:start + per_page]

    return render_template(
        "students.html",
        active="students",
        rows=page_rows,
        query=request.args.get("q", ""),
        status=status,
        tier=tier,
        page=page,
        total_pages=total_pages,
        total_rows=total_rows,
    )


@app.route("/analytics")
def analytics_page():
    return render_template(
        "analytics.html",
        active="analytics",
        a=ANALYTICS,
    )


@app.route("/about")
def about_page():
    return render_template(
        "about.html",
        active="about",
        model=MODEL,
    )


@app.route("/help")
def help_page():
    return render_template("help.html", active="help")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)

"""
Trains the SmartPlacement models on the provided dataset and exports:
  - model/model.pkl        -> dict with scaler + logistic regression + linear regression params
  - data/analytics.json    -> precomputed dataset-wide stats for the Analytics page
  - data/students.json     -> a sample of student records for the Students page

Feature set matches the Predict form exactly:
  CGPA (0-10), Internships, Projects, AptitudeTestScore (0-100),
  SoftSkillsRating (0-10), Backlogs (0/1), ExtraCurricular (0-10),
  CommunicationSkills (0-10)
"""
import json
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_absolute_error

SRC_CSV = "/mnt/user-data/uploads/1785131535376_placement_predict_50k_Dataset.csv"

df = pd.read_csv(SRC_CSV)

# ---- fill missing values ----
for c in ["Workshops", "AptitudeTestScore", "SoftSkillsRating", "CodingTestScore", "MockInterviewScore"]:
    df[c] = df[c].fillna(df[c].median())

# ---- build features matching the UI exactly ----
df["Backlogs"] = (df["HistoryOfBacklogs"] == "Yes").astype(int)
df["SoftSkillsRating10"] = (df["SoftSkillsRating"] * 2).clip(0, 10)          # dataset ~0-5 -> UI 0-10
df["ExtraCurricular10"] = df["ExtraCurricular"] * 10                          # dataset 0/1  -> UI 0-10
df["CommunicationSkills10"] = (df["MockInterviewScore"] / 10).clip(0, 10)     # dataset 0-100 -> UI 0-10

FEATURES = [
    "CGPA", "Internships", "Projects", "AptitudeTestScore",
    "SoftSkillsRating10", "Backlogs", "ExtraCurricular10", "CommunicationSkills10",
]
LABELS = {
    "CGPA": "CGPA",
    "Internships": "Internships",
    "Projects": "Projects",
    "AptitudeTestScore": "Aptitude Score",
    "SoftSkillsRating10": "Soft Skills",
    "Backlogs": "Backlog History",
    "ExtraCurricular10": "Extra-curriculars",
    "CommunicationSkills10": "Communication Skills",
}

X = df[FEATURES].values
y_clf = df["PlacementStatus"].values

scaler = StandardScaler()
Xs = scaler.fit_transform(X)

Xtr, Xte, ytr, yte = train_test_split(Xs, y_clf, test_size=0.2, random_state=42, stratify=y_clf)
clf = LogisticRegression(max_iter=1000)
clf.fit(Xtr, ytr)
clf_acc = accuracy_score(yte, clf.predict(Xte))
print("Placement classifier accuracy:", clf_acc)

placed = df[df["PlacementStatus"] == 1]
Xp = placed[FEATURES].values
yp = placed["Salary Package"].values
Xps = scaler.transform(Xp)
Xtr2, Xte2, ytr2, yte2 = train_test_split(Xps, yp, test_size=0.2, random_state=42)
reg = LinearRegression()
reg.fit(Xtr2, ytr2)
salary_mae = mean_absolute_error(yte2, reg.predict(Xte2))
print("Salary regressor MAE:", salary_mae)

model_bundle = {
    "features": FEATURES,
    "labels": LABELS,
    "scaler_mean": scaler.mean_.tolist(),
    "scaler_scale": scaler.scale_.tolist(),
    "clf_coef": clf.coef_[0].tolist(),
    "clf_intercept": float(clf.intercept_[0]),
    "reg_coef": reg.coef_.tolist(),
    "reg_intercept": float(reg.intercept_),
    "clf_accuracy": float(clf_acc),
    "salary_mae": float(salary_mae),
}
with open("/home/claude/smartplacement_flask/model/model.pkl", "wb") as f:
    pickle.dump(model_bundle, f)

# ---------------- Analytics (dataset-wide) ----------------
total = len(df)
placed_n = int(df["PlacementStatus"].sum())
not_placed_n = total - placed_n

bins = [4, 5, 6, 7, 8, 9, 10]
bin_labels = ["4-5", "5-6", "6-7", "7-8", "8-9", "9-10"]
df["cgpa_bin"] = pd.cut(df["CGPA"], bins=bins, labels=bin_labels, include_lowest=True)
cgpa_rate = (df.groupby("cgpa_bin", observed=True)["PlacementStatus"].mean() * 100).round(1)

stream_counts = df["Stream"].value_counts()
stream_pct = (stream_counts / total * 100).round(1)
stream_placement_rate = (df.groupby("Stream")["PlacementStatus"].mean() * 100).round(1)

tier_rate = (df.groupby("CollegeTier")["PlacementStatus"].mean() * 100).round(1)

salary_bins = [0, 4, 8, 12, 16, 20, 100]
salary_labels = ["0-4", "4-8", "8-12", "12-16", "16-20", "20+"]
placed_df = df[df["PlacementStatus"] == 1].copy()
placed_df["salary_bin"] = pd.cut(placed_df["Salary Package"], bins=salary_bins, labels=salary_labels, include_lowest=True)
salary_dist = placed_df["salary_bin"].value_counts().reindex(salary_labels, fill_value=0)

analytics = {
    "total": total,
    "placed": placed_n,
    "not_placed": not_placed_n,
    "placement_rate": round(placed_n / total * 100, 2),
    "avg_salary_placed": round(float(placed_df["Salary Package"].mean()), 2),
    "avg_cgpa_placed": round(float(placed_df["CGPA"].mean()), 2),
    "avg_aptitude": round(float(df["AptitudeTestScore"].mean()), 2),
    "cgpa_bin_labels": bin_labels,
    "cgpa_bin_rates": cgpa_rate.reindex(bin_labels).fillna(0).tolist(),
    "stream_labels": stream_counts.index.tolist(),
    "stream_pct": stream_pct.reindex(stream_counts.index).tolist(),
    "stream_placement_labels": stream_placement_rate.index.tolist(),
    "stream_placement_rates": stream_placement_rate.tolist(),
    "tier_labels": tier_rate.index.tolist(),
    "tier_rates": tier_rate.tolist(),
    "salary_dist_labels": salary_labels,
    "salary_dist_counts": salary_dist.tolist(),
}
with open("/home/claude/smartplacement_flask/data/analytics.json", "w") as f:
    json.dump(analytics, f, indent=2)

# ---------------- Students sample ----------------
sample = df.sample(300, random_state=1)[
    ["StudentID", "Gender", "City", "CollegeTier", "Stream", "CGPA",
     "Internships", "Projects", "AptitudeTestScore", "PlacementStatus", "Salary Package"]
].rename(columns={"Salary Package": "Salary"})
sample = sample.round({"CGPA": 2, "AptitudeTestScore": 1, "Salary": 2})
sample.to_json("/home/claude/smartplacement_flask/data/students.json", orient="records")

print("Exported model.pkl, analytics.json, students.json")
print(json.dumps(analytics, indent=2)[:800])

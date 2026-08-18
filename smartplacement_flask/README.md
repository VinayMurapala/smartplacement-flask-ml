# SmartPlacement — Student Placement Prediction System (Flask)

A working Flask web app that predicts student placement status and estimated
salary using a logistic regression + linear regression model trained on the
provided 50,000-row dataset.

## Setup

```bash
pip install -r requirements.txt
```

The model is already trained and included as `model/model.pkl`, along with
precomputed `data/analytics.json` and `data/students.json`. If you want to
retrain on your own copy of the dataset, edit the `SRC_CSV` path in
`model/train_model.py` and run:

```bash
python model/train_model.py
```

## Run

```bash
python run.py
```

Then open **http://127.0.0.1:5000** in your browser.

## Pages

| Route         | Description                                              |
|---------------|-----------------------------------------------------------|
| `/`           | Dashboard — dataset totals, placement split, salary chart |
| `/predict`    | Predict Placement — form + live result via `/api/predict` |
| `/students`   | Students list — search, filter by status/tier, pagination |
| `/analytics`  | Analytics — placement rate by CGPA range, branch, tier    |
| `/about`      | Model details and accuracy                                |
| `/help`       | Quick usage guide                                          |

## Project structure

```
smartplacement_flask/
├── app.py                  # Flask routes + inference logic
├── run.py                  # Entry point (python run.py)
├── requirements.txt
├── model/
│   ├── train_model.py      # Trains & pickles the model
│   └── model.pkl           # Trained model bundle (scaler + coefficients)
├── data/
│   ├── analytics.json      # Precomputed dataset-wide stats
│   └── students.json       # Sample of 300 student records
├── static/
│   └── css/style.css
└── templates/
    ├── base.html
    ├── dashboard.html
    ├── predict.html
    ├── students.html
    ├── analytics.html
    ├── about.html
    └── help.html
```

from flask import Flask, render_template, request
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

df = pd.read_csv("student_performance_dataset.csv")

le = LabelEncoder()
df["encoder_pass_fail"] = le.fit_transform(df["Pass_Fail"])
features = [
    "Study_Hours_per_Week",
    "Attendance_Rate",
    "Past_Exam_Scores"
]
scaler = StandardScaler()
df[features] = scaler.fit_transform(df[features])
X = df[features]
y = df["encoder_pass_fail"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression()
model.fit(X_train, y_train)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    study = float(request.form["study_hours"])
    attendance = float(request.form["attendance"])
    score = float(request.form["exam_score"])

    user = pd.DataFrame(
        [[study, attendance, score]],
        columns=features
    )

    user = scaler.transform(user)

    prediction = model.predict(user)[0]

    result = "Pass " if prediction == 1 else "Fail "

    return render_template("result.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)
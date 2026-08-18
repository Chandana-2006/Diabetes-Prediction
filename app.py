from flask import Flask, render_template, request
import numpy as np
import joblib

# Create Flask application
app = Flask(__name__)


# ============================================================
# LOAD MACHINE LEARNING FILES
# ============================================================

model = joblib.load("diabetes_model.pkl")
imputer = joblib.load("imputer.pkl")
scaler = joblib.load("scaler.pkl")


# ============================================================
# HOME PAGE
# ============================================================

@app.route("/")
def home():
    return render_template("index.html")


# ============================================================
# PREDICTION
# ============================================================

@app.route("/predict", methods=["POST"])
def predict():

    try:
        # Get values from the HTML form

        pregnancies = float(request.form["pregnancies"])

        glucose = float(request.form["glucose"])

        blood_pressure = float(
            request.form["blood_pressure"]
        )

        skin_thickness = float(
            request.form["skin_thickness"]
        )

        insulin = float(
            request.form["insulin"]
        )

        bmi = float(
            request.form["bmi"]
        )

        diabetes_pedigree = float(
            request.form["diabetes_pedigree"]
        )

        age = float(
            request.form["age"]
        )


        # ====================================================
        # CREATE INPUT DATA
        # ====================================================

        input_data = np.array([[
            pregnancies,
            glucose,
            blood_pressure,
            skin_thickness,
            insulin,
            bmi,
            diabetes_pedigree,
            age
        ]], dtype=float)


        # ====================================================
        # REPLACE INVALID ZERO VALUES WITH NaN
        # Same preprocessing used during training
        # ====================================================

        if glucose == 0:
            input_data[0][1] = np.nan

        if blood_pressure == 0:
            input_data[0][2] = np.nan

        if skin_thickness == 0:
            input_data[0][3] = np.nan

        if insulin == 0:
            input_data[0][4] = np.nan

        if bmi == 0:
            input_data[0][5] = np.nan


        # ====================================================
        # APPLY MEDIAN IMPUTATION
        # ====================================================

        input_data = imputer.transform(input_data)


        # ====================================================
        # APPLY FEATURE SCALING
        # ====================================================

        input_data = scaler.transform(input_data)


        # ====================================================
        # MAKE PREDICTION
        # ====================================================

        prediction = model.predict(input_data)[0]


        # ====================================================
        # PREDICTION PROBABILITY
        # ====================================================

        probability = model.predict_proba(input_data)[0][1]

        probability_percentage = round(
            probability * 100,
            2
        )


        # ====================================================
        # CREATE RESULT
        # ====================================================

        if prediction == 1:

            result = "Diabetes is Predicted"

            message = (
                "The model predicts a higher likelihood "
                "of diabetes based on the information provided."
            )

        else:

            result = "No Diabetes is Predicted"

            message = (
                "The model predicts a lower likelihood "
                "of diabetes based on the information provided."
            )


        # ====================================================
        # SHOW RESULT PAGE
        # ====================================================

        return render_template(
            "result.html",
            result=result,
            message=message,
            probability=probability_percentage
        )


    except Exception as e:

        return render_template(
            "result.html",
            result="Prediction Error",
            message=str(e),
            probability=None
        )


# ============================================================
# START FLASK SERVER
# ============================================================

if __name__ == "__main__":

    print()
    print("=" * 60)
    print("DIABETES PREDICTION WEB APPLICATION")
    print("=" * 60)
    print()
    print("Starting Flask server...")
    print()
    print("Open this address in your browser:")
    print("http://127.0.0.1:5000")
    print()
    print("Do NOT close this terminal.")
    print("=" * 60)

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False
    )
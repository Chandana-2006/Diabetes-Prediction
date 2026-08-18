import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# 1. LOAD DATASET
# ============================================================

print("=" * 70)
print("DIABETES PREDICTION PROJECT")
print("=" * 70)

data = pd.read_csv("diabetes.csv")

print("\nDataset loaded successfully.")

print("\nDataset shape:")
print(data.shape)

print("\nFirst 5 rows:")
print(data.head())


# ============================================================
# 2. CHECK DATASET INFORMATION
# ============================================================

print("\nDataset information:")
data.info()

print("\nMissing values before cleaning:")
print(data.isnull().sum())


# ============================================================
# 3. REPLACE INVALID ZERO VALUES WITH NaN
# ============================================================

columns_with_zeros = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

print("\nZero values before cleaning:")
print((data[columns_with_zeros] == 0).sum())

# Replace zero values with NaN
data[columns_with_zeros] = data[columns_with_zeros].replace(
    0, np.nan
)

print("\nMissing values after replacing invalid zeros:")
print(data.isnull().sum())


# ============================================================
# 4. SEPARATE FEATURES AND TARGET
# ============================================================

X = data.drop("Outcome", axis=1)

y = data["Outcome"]

print("\nFeatures:")
print(X.columns.tolist())

print("\nTarget:")
print("Outcome")

print("\nTarget distribution:")
print(y.value_counts())


# ============================================================
# 5. SPLIT DATA INTO TRAINING AND TESTING
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining data shape:")
print(X_train.shape)

print("\nTesting data shape:")
print(X_test.shape)


# ============================================================
# 6. HANDLE MISSING VALUES
# ============================================================

imputer = SimpleImputer(strategy="median")

# Learn median from training data and transform training data
X_train = imputer.fit_transform(X_train)

# Use training medians for test data
X_test = imputer.transform(X_test)

print("\nMissing values handled using median.")


# ============================================================
# 7. FEATURE SCALING
# ============================================================

scaler = StandardScaler()

# Fit scaler only on training data
X_train_scaled = scaler.fit_transform(X_train)

# Transform test data using same scaler
X_test_scaled = scaler.transform(X_test)

print("Feature scaling completed.")


# ============================================================
# 8. CREATE MACHINE LEARNING MODELS
# ============================================================

models = {

    "Logistic Regression": LogisticRegression(
        random_state=42
    ),

    "KNN": KNeighborsClassifier(
        n_neighbors=5
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "SVM": SVC(
        kernel="linear",
        random_state=42
    ),

    "Naive Bayes": GaussianNB(),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}


# ============================================================
# 9. TRAIN AND EVALUATE ALL MODELS
# ============================================================

results = []

trained_models = {}

for name, model in models.items():

    print("\n")
    print("=" * 70)
    print(name)
    print("=" * 70)

    # Train model
    model.fit(X_train_scaled, y_train)

    # Save trained model in dictionary
    trained_models[name] = model

    # Make predictions
    y_pred = model.predict(X_test_scaled)

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    # Store results
    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    # Display results
    print("\nAccuracy:")
    print(accuracy)

    print("\nAccuracy Percentage:")
    print(f"{accuracy * 100:.2f}%")

    print("\nPrecision:")
    print(precision)

    print("\nRecall:")
    print(recall)

    print("\nF1 Score:")
    print(f1)

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))


# ============================================================
# 10. MODEL COMPARISON
# ============================================================

results_df = pd.DataFrame(results)

print("\n\n")
print("=" * 70)
print("MODEL COMPARISON")
print("=" * 70)

print(
    results_df.to_string(
        index=False
    )
)


# ============================================================
# 11. FIND BEST MODEL
# ============================================================

best_model_name = results_df.loc[
    results_df["Accuracy"].idxmax(),
    "Model"
]

best_accuracy = results_df.loc[
    results_df["Accuracy"].idxmax(),
    "Accuracy"
]

best_model = trained_models[best_model_name]

print("\n")
print("=" * 70)
print("BEST MODEL")
print("=" * 70)

print("Model:", best_model_name)
print(f"Accuracy: {best_accuracy * 100:.2f}%")


# ============================================================
# 12. FINAL RANDOM FOREST EVALUATION
# ============================================================

# Our expected best model is Random Forest.
# The code automatically selects the model with highest accuracy.

y_best_pred = best_model.predict(X_test_scaled)

print("\nFinal Best Model Classification Report:")
print(
    classification_report(
        y_test,
        y_best_pred,
        zero_division=0
    )
)

print("Final Best Model Confusion Matrix:")
print(
    confusion_matrix(
        y_test,
        y_best_pred
    )
)


# ============================================================
# 13. SAVE BEST MODEL
# ============================================================

joblib.dump(
    best_model,
    "diabetes_model.pkl"
)

print("\nBest model saved as:")
print("diabetes_model.pkl")


# ============================================================
# 14. SAVE IMPUTER
# ============================================================

joblib.dump(
    imputer,
    "imputer.pkl"
)

print("Imputer saved as:")
print("imputer.pkl")


# ============================================================
# 15. SAVE SCALER
# ============================================================

joblib.dump(
    scaler,
    "scaler.pkl"
)

print("Scaler saved as:")
print("scaler.pkl")


# ============================================================
# 16. SAVE FEATURE NAMES
# ============================================================

feature_names = X.columns.tolist()

joblib.dump(
    feature_names,
    "feature_names.pkl"
)

print("Feature names saved as:")
print("feature_names.pkl")


# ============================================================
# 17. PROJECT COMPLETION MESSAGE
# ============================================================

print("\n")
print("=" * 70)
print("MODEL TRAINING COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nFiles created:")

print("1. diabetes_model.pkl")
print("2. imputer.pkl")
print("3. scaler.pkl")
print("4. feature_names.pkl")

print("\nBest Model:")
print(best_model_name)

print(f"Best Accuracy: {best_accuracy * 100:.2f}%")

print("\nYou can now use the saved model to build the Flask web application.")
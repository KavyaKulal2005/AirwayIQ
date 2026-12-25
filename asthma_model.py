"""
AirwayIQ — Respiratory Risk, Disease & Severity Prediction
Converted from Jupyter notebook export: asthama final (1).pdf
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold, cross_validate
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier


def main():
    # 1. Load dataset
    data = pd.read_csv("asthma_full_system_dataset_2000.csv")
    print(data.head())
    print("Shape:", data.shape)
    print("Columns:", data.columns)
    print(data.info())

    # 2. Handle missing values
    for col in data.columns:
        if data[col].dtype == "object":
            data[col] = data[col].fillna(data[col].mode()[0])
        elif pd.api.types.is_numeric_dtype(data[col]):
            data[col] = data[col].fillna(data[col].mean())
        else:
            data[col] = data[col].fillna(data[col].mode()[0])

    # 3. Clean data
    data.drop_duplicates(inplace=True)
    data = data[data["BMI"] < 50].copy()

    # 4. Encode categorical columns
    le_dict = {}
    for col in data.columns:
        if data[col].dtype == "object" or str(data[col].dtype) == "str":
            le = LabelEncoder()
            data[col] = le.fit_transform(data[col].astype(str))
            le_dict[col] = le

    # 5. Prepare features and targets
    X = data.drop(["Asthma", "Severity", "Disease_Type"], axis=1)
    y_asthma = data["Asthma"]
    y_severity = data["Severity"]
    y_disease = data["Disease_Type"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    print("Scaled feature matrix shape:", X_scaled.shape)

    # 6. Class distribution
    print("\nAsthma Class Distribution")
    print(y_asthma.value_counts())
    print("\nPercentage Distribution")
    print(y_asthma.value_counts(normalize=True) * 100)

    # 7. Repeated Stratified K-Fold Cross-Validation
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision_weighted",
        "recall": "recall_weighted",
        "f1": "f1_weighted",
    }

    rf_cv_model = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
    gb_cv_model = GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, random_state=42)
    mlp_cv_model = MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu", solver="adam", max_iter=500, random_state=42)

    for name, model in [
        ("RANDOM FOREST (CV)", rf_cv_model),
        ("GRADIENT BOOSTING (CV)", gb_cv_model),
        ("MLP CLASSIFIER (CV)", mlp_cv_model),
    ]:
        results = cross_validate(model, X_scaled, y_asthma, cv=cv, scoring=scoring)
        print(f"\n==============================\n{name}\n==============================")
        print("Accuracy :", round(results["test_accuracy"].mean(), 4))
        print("Precision:", round(results["test_precision"].mean(), 4))
        print("Recall   :", round(results["test_recall"].mean(), 4))
        print("F1 Score :", round(results["test_f1"].mean(), 4))

    # 8. Feature importance (Random Forest)
    rf_cv_model.fit(X_scaled, y_asthma)
    importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": rf_cv_model.feature_importances_,
    }).sort_values(by="Importance", ascending=False)
    print("\nTop Important Features")
    print(importance.head(10))

    # 9. Train/Test Split (80/20)
    X_train, X_test, yA_train, yA_test = train_test_split(X_scaled, y_asthma, test_size=0.2, random_state=42)
    _, _, yS_train, yS_test = train_test_split(X_scaled, y_severity, test_size=0.2, random_state=42)
    _, _, yD_train, yD_test = train_test_split(X_scaled, y_disease, test_size=0.2, random_state=42)

    # 10. Train models
    model_asthma = RandomForestClassifier(random_state=42)
    model_asthma.fit(X_train, yA_train)
    model_severity = RandomForestClassifier(random_state=42)
    model_severity.fit(X_train, yS_train)

    lr_asthma = LogisticRegression(max_iter=1000)
    lr_asthma.fit(X_train, yA_train)
    lr_severity = LogisticRegression(max_iter=1000)
    lr_severity.fit(X_train, yS_train)
    lr_disease = LogisticRegression(max_iter=1000)
    lr_disease.fit(X_train, yD_train)

    dt_asthma = DecisionTreeClassifier(random_state=42)
    dt_asthma.fit(X_train, yA_train)

    # 11. Evaluate models on test set
    preds = {
        "Random Forest": model_asthma.predict(X_test),
        "Logistic Regression": lr_asthma.predict(X_test),
        "Decision Tree": dt_asthma.predict(X_test),
    }

    print("\n===== MODEL COMPARISON =====")
    accuracies = {}
    for name, pred in preds.items():
        acc = accuracy_score(yA_test, pred)
        prec = precision_score(yA_test, pred, average="weighted")
        rec = recall_score(yA_test, pred, average="weighted")
        f1 = f1_score(yA_test, pred, average="weighted")
        accuracies[name] = acc
        print(f"\n{name}:")
        print("  Accuracy :", round(acc, 4))
        print("  Precision:", round(prec, 4))
        print("  Recall   :", round(rec, 4))
        print("  F1 Score :", round(f1, 4))
        print(f"\n{name} Classification Report:\n", classification_report(yA_test, pred))

    best_model_name = max(accuracies, key=accuracies.get)
    print("\nBest Model:", best_model_name)

    # Helper functions for patient prediction
    def get_risk_factors(input_data):
        risk = []
        if input_data["Smoking"] == "Yes":
            risk.append("Smoking")
        if input_data["Pollution_Level"] == "High":
            risk.append("High Pollution")
        if input_data["Dust_Exposure"] == "High":
            risk.append("Dust Exposure")
        if input_data["Wheezing"] == "Yes":
            risk.append("Wheezing")
        if input_data["Breathlessness"] == "Yes":
            risk.append("Breathlessness")
        if input_data["Family_History"] == "Yes":
            risk.append("Family History")
        return risk

    def get_xai(model):
        imp = model.feature_importances_
        df = pd.DataFrame({"Feature": X.columns, "Importance": imp})
        df["Percentage"] = (df["Importance"] / df["Importance"].sum()) * 100
        return df.sort_values(by="Percentage", ascending=False).head(5)

    def suggest(result):
        if result["Disease"] == "Asthma":
            return ["Avoid dust", "Use inhaler"]
        elif result["Disease"] == "COPD":
            return ["Stop smoking"]
        elif result["Disease"] == "Bronchitis":
            return ["Drink fluids"]
        return ["Healthy lifestyle"]

    def predict_patient(input_data):
        risk = get_risk_factors(input_data)
        symptoms = [
            input_data["Cough"],
            input_data["Wheezing"],
            input_data["Breathlessness"],
            input_data["Chest_Tightness"],
            input_data["Fatigue"],
        ]
        no_symptoms = all(s == "No" for s in symptoms)
        low_risk = (
            input_data["Smoking"] == "No"
            and input_data["Pollution_Level"] == "Low"
            and input_data["Dust_Exposure"] == "Low"
            and input_data["Family_History"] == "No"
        )
        if no_symptoms and low_risk:
            return {"Asthma": "No", "Disease": "None", "Severity": "None", "Risk": risk}

        df = pd.DataFrame([input_data])
        for col in df.columns:
            if col in le_dict:
                df[col] = le_dict[col].transform(df[col].astype(str))
        df_scaled = scaler.transform(df)

        asthma = lr_asthma.predict(df_scaled)[0]
        severity = lr_severity.predict(df_scaled)[0]
        severity_label = le_dict["Severity"].inverse_transform([severity])[0]

        if asthma == 1:
            disease = "Asthma"
        else:
            d = lr_disease.predict(df_scaled)[0]
            disease = le_dict["Disease_Type"].inverse_transform([d])[0]

        return {
            "Asthma": "Yes" if asthma == 1 else "No",
            "Disease": disease,
            "Severity": severity_label,
            "Risk": risk,
        }

    # Interactive CLI prediction (optional)
    if input("\nRun interactive patient prediction? (y/n): ").strip().lower() == "y":
        user = {
            "Age": int(input("Age (Example: 25): ")),
            "Gender": input("Gender (Male / Female): "),
            "Smoking": input("Smoking (Yes / No): "),
            "Alcohol": input("Alcohol (Yes / No): "),
            "Family_History": input("Family History (Yes / No): "),
            "Allergy": input("Allergy (Yes / No): "),
            "Dust_Exposure": input("Dust Exposure (Low / Medium / High): "),
            "Pollution_Level": input("Pollution Level (Low / Medium / High): "),
            "Workplace_Exposure": input("Workplace Exposure (Yes / No): "),
            "Pet_Exposure": input("Pet Exposure (Yes / No): "),
            "Physical_Activity": input("Physical Activity (Low / Medium / High): "),
            "Diet_Quality": input("Diet Quality (Poor / Average / Good): "),
            "BMI": float(input("BMI (Example: 22.5): ")),
            "Sleep_Quality": input("Sleep Quality (Poor / Average / Good): "),
            "Cough": input("Cough (Yes / No): "),
            "Wheezing": input("Wheezing (Yes / No): "),
            "Breathlessness": input("Breathlessness (Yes / No): "),
            "Chest_Tightness": input("Chest Tightness (Yes / No): "),
            "Fatigue": input("Fatigue (Yes / No): "),
            "Cold_Frequency": input("Cold Frequency (Low / Medium / High): "),
        }
        result = predict_patient(user)
        print("\nResult:", result)
        print("Suggestions:", suggest(result))
        print("\nTop Factors:\n", get_xai(model_asthma))


if __name__ == "__main__":
    main()

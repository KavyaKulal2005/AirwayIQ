# AirwayIQ — Respiratory Risk & Severity Predictor

A minimal, self-contained frontend for predicting respiratory risk, disease type (Asthma, COPD, Bronchitis, Allergy), and severity across 20 clinical, environmental, and lifestyle features.

## Highlights
- **Interactive Assessment:** 20-feature patient form with quick-fill presets (*Healthy*, *Asthma Risk*, *COPD Risk*).
- **Model Evaluation:** Visual comparison of Random Forest, Logistic Regression (89.5% test accuracy), Decision Tree, Gradient Boosting (89.65% 5×10 CV accuracy), and MLP Classifier.
- **Explainable AI (XAI):** Top 10 feature importances highlighting key drivers (Pollution Level, Wheezing, Smoking, Breathlessness).

## How to Run Locally
1. Clone this repository and open the folder in **VS Code**.
2. Right-click `index.html` and choose **Open with Live Server** (or run `python -m http.server 5500` in the terminal and visit `http://localhost:5500`).

## Publication
This project is based on our published research paper:

> **Intelligent Pulmonary Risk Profiling:Machine Learning Framework for Obstructive Airway Disease Detection and Severity Stratification**  
> Kavya Kulal,Bhuvaneshwari Patil,Harshitha R,Keertana Sajjana,Praveen Kulkarni,P Naresh 
> 2026 5th International Conference on Innovative Mechanisms for Industry Applications (ICIMIA),2026
>[Read Paper on IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/11744994/)

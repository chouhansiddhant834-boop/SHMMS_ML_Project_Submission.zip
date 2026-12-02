# Smart Hospital and Medical Management System Using Machine Learning (SHMMS)

## What this project does
SHMMS is a machine learning-based hospital administration, patient flow, and resource planning application. It strictly focuses on non-diagnostic operational decision support:
- **Appointment No-Show Prediction:** Compares **Logistic Regression**, **Decision Tree**, **Random Forest**, and **Gradient Boosting** on de-identified outpatient scheduling records.
- **Bed Occupancy Forecasting:** Uses **Seasonal Holt-Winters Exponential Smoothing** ($s=7$) to project daily ward bed occupancy across 7-, 14-, and 30-day horizons with 95% confidence intervals and >85% surge alerts.
- **Admission Trend Analysis & Resource Planning:** Analyses elective vs. unscheduled admission trends and estimates required nursing shifts, bed turnover crews, and registration desks.
- **Interactive Dashboard & Audit Trail:** Provides a multi-tab Streamlit application (`app.py`) and executed Jupyter Notebook (`SHMMS_ML_Project.ipynb`) with human-oversight tracking and downloadable reports.

## Run locally
1. Install Python 3.10 or newer.
2. Open a terminal inside `Smart_Hospital_Management_ML_Project`.
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Train models and generate evaluation outputs:
   ```bash
   python train_model.py
   ```
5. Launch the Streamlit dashboard:
   ```bash
   streamlit run app.py
   ```
   *(On Windows, double-click `run.bat` to execute steps 4 and 5 automatically.)*

## Dataset & Privacy
- Uses de-identified administrative schemas modeled on the public **Medical Appointment No Shows** dataset and **MIMIC-IV** inpatient census aggregates.
- Optional custom de-identified scheduling CSVs can be placed at `data/appointments_admin.csv`.
- **Zero identifiable patient information (PII/PHI)** is stored or processed.

## Generated Outputs
- `models/noshow_classifier.joblib`: Best trained appointment no-show classifier (`Logistic Regression`)
- `models/all_classifiers.joblib`: All four trained classification pipelines
- `models/bed_forecaster.joblib`: Fitted Seasonal Holt-Winters bed occupancy forecaster
- `outputs/model_comparison.csv`: Holdout classification benchmark table
- `outputs/bed_occupancy_forecast.csv`: 14-day occupancy forecast with 95% confidence bounds
- `outputs/resource_plan.csv`: Daily nursing shift, turnover crew, and registration desk estimates
- `outputs/confusion_matrix_*.png` & `outputs/bed_occupancy_forecast.png`: Evaluation charts
- `outputs/run_summary.json`: Reproducible run metadata

## Governance & Operational Limitations
- **Not a medical device:** This system does not generate medical diagnoses, treatment plans, or emergency triage decisions.
- **Human oversight required:** All predictions are probabilistic administrative decision-support estimates that require review and approval by authorized hospital coordinators or bed managers.

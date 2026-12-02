# Quick Viva Preparation — Smart Hospital & Medical Management System (SHMMS)

1. **What is the primary objective of SHMMS?**
   - To improve hospital administrative efficiency, patient flow, and resource allocation by predicting appointment no-shows, forecasting bed occupancy, and estimating staffing requirements without performing clinical diagnosis.

2. **Why is patient privacy preserved in this system?**
   - All models operate exclusively on de-identified administrative attributes (booking lead time, SMS reminder status, department, aggregate ward census) using anonymized keys (`APT-XXXXXX`), containing zero PII or PHI.

3. **Which preprocessing steps are applied to the appointment dataset?**
   - Duplicate removal, missing-value imputation, timestamp decomposition (`lead_time_days`, `day_of_week`), domain feature engineering (`long_lead_unreminded`, `same_day_booking`, `repeat_noshow_risk`), stratified 75/25 train-test splitting, one-hot encoding, standard scaling, and training-set class balancing.

4. **Why do we handle class imbalance only on the training split?**
   - Resampling or balancing the test split would distort the true real-world no-show rate and leak information, producing overly optimistic evaluation metrics.

5. **Which classification models are implemented and compared?**
   - Logistic Regression, Decision Tree (CART), Random Forest, and Gradient Boosting.

6. **How are the no-show classifiers evaluated?**
   - Using Accuracy, Precision, Recall, F1-score, ROC-AUC, and Confusion Matrices on a stratified 25% holdout test set.

7. **How is hospital bed occupancy forecasted?**
   - Using Additive Seasonal Holt-Winters Exponential Smoothing with a 7-day seasonal period ($s=7$) to capture mid-week surgical/medical peaks and weekend occupancy dips, accompanied by 95% prediction intervals.

8. **What triggers a bed surge alert in the system?**
   - Any forecasted daily ward occupancy exceeding **85.0%** of licensed bed capacity (e.g., >298 of 350 beds), prompting early discharge coordination and turnover crew allocation.

9. **How does the system estimate staffing and resource needs?**
   - By mapping forecasted occupied beds to target nurse-to-patient ratios, expected discharges to 45-minute bed sanitization turnaround shifts, and no-show-adjusted outpatient arrivals to registration desk capacity.

10. **Why is authorized human oversight mandatory?**
    - Machine learning outputs are probabilistic administrative estimates and cannot account for sudden weather events, public health emergencies, or individual patient circumstances; hospital managers must review and approve scheduling or staffing changes.

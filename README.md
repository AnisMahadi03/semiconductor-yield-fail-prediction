# Semiconductor Yield & Fail Prediction (SECOM)

Personal learning project using the public UCI SECOM dataset: sensor
readings from a semiconductor manufacturing process with pass/fail labels.

## Goal
Explore which process sensors are associated with failing chips, and build
a model that flags chips likely to fail.

## Data
- 1,567 observations, 590 sensor features, 6.6% fail rate (104 fails)
- Source: UCI Machine Learning Repository (SECOM dataset)
- The dataset file is not included in this repository; download it from UCI

## Method
1. Dropped 28 sensors with more than 50% missing values
2. Filled remaining gaps with each sensor's median
3. Removed 116 constant sensors (446 sensors remained)
4. Split 75% train / 25% test, stratified to keep the fail ratio
5. Trained a Random Forest (200 trees, balanced class weights)
6. Evaluated with ROC-AUC, precision and recall (not accuracy alone)

## Results
- **Accuracy is misleading:** always predicting PASS gives 93.4%. At the
  default 0.5 threshold the model caught 0 of 26 test failures.
- **5-fold cross-validated ROC-AUC: 0.705** (modest, better than random)
- At a 0.08 threshold on the test set: caught 19 of 26 failures
  (recall 0.73) with 103 chips flagged (precision 0.18, about 3x the
  base fail rate)
- Sensors 103 and 59 ranked highest by both correlation and model
  importance

![Top sensors](top_sensors.png)

## Limitations
- The 0.08 threshold was chosen on the test set, so recall and precision
  are slightly optimistic
- Only 26 failures in the test set, so results vary between splits
- Medians were computed on the full data before splitting (minor leakage)
- Feature importance shows what the model used, not what caused failures;
  the sensors are leads for engineers to investigate
- Sensor names are anonymised in the dataset

## Tools
Python, pandas, NumPy, scikit-learn, matplotlib (Google Colab)

## Files
- `secom_fail_prediction.ipynb`: full analysis notebook
- `top_sensors.png`: top 10 sensors by model importance

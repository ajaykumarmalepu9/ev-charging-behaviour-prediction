# Electric Vehicle Charging Behaviour Prediction Using Machine Learning

## 1. Project Purpose

This project develops a machine-learning system that estimates the total
energy required for an electric-vehicle (EV) charging session. The
prediction is expressed in kilowatt-hours (kWh).

The project has two main parts:

1.  **Model development:** A Google colab loads and integrates four
    EV charging datasets, prepares the data, engineers features, trains
    and evaluates regression models, and saves the selected model and
    supporting outputs.
2.  **Interactive application:** A Streamlit web application loads the
    saved model and allows a user to enter charging-session information,
    obtain an estimated session-energy value, review prediction history
    during the current session, and download prediction results.

The selected model recorded in `model_metadata.json` is **CatBoost**.
The model uses historical user behaviour, vehicle characteristics,
charging-time information, and measurements from the first hourly
charging observation.

> **Important prediction-timing note:** This is not a plug-in-time-only
> prediction system. The first-hour energy and state-of-charge
> measurements must already be available before a prediction is made.

## 2. Repository Structure

Use the following folder structure when preparing the repository:

``` text
ev-charging-behaviour-prediction/
|
|-- README.md
|-- requirements.txt
|-- app.py
|-- .gitignore
|
|-- notebooks/
|   |-- Electric_Vehicle_Charging_Behaviour_Prediction_Using_Machine_Learning.ipynb
|
|-- ev_charging_artifacts/
|   |-- best_ev_charging_model.joblib
|   |-- model_metadata.json
|   |-- model_comparison.csv
|   |-- feature_importance.csv
|   |-- validation_results.csv
|   |-- cleaned_merged_ev_dataset.csv
|   |-- sample_input_for_streamlit.csv
|   |-- test_predictions.csv
|   |-- test_predictions_with_details.csv
|
|-- data/
|   |-- Dataset1_charging_reports.csv
|   |-- Dataset2_user_predictions.csv
|   |-- Dataset3_session_predictions.csv
|   |-- Dataset4_hourly_predictions.csv
|
```

The four original input CSV files are required to rerun the complete
notebook from the beginning. They were referenced in the notebook using
the filenames shown above. Place them in the `data/` folder and update
the four `DATA*_PATH` settings in the notebook to match the repository
location.

The Streamlit application expects its model and supporting files inside
`ev_charging_artifacts/`. Keep those filenames unchanged unless the
corresponding paths in `app.py` are also updated.

The original uploaded application file should be renamed to `app.py`.
The notebook should be placed in the `notebooks/` folder.

## 3. Software Requirements

The following software is required:

-   **Python:** Use a Python environment compatible with the installed
    versions of the machine-learning libraries. Python 3.10 or 3.11 is a
    suitable starting point; confirm compatibility with the environment
    used to create the saved model.
-   **pip:** Python package installer.
-   **Google Colab:** For running the
    model-development notebook.
-   **Streamlit:** For running the interactive prediction application.
-   **Git:** Recommended for repository version control.

The saved model uses a scikit-learn preprocessing pipeline. The
scikit-learn version used to load the saved model should match the
version used when it was saved. The model was reported as having been
saved with scikit-learn 1.6.1; use that version as the initial
compatibility setting unless the original training environment confirms
another version.

## 4. Dependencies

Create a `requirements.txt` file in the repository root. The following
is a starting dependency list for the notebook and Streamlit
application:

``` text
streamlit
numpy
pandas
plotly
joblib
scikit-learn==1.6.1
catboost
xgboost
lightgbm
matplotlib
seaborn

```

For a reproducible submission, record the exact package versions from
the environment in which the notebook and application have been
successfully tested. In particular, do not upgrade scikit-learn
independently of the saved `.joblib` model without testing model loading
and prediction.

## 5. Installation and Configuration

### 5.1 Obtain the repository

Clone the repository or download and extract the project folder.

``` bash
git clone <YOUR_REPOSITORY_URL>
cd ev-charging-behaviour-prediction
```

Replace `<YOUR_REPOSITORY_URL>` with the actual repository URL.

### 5.2 Create and activate a virtual environment

On Windows PowerShell:

``` powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

``` bash
python3 -m venv .venv
source .venv/bin/activate
```

### 5.3 Install dependencies

``` bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5.4 Check the project files

Before launching the application, confirm that the following files
exist:

-   `app.py`
-   `ev_charging_artifacts/best_ev_charging_model.joblib`
-   `ev_charging_artifacts/model_metadata.json`
-   `ev_charging_artifacts/model_comparison.csv`
-   `ev_charging_artifacts/feature_importance.csv`
-   `ev_charging_artifacts/validation_results.csv`
-   `ev_charging_artifacts/cleaned_merged_ev_dataset.csv`
-   `ev_charging_artifacts/sample_input_for_streamlit.csv`

The application can display some sections without optional CSV
artifacts, but the saved model and metadata are essential for making
predictions.

### 5.5 Input data configuration for notebook execution

To rerun the notebook, place the four original semicolon-separated CSV
files in `data/`:

-   `Dataset1_charging_reports.csv`
-   `Dataset2_user_predictions.csv`
-   `Dataset3_session_predictions.csv`
-   `Dataset4_hourly_predictions.csv`

Update the notebook paths so they point to the files in `data/`. The
notebook currently contains Google Colab-style `/content/` paths, so
these paths must be changed when running locally.

The notebook uses the four datasets to construct the cleaned merged
dataset and generate the model artifacts. The original input datasets
are not included in this repository structure by default; include them
only where their data-sharing terms permit.

## 6. Running the Application

From the repository root, activate the virtual environment and run:

``` bash
streamlit run app.py
```

Streamlit will display a local URL in the terminal, normally:

``` text
http://localhost:8501
```

Open that address in a web browser.

### Application pages

The application provides four navigation pages:

1.  **Overview** -- shows the selected model, available dataset
    statistics, model comparison metrics, and prediction workflow.
2.  **Predict Charging Energy** -- accepts charging-session inputs and
    displays the estimated total session energy in kWh.
3.  **Prediction History** -- displays predictions generated during the
    current Streamlit session and provides CSV export.
4.  **About the System** -- describes the project aim, data integration,
    algorithms, evaluation metrics, and deployment approach.

### Making a prediction

1.  Open **Predict Charging Energy**.
2.  Select a charging location and enter a user identifier.
3.  Enter the arrival hour and day of the week.
4.  Enter charging power, battery capacity, and previous-session energy
    information.
5.  Enter the first-hour energy charged and starting and ending
    state-of-charge values.
6.  Select **Predict Charging Energy**.
7.  Review the predicted session energy and the preliminary
    remaining-energy and charging-duration estimates.
8.  Use the download option to export the prediction as a CSV file.

The application checks that a user ID is provided, that ending state of
charge is not below starting state of charge, and that first-hour energy
does not exceed the entered battery capacity.

Use realistic values consistent with the training data. The application
may use the first row of `sample_input_for_streamlit.csv` to prepopulate
example values.

## 7. Running the Notebook and Reproducing the Model

Open the  Google Colab:

`notebooks/Electric_Vehicle_Charging_Behaviour_Prediction_Using_Machine_Learning.ipynb`

Ensure that the four original input CSV files are available and that the
dataset paths are correct. Install the notebook dependencies, then run
the notebook cells in order.

The notebook performs data loading, cleaning, integration, exploratory
analysis, feature engineering, chronological splitting, model
validation, model training, evaluation, feature-importance analysis, and
artifact export.

The three evaluated regression algorithms are:

-   XGBoost Regressor
-   LightGBM Regressor
-   CatBoost Regressor

The saved metadata identifies CatBoost as the selected model and records
the feature schema, split approach, selected validation parameters, and
evaluation metrics.

## 8. Testing the Work

No separate automated test suite or test-account system is included in
the uploaded project files. The following are manual checks that can be
performed before submission.

### 8.1 Application startup test

-   Confirm that the virtual environment is active.
-   Confirm that the required packages are installed.
-   Confirm that the model and metadata files are in
    `ev_charging_artifacts/`.
-   Run `streamlit run app.py`.
-   Confirm that the application opens without a model-loading or
    missing-file error.

### 8.2 Prediction test

-   Open the prediction page.
-   Use the sample values supplied by `sample_input_for_streamlit.csv`,
    where available.
-   Submit the form and confirm that a finite, non-negative energy
    estimate in kWh is displayed.
-   Confirm that the result can be downloaded as
    `ev_charging_prediction.csv`.

### 8.3 Input-validation test

Try the following invalid inputs and confirm that the application
displays an appropriate error:

-   Leave the User ID empty.
-   Enter an ending state-of-charge value lower than the starting value.
-   Enter first-hour energy greater than the battery capacity.

### 8.4 History and export test

-   Generate more than one prediction.
-   Open Prediction History and confirm that the generated predictions
    appear.
-   Download the history CSV.
-   Use Clear Prediction History and confirm that the displayed session
    history is cleared.

### 8.5 Model evaluation review

Review the saved `model_comparison.csv`, `validation_results.csv`,
`feature_importance.csv`, and test-prediction CSV files. Compare the
results with the values reported in the project report or notebook.

The recorded test metrics are:

  Model        MAE (kWh)   RMSE (kWh)        R²
  ---------- ----------- ------------ ---------
  XGBoost         0.3740       0.6801   0.99685
  LightGBM        0.3542       0.6768   0.99688
  CatBoost        0.2480       0.5050   0.99826

These are the metrics recorded in the supplied model metadata. They
should be reproduced by rerunning the notebook in the same data and
software environment; results may differ if the input data, package
versions, or processing steps change.

## 9. Sample Inputs and Test Accounts

A sample model input is provided in:

`ev_charging_artifacts/sample_input_for_streamlit.csv`

This file contains an example feature row for the prediction interface.
It is not a user account.

The application does not implement login, registration, authentication,
or a test-account mechanism. A user ID is entered as a model input and
should follow the identifier format used in the training dataset where
possible.

## 10. Known Limitations

-   **Prediction timing:** The model uses first-hour charging energy and
    state-of-charge features. A prediction should only be made after the
    required first-hour observations are available.
-   **No live charger integration:** The application does not connect to
    a physical EV charger or retrieve live vehicle telemetry.
-   **No live electricity tariffs or grid data:** Smart-charging
    recommendations are preliminary rule-based calculations. The
    application does not identify the cheapest tariff or optimise
    against live grid demand.
-   **Approximate charging duration:** Remaining charging time is
    estimated by dividing predicted remaining energy by the entered
    charging power. Actual charging power may vary, and charging losses
    can increase the required time.
-   **Session-only history:** Prediction history is stored in Streamlit
    session state. It is not a permanent database and may be lost when
    the session resets.
-   **Model compatibility:** Loading a Joblib model can depend on
    compatible Python and library versions. Use the tested training
    environment, particularly for scikit-learn.
-   **Data representativeness:** Prediction quality depends on the
    quality and representativeness of the training data and on inputs
    being consistent with the model's training features.
-   **No authentication:** The application does not currently provide
    user accounts or access control.
-   **Evaluation verification:** The high reported R² score should be
    interpreted alongside checks for data leakage, chronological feature
    construction, and whether every predictor was available at the
    stated prediction time.
-   **No automated test suite:** The supplied project includes
    prediction and evaluation outputs, but no separate automated
    unit-test suite was identified.

The system is a research prototype and its predictions should be treated
as estimates, not guaranteed charging requirements.

## 11. Third-Party Resources and Licensing

The project uses third-party Python libraries, including Streamlit,
NumPy, pandas, Plotly, Joblib, scikit-learn, CatBoost, XGBoost,
LightGBM, Matplotlib, and Seaborn. Each library is distributed under its
own licence. Consult the relevant project documentation and licence
files before redistribution.

The four source EV charging datasets are external data resources. Their
original source, licence, attribution requirements, and redistribution
permissions must be documented by the repository owner. Do not assume
that the datasets can be redistributed merely because they were used for
analysis.

The uploaded project files do not establish the source-dataset licence
or the licence of the trained model. Add the relevant dataset citations,
licence notices, and attribution details here once verified. If
redistribution is not permitted, provide instructions for obtaining the
data rather than committing the original datasets.

Do not commit private, restricted, or personally identifiable data to a
public repository. Check the dataset and output files before publishing
them.

## 12. Suggested `.gitignore`

A basic `.gitignore` file can help prevent unnecessary environment and
temporary files from being committed:

``` gitignore
.venv/
__pycache__/
*.py[cod]
.ipynb_checkpoints/
.DS_Store
.env
```

If the datasets or trained model are restricted or too large for the
repository, exclude them from Git and document how authorised users can
obtain them.

## 13. Project Outputs

The main outputs generated by the notebook are:

-   `best_ev_charging_model.joblib` -- saved best-performing regression
    pipeline.
-   `model_metadata.json` -- model name, target, feature definitions,
    split information, and metrics.
-   `model_comparison.csv` -- test-set comparison of the three
    regression models.
-   `feature_importance.csv` -- permutation feature-importance results.
-   `validation_results.csv` -- CatBoost validation results.
-   `cleaned_merged_ev_dataset.csv` -- processed merged dataset.
-   `sample_input_for_streamlit.csv` -- example prediction input.
-   `test_predictions.csv` -- actual and predicted test-set values.
-   `test_predictions_with_details.csv` -- test predictions with session
    details.

## 14. Support and Reproducibility

For reproducible results, retain the same source datasets, feature
definitions, chronological split, random seed, and compatible package
versions. Keep the model metadata and model artifact together. If the
model is retrained, replace the corresponding artifacts as a consistent
set and rerun the application tests.

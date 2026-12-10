import json
import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


# PAGE CONFIGURATION

st.set_page_config(
    page_title="EV Charging Behaviour Prediction",
    layout="wide",
    initial_sidebar_state="expanded"
)

ARTIFACT_DIR = "ev_charging_artifacts"

MODEL_PATH = os.path.join(
    ARTIFACT_DIR,
    "best_ev_charging_model.joblib"
)

METADATA_PATH = os.path.join(
    ARTIFACT_DIR,
    "model_metadata.json"
)

COMPARISON_PATH = os.path.join(
    ARTIFACT_DIR,
    "model_comparison.csv"
)

IMPORTANCE_PATH = os.path.join(
    ARTIFACT_DIR,
    "feature_importance.csv"
)

VALIDATION_PATH = os.path.join(
    ARTIFACT_DIR,
    "validation_results.csv"
)

DATASET_PATH = os.path.join(
    ARTIFACT_DIR,
    "cleaned_merged_ev_dataset.csv"
)

SAMPLE_INPUT_PATH = os.path.join(
    ARTIFACT_DIR,
    "sample_input_for_streamlit.csv"
)


# CUSTOM CSS

st.markdown(
    """
    <style>
    .main {
        background-color: #f7f9fc;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .main-title {
        font-size: 2.2rem;
        font-weight: 750;
        color: #12304a;
        margin-top: 0;
        margin-bottom: 0.5rem;
        line-height: 1.3;
        padding-top: 0.2rem;
    }

    .sub-title {
        color: #607387;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }

    div[data-testid="stMetric"] {
        background-color: white;
        border: 1px solid #e5eaf0;
        padding: 16px;
        border-radius: 12px;
    }

    div[data-testid="stSidebar"] {
        background-color: #edf3f8;
    }

    .section-heading {
        color: #12304a;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# LOAD ARTIFACTS

@st.cache_resource
def load_model(model_path, metadata_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    if not os.path.exists(metadata_path):
        raise FileNotFoundError(
            f"Metadata file not found: {metadata_path}"
        )

    model = joblib.load(model_path)

    with open(metadata_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    return model, metadata


@st.cache_data
def load_csv(path):
    if not os.path.exists(path):
        return None

    return pd.read_csv(path)


try:
    model, metadata = load_model(
        MODEL_PATH,
        METADATA_PATH
    )

except Exception as error:
    st.error(
        "The model could not be loaded. Check your project "
        "folder and artifact filenames."
    )
    st.code(str(error))
    st.stop()


# Retrieving model configuration from saved metadata
FEATURE_COLUMNS = metadata.get("feature_columns", [])
CATEGORICAL_FEATURES = metadata.get(
    "categorical_features", []
)
NUMERIC_FEATURES = metadata.get(
    "numeric_features", []
)

TARGET_COLUMN = metadata.get(
    "target_column",
    "energy_session"
)

BEST_MODEL_NAME = metadata.get(
    "best_model_name",
    "Saved regression model"
)

if not FEATURE_COLUMNS:
    st.error(
        "No feature columns were found in model_metadata.json."
    )
    st.stop()


comparison_df = load_csv(COMPARISON_PATH)
importance_df = load_csv(IMPORTANCE_PATH)
validation_df = load_csv(VALIDATION_PATH)
dataset_df = load_csv(DATASET_PATH)
sample_df = load_csv(SAMPLE_INPUT_PATH)


# VALIDATING SAVED MODEL INPUTS

EXPECTED_FEATURES = [
    "location",
    "user_id",
    "arrival_hour",
    "day_of_week",
    "is_weekend",
    "user_previous_energy",
    "user_rolling_mean_5",
    "charging_power",
    "battery_capacity",
    "first_hour_energy_charged",
    "first_hour_soc_from",
    "first_hour_soc_to"
]

if FEATURE_COLUMNS != EXPECTED_FEATURES:
    st.error(
        "The feature schema in model_metadata.json differs "
        "from the schema supported by this app. Update the "
        "input form to match the saved model."
    )
    st.write("Expected:", EXPECTED_FEATURES)
    st.write("Found:", FEATURE_COLUMNS)
    st.stop()


# SESSION STATE

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []


# SIDEBAR NAVIGATION

st.sidebar.title("EV Charging Analytics")
st.sidebar.caption("Machine Learning Prediction System")

page = st.sidebar.radio(
    "Navigate",
    [
        "Overview",
        "Predict Charging Energy",
        "Prediction History",
        "About the System"
    ]
)

st.sidebar.divider()

st.sidebar.write("**Selected model**")
st.sidebar.info(BEST_MODEL_NAME)

st.sidebar.caption(
    "Prediction target: charging-session energy (kWh)"
)


# HELPER FUNCTIONS

def get_metric_value(frame, metric, model_name):
    if frame is None or frame.empty:
        return None

    if metric not in frame.columns:
        return None

    if model_name not in frame.index:
        return None

    value = pd.to_numeric(
        pd.Series([frame.loc[model_name, metric]]),
        errors="coerce"
    ).iloc[0]

    return None if pd.isna(value) else float(value)


def format_metric(value, suffix=""):
    if value is None:
        return "N/A"

    return f"{value:,.4f}{suffix}"


def prepare_input(data):
    input_df = pd.DataFrame(
        [data],
        columns=FEATURE_COLUMNS
    )

    for column in CATEGORICAL_FEATURES:
        input_df[column] = (
            input_df[column]
            .fillna("Unknown")
            .astype(str)
        )

    for column in NUMERIC_FEATURES:
        input_df[column] = pd.to_numeric(
            input_df[column],
            errors="coerce"
        )

    if input_df.isna().any().any():
        raise ValueError(
            "Some model inputs are missing or invalid."
        )

    return input_df


def predict_energy(data):
    input_df = prepare_input(data)

    prediction = float(model.predict(input_df)[0])

    if not np.isfinite(prediction):
        raise ValueError(
            "The model returned a non-finite prediction."
        )

    return max(0.0, prediction), input_df


def show_missing_artifact_message(filename):
    st.info(
        f"`{filename}` is not available. "
        "Add the file to the artifact folder to display this section."
    )


# OVERVIEW DASHBOARD

if page == "Overview":

    st.markdown(
        """
        <div class="main-title">
            EV Charging Behaviour Prediction
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-title">'
        'Machine learning-based estimation of EV charging '
        'session energy using historical behaviour, vehicle '
        'characteristics and first-hour charging observations.'
        '</div>',
        unsafe_allow_html=True
    )

    mae = get_metric_value(
        comparison_df, "MAE", BEST_MODEL_NAME
    )

    rmse = get_metric_value(
        comparison_df, "RMSE", BEST_MODEL_NAME
    )

    r2 = get_metric_value(
        comparison_df, "R2", BEST_MODEL_NAME
    )

    if dataset_df is not None and not dataset_df.empty:
        total_sessions = len(dataset_df)

        unique_users = (
            dataset_df["user_id"].nunique()
            if "user_id" in dataset_df.columns
            else None
        )

        unique_locations = (
            dataset_df["location"].nunique()
            if "location" in dataset_df.columns
            else None
        )

    else:
        total_sessions = None
        unique_users = None
        unique_locations = None

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Best Model",
        BEST_MODEL_NAME
    )

    st.divider()

    st.subheader("Project Overview")

    left, right = st.columns([1.2, 1])

    with left:
        st.markdown(
            """
            This application estimates the energy required for
            an EV charging session using a trained regression
            model.

            **Model inputs include:**
            - Charging location and user identifier
            - Plug-in hour, weekday and weekend status
            - Previous and recent charging energy
            - Vehicle battery capacity and charging power
            - Energy and state-of-charge readings from the
              first hourly charging observation

            **Machine learning algorithms evaluated:**
            - XGBoost
            - LightGBM
            - CatBoost
            """
        )

    with right:
        st.markdown("#### Dataset summary")

        if total_sessions is not None:
            st.metric(
                "Cleaned sessions",
                f"{total_sessions:,}"
            )

        if unique_users is not None:
            st.metric(
                "Unique users",
                f"{unique_users:,}"
            )

        if unique_locations is not None:
            st.metric(
                "Locations",
                f"{unique_locations:,}"
            )

        if total_sessions is None:
            st.warning(
                "The cleaned merged dataset was not found. "
                "Dataset statistics cannot be displayed."
            )

    st.divider()

    st.subheader("Model Performance Comparison")

    if (
        comparison_df is not None
        and not comparison_df.empty
    ):
        display_df = comparison_df.copy()
        display_df.index.name = "Model"
        display_df = display_df.reset_index()

        st.dataframe(
            display_df.round(4),
            use_container_width=True,
            hide_index=True
        )

        metric_columns = [
            col for col in ["MAE", "RMSE", "R2"]
            if col in comparison_df.columns
        ]

        if metric_columns:
            plot_df = (
                comparison_df[metric_columns]
                .reset_index()
                .rename(columns={"index": "Model"})
                .melt(
                    id_vars="Model",
                    var_name="Metric",
                    value_name="Value"
                )
            )

            fig = px.bar(
                plot_df,
                x="Model",
                y="Value",
                color="Metric",
                barmode="group",
                title="Test-set Model Comparison",
                text_auto=".3f"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.caption(
            "Metrics are loaded from the saved model comparison "
            "CSV. MAE and RMSE are measured in kWh. R² is "
            "dimensionless."
        )

    else:
        show_missing_artifact_message(
            "model_comparison.csv"
        )

    st.divider()

    st.subheader("Prediction Workflow")

    st.markdown(
        """
        **1. Input data** → **2. Validate model features** →
        **3. Apply saved preprocessing** → **4. Generate prediction** →
        **5. Display estimated energy** → **6. Download results**
        """
    )

    st.warning(
        "Prediction timing: this model includes first-hour "
        "charging features. Use it only after those observations "
        "are genuinely available. It is not a plug-in-time-only "
        "prediction model."
    )


# PREDICT CHARGING ENERGY

elif page == "Predict Charging Energy":

    st.title("Predict EV Charging Energy")

    st.write(
        "Enter the charging-session details below. "
        "The model estimates total session energy in kWh."
    )

    st.info(
        "This model uses first-hour charging measurements. "
        "Enter these values only after the first hourly "
        "observation is available."
    )

    sample = {}

    if sample_df is not None and not sample_df.empty:
        sample = sample_df.iloc[0].to_dict()

    def sample_number(column, fallback):
        value = sample.get(column, fallback)

        try:
            value = float(value)
            if np.isfinite(value):
                return value
        except (TypeError, ValueError):
            pass

        return fallback

    sample_location = str(
        sample.get("location", "Location_1")
    )

    sample_user = str(
        sample.get("user_id", "User_001")
    )

    if (
        dataset_df is not None
        and "location" in dataset_df.columns
    ):
        locations = sorted(
            dataset_df["location"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )
    else:
        locations = [sample_location]

    if not locations:
        locations = ["Location_1"]

    if sample_location not in locations:
        locations.insert(0, sample_location)

    with st.form("prediction_form"):

        st.subheader("Charging Session Details")

        col1, col2 = st.columns(2)

        with col1:
            location = st.selectbox(
                "Charging location",
                options=locations,
                index=locations.index(sample_location)
                if sample_location in locations else 0
            )

            user_id = st.text_input(
                "User ID",
                value=sample_user,
                help=(
                    "Use an identifier consistent with the "
                    "training dataset where possible."
                )
            )

            arrival_hour = st.slider(
                "Plug-in hour",
                min_value=0,
                max_value=23,
                value=int(
                    np.clip(
                        sample_number("arrival_hour", 18),
                        0, 23
                    )
                )
            )

            day_of_week = st.selectbox(
                "Day of week",
                options=list(range(7)),
                format_func=lambda x: [
                    "Monday", "Tuesday", "Wednesday",
                    "Thursday", "Friday", "Saturday", "Sunday"
                ][x],
                index=int(
                    np.clip(
                        sample_number("day_of_week", 2),
                        0, 6
                    )
                )
            )

            is_weekend = int(day_of_week >= 5)

        with col2:
            charging_power = st.number_input(
                "Charging power (kW)",
                min_value=0.1,
                max_value=500.0,
                value=max(
                    0.1,
                    sample_number("charging_power", 11.0)
                ),
                step=0.5
            )

            battery_capacity = st.number_input(
                "Battery capacity (kWh)",
                min_value=1.0,
                max_value=500.0,
                value=max(
                    1.0,
                    sample_number("battery_capacity", 60.0)
                ),
                step=1.0
            )

            user_previous_energy = st.number_input(
                "Previous session energy (kWh)",
                min_value=0.0,
                max_value=200.0,
                value=max(
                    0.0,
                    sample_number("user_previous_energy", 15.0)
                ),
                step=0.5
            )

            user_rolling_mean_5 = st.number_input(
                "Mean energy of previous sessions (kWh)",
                min_value=0.0,
                max_value=200.0,
                value=max(
                    0.0,
                    sample_number("user_rolling_mean_5", 18.0)
                ),
                step=0.5,
                help=(
                    "Use the mean of up to five previous "
                    "sessions, excluding the current session."
                )
            )

        st.divider()

        st.subheader("First-Hour Charging Measurements")

        c1, c2, c3 = st.columns(3)

        with c1:
            first_hour_energy_charged = st.number_input(
                "Energy charged (kWh)",
                min_value=0.0,
                max_value=200.0,
                value=max(
                    0.0,
                    sample_number(
                        "first_hour_energy_charged", 3.0
                    )
                ),
                step=0.1
            )

        with c2:
            first_hour_soc_from = st.number_input(
                "Starting state of charge (%)",
                min_value=0.0,
                max_value=100.0,
                value=float(
                    np.clip(
                        sample_number(
                            "first_hour_soc_from", 30.0
                        ),
                        0.0, 100.0
                    )
                ),
                step=1.0
            )

        with c3:
            first_hour_soc_to = st.number_input(
                "Ending state of charge (%)",
                min_value=0.0,
                max_value=100.0,
                value=float(
                    np.clip(
                        sample_number(
                            "first_hour_soc_to", 35.0
                        ),
                        0.0, 100.0
                    )
                ),
                step=1.0
            )

        submitted = st.form_submit_button(
            "Predict Charging Energy",
            type="primary",
            use_container_width=True
        )

    if submitted:

        if not user_id.strip():
            st.error("Please enter a valid User ID.")

        elif first_hour_soc_to < first_hour_soc_from:
            st.error(
                "Ending state of charge is lower than starting "
                "state of charge. Check the readings before "
                "continuing."
            )

        elif first_hour_energy_charged > battery_capacity:
            st.error(
                "The first-hour energy input exceeds the "
                "entered battery capacity. Please verify "
                "the input values."
            )

        else:
            input_data = {
                "location": str(location),
                "user_id": str(user_id.strip()),
                "arrival_hour": int(arrival_hour),
                "day_of_week": int(day_of_week),
                "is_weekend": int(is_weekend),
                "user_previous_energy": float(
                    user_previous_energy
                ),
                "user_rolling_mean_5": float(
                    user_rolling_mean_5
                ),
                "charging_power": float(charging_power),
                "battery_capacity": float(battery_capacity),
                "first_hour_energy_charged": float(
                    first_hour_energy_charged
                ),
                "first_hour_soc_from": float(
                    first_hour_soc_from
                ),
                "first_hour_soc_to": float(
                    first_hour_soc_to
                )
            }

            try:
                predicted_energy, prepared_input = predict_energy(
                    input_data
                )

                st.session_state.current_prediction = {
                    **input_data,
                    "predicted_energy_kwh": predicted_energy,
                    "prediction_timestamp": datetime.now().isoformat(
                        timespec="seconds"
                    ),
                    "model_name": BEST_MODEL_NAME
                }

                st.session_state.prediction_history.append(
                    st.session_state.current_prediction.copy()
                )

                st.success("Prediction completed successfully.")

                st.subheader("Prediction Result")

                p1, p2, p3 = st.columns(3)

                p1.metric(
                    "Predicted Session Energy",
                    f"{predicted_energy:.2f} kWh"
                )

                p2.metric(
                    "Battery Capacity",
                    f"{battery_capacity:.1f} kWh"
                )

                p3.metric(
                    "First-Hour Energy",
                    f"{first_hour_energy_charged:.2f} kWh"
                )

                st.caption(
                    f"Prediction generated by {BEST_MODEL_NAME}. "
                    "This is a model estimate, not a guaranteed "
                    "charging requirement."
                )

                result_df = pd.DataFrame([
                    {
                        **input_data,
                        "predicted_energy_kwh": predicted_energy,
                        "model_name": BEST_MODEL_NAME
                    }
                ])

                st.download_button(
                    "Download Prediction (CSV)",
                    data=result_df.to_csv(index=False).encode("utf-8"),
                    file_name="ev_charging_prediction.csv",
                    mime="text/csv",
                    use_container_width=True
                )

                # ── SMART-CHARGING RECOMMENDATIONS ──────────────────

                st.divider()
                st.subheader("Smart-Charging Recommendations")

                # Estimate energy remaining after the first hour
                remaining_energy = max(
                    0.0,
                    predicted_energy - first_hour_energy_charged
                )

                # Approximate remaining duration assuming constant power
                if charging_power > 0:
                    remaining_duration = (
                        remaining_energy / charging_power
                    )
                else:
                    remaining_duration = 0.0

                # Display recommendation metrics
                r1, r2 = st.columns(2)

                r1.metric(
                    "Estimated Remaining Energy",
                    f"{remaining_energy:.2f} kWh"
                )

                r2.metric(
                    "Estimated Additional Charging Time",
                    f"{remaining_duration:.2f} hours"
                )

                if remaining_energy <= 0:
                    st.success(
                        "The predicted total session energy does not "
                        "exceed the energy already charged. No additional "
                        "charging is estimated from these inputs. "
                        "Review the readings if this result is unexpected."
                    )
                else:
                    st.markdown(
                        f"""
                        **Recommended charging approach**

                        - **Energy requirement:** approximately
                          {remaining_energy:.2f} kWh remains based on
                          the model prediction.
                        - **Estimated duration:** allow approximately
                          {remaining_duration:.2f} additional hours
                          at {charging_power:.2f} kW.
                        - **Scheduling:** if your electricity tariff
                          offers off-peak rates, consider scheduling
                          the remaining charging during that period,
                          provided the vehicle is available and the
                          required energy is delivered before departure.
                        - **Charging efficiency:** actual duration may
                          be longer because charging power can vary
                          and charging losses may occur.
                        """
                    )

                st.info(
                    "These are preliminary, rule-based recommendations. "
                    "The application does not currently access live "
                    "electricity tariffs, grid demand, departure times "
                    "or charger-control systems. It therefore cannot "
                    "confirm the cheapest or grid-optimal schedule."
                )

                # ── END SMART-CHARGING RECOMMENDATIONS ──────────────

                with st.expander("View model input features"):
                    st.dataframe(
                        prepared_input,
                        use_container_width=True
                    )

            except Exception as error:
                st.error(
                    "Prediction failed. Check the model artifacts "
                    "and input values."
                )
                st.code(str(error))

# PREDICTION HISTORY

elif page == "Prediction History":

    st.title("Prediction History")

    st.write(
        "Review predictions generated during the current "
        "Streamlit session."
    )

    history = st.session_state.prediction_history

    if not history:
        st.info(
            "No predictions have been generated in this "
            "session. Open Predict Charging Energy to begin."
        )

    else:
        history_df = pd.DataFrame(history)

        c1, c2 = st.columns(2)

        c1.metric(
            "Predictions Generated",
            len(history_df)
        )

        c2.metric(
            "Mean Predicted Energy",
            f"{history_df['predicted_energy_kwh'].mean():.2f} kWh"
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        fig = px.bar(
            history_df.reset_index(),
            x="index",
            y="predicted_energy_kwh",
            hover_data=["user_id", "location"],
            title="Predicted Energy by Session"
        )

        fig.update_xaxes(title="Prediction number")
        fig.update_yaxes(title="Predicted energy (kWh)")

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.download_button(
            "Download Prediction History",
            data=history_df.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="ev_prediction_history.csv",
            mime="text/csv",
            use_container_width=True
        )

        if st.button("Clear Prediction History"):
            st.session_state.prediction_history = []
            st.rerun()

        st.caption(
            "History is stored in Streamlit session state. "
            "It is not a permanent database and may disappear "
            "when the session resets."
        )


# ABOUT THE SYSTEM

elif page == "About the System":

    st.title("About the EV Charging Prediction System")

    st.markdown(
        """
        ### Project aim

        To develop a machine learning application that estimates
        EV charging-session energy from charging behaviour,
        user-related history, vehicle characteristics and
        first-hour charging measurements.

        ### Dataset integration

        The research pipeline integrates four sources:

        1. Charging reports: charging sessions, users, timestamps
           and session energy.
        2. User and vehicle information: charging power and
           battery capacity.
        3. Session characteristics: charging duration and
           state-of-charge-related measurements, used in
           exploratory analysis in the current model pipeline.
        4. Hourly charging information: energy and state-of-charge
           measurements used to construct first-hour predictors.

        ### Models

        - XGBoost Regressor
        - LightGBM Regressor
        - CatBoost Regressor

        ### Evaluation metrics

        - **MAE:** average absolute prediction error, measured
          in kWh.
        - **RMSE:** square-root mean squared error, measured
          in kWh, which penalises larger errors more strongly.
        - **R²:** the proportion of target variance explained
          relative to a mean-prediction baseline.

        ### Deployment

        The application loads the saved preprocessing and
        regression pipeline using Joblib. The model is not
        retrained when a user makes a prediction.
        """
    )

    st.divider()

    st.warning(
        "Model reliability depends on valid prediction timing, "
        "representative inputs and leakage-free evaluation. "
        "The first-hour predictors must not contain information "
        "that was unavailable when the prediction would be made."
    )


# FOOTER

st.divider()

st.caption(
    "Electric Vehicle Charging Behaviour Prediction | "
    "Machine Learning Research Prototype"
)
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)

# =========================================================
# Page configuration
# =========================================================

st.set_page_config(
    page_title="MEAI 504 | Cooling Load Prediction",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# Custom styling
# =========================================================

st.markdown(
    """
    <style>
    .main {
        background-color: #f7f9fc;
    }

    [data-testid="stSidebar"] {
        background-color: #102a43;
    }

    [data-testid="stSidebar"] * {
        color: white;
    }

    .hero {
        background: linear-gradient(135deg, #102a43, #1f6f8b);
        padding: 2rem;
        border-radius: 18px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 20px rgba(16, 42, 67, 0.18);
    }

    .hero h1 {
        margin-bottom: 0.4rem;
        font-size: 2.25rem;
    }

    .hero p {
        font-size: 1.05rem;
        margin-bottom: 0;
        opacity: 0.92;
    }

    .metric-card {
        background-color: white;
        border-radius: 14px;
        padding: 1rem;
        border-left: 5px solid #1f6f8b;
        box-shadow: 0 3px 12px rgba(0,0,0,0.07);
        min-height: 105px;
    }

    .metric-title {
        color: #627d98;
        font-size: 0.85rem;
        font-weight: 600;
    }

    .metric-value {
        color: #102a43;
        font-size: 1.65rem;
        font-weight: 700;
        margin-top: 0.35rem;
    }

    .section-box {
        background-color: white;
        padding: 1.25rem;
        border-radius: 14px;
        margin: 0.8rem 0;
        box-shadow: 0 3px 12px rgba(0,0,0,0.05);
    }

    .recommendation {
        background-color: #e6fffa;
        border-left: 5px solid #159570;
        padding: 1rem;
        border-radius: 10px;
        color: #174a46;
    }

    .warning-box {
        background-color: #fff8e1;
        border-left: 5px solid #f0ad4e;
        padding: 1rem;
        border-radius: 10px;
        color: #6b4f00;
    }

    .small-note {
        color: #627d98;
        font-size: 0.88rem;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# =========================================================
# Constants
# =========================================================

DATA_FILE = "MEAI504_Project_Dataset.xlsx"

FEATURE_COLUMNS = [
    "Relative_Compactness",
    "Surface_Area",
    "Wall_Area",
    "Roof_Area",
    "Overall_Height",
    "Orientation",
    "Glazing_Area",
    "Glazing_Area_Distribution"
]

TARGET_COLUMN = "Cooling_Load"

# =========================================================
# Utility functions
# =========================================================

def card(title, value):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">{title}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def calculate_metrics(actual, predicted):
    absolute_errors = np.abs(actual - predicted)

    return {
        "R²": r2_score(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "MAE": mean_absolute_error(actual, predicted),
        "MARE (%)": np.mean(
            absolute_errors / np.abs(actual)
        ) * 100
    }


@st.cache_data
def load_data():
    file_path = Path(DATA_FILE)

    if not file_path.exists():
        raise FileNotFoundError(
            f"The file '{DATA_FILE}' was not found in the repository."
        )

    workbook = pd.read_excel(file_path)

    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]

    missing_columns = [
        column
        for column in required_columns
        if column not in workbook.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing_columns)
        )

    clean_data = workbook[required_columns].dropna().copy()

    return clean_data


def build_models(data):
    X = data[FEATURE_COLUMNS].astype(float).to_numpy()
    y = data[TARGET_COLUMN].astype(float).to_numpy()

    # Population standardization
    means = X.mean(axis=0)
    standard_deviations = X.std(axis=0, ddof=0)

    if np.any(standard_deviations == 0):
        raise ValueError(
            "At least one feature has zero standard deviation."
        )

    X_scaled = (X - means) / standard_deviations

    # Full model
    A_full = np.column_stack([
        np.ones(len(X_scaled)),
        X_scaled
    ])

    theta_full = np.linalg.pinv(A_full) @ y
    predictions_full = A_full @ theta_full

    # SVD
    U, singular_values, Vt = np.linalg.svd(
        X_scaled,
        full_matrices=False
    )

    squared_singular_values = singular_values ** 2

    cumulative_energy = (
        np.cumsum(squared_singular_values)
        / np.sum(squared_singular_values)
        * 100
    )

    selected_k = int(
        np.argmax(cumulative_energy >= 90) + 1
    )

    V_k = Vt[:selected_k, :].T
    reduced_matrix = X_scaled @ V_k

    # Reduced model
    A_reduced = np.column_stack([
        np.ones(len(reduced_matrix)),
        reduced_matrix
    ])

    theta_reduced = np.linalg.pinv(A_reduced) @ y
    predictions_reduced = A_reduced @ theta_reduced

    return {
        "X": X,
        "y": y,
        "means": means,
        "standard_deviations": standard_deviations,
        "X_scaled": X_scaled,
        "theta_full": theta_full,
        "predictions_full": predictions_full,
        "singular_values": singular_values,
        "cumulative_energy": cumulative_energy,
        "selected_k": selected_k,
        "V_k": V_k,
        "reduced_matrix": reduced_matrix,
        "theta_reduced": theta_reduced,
        "predictions_reduced": predictions_reduced,
        "rank": np.linalg.matrix_rank(X_scaled)
    }


# =========================================================
# Load data and calculate models
# =========================================================

try:
    data = load_data()
    results = build_models(data)

except Exception as error:
    st.error("The application could not load the project dataset.")
    st.code(str(error))
    st.info(
        "Make sure that MEAI504_Project_Dataset.xlsx is in the "
        "same GitHub folder as app.py."
    )
    st.stop()

# Unpack results
y = results["y"]
means = results["means"]
standard_deviations = results["standard_deviations"]
X_scaled = results["X_scaled"]
theta_full = results["theta_full"]
predictions_full = results["predictions_full"]
singular_values = results["singular_values"]
cumulative_energy = results["cumulative_energy"]
selected_k = results["selected_k"]
V_k = results["V_k"]
reduced_matrix = results["reduced_matrix"]
theta_reduced = results["theta_reduced"]
predictions_reduced = results["predictions_reduced"]
matrix_rank = results["rank"]

metrics_full = calculate_metrics(y, predictions_full)
metrics_reduced = calculate_metrics(y, predictions_reduced)

# First building
first_features = data[FEATURE_COLUMNS].iloc[0].to_numpy(dtype=float)
first_actual = float(y[0])

first_standardized = (
    first_features - means
) / standard_deviations

first_full_row = np.insert(first_standardized, 0, 1.0)
first_full_prediction = float(first_full_row @ theta_full)

first_components = first_standardized @ V_k
first_reduced_row = np.insert(first_components, 0, 1.0)
first_reduced_prediction = float(first_reduced_row @ theta_reduced)

first_full_error = abs(first_actual - first_full_prediction)
first_reduced_error = abs(first_actual - first_reduced_prediction)

# =========================================================
# Sidebar
# =========================================================

with st.sidebar:
    st.markdown("## 🏢 MEAI 504")
    st.markdown("### Project Navigation")

    st.markdown("---")

    st.markdown("### Dataset status")
    st.success("Dataset loaded automatically")

    st.write(f"Observations: **{len(data)}**")
    st.write(f"Input features: **{len(FEATURE_COLUMNS)}**")
    st.write(f"Matrix rank: **{matrix_rank}**")
    st.write(f"Selected components: **{selected_k}**")
    st.write(
        f"Retained energy: "
        f"**{cumulative_energy[selected_k - 1]:.4f}%**"
    )

    st.markdown("---")

    st.caption(
        "The application uses in-sample model evaluation. "
        "An independent test set would be needed to assess generalization."
    )

# =========================================================
# Hero section
# =========================================================

st.markdown(
    """
    <div class="hero">
        <h1>🏢 Building Cooling Load Prediction</h1>
        <p>
        Mathematical AI workflow using standardized regression,
        Singular Value Decomposition, and dimensionality reduction.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

# Main dashboard cards
dashboard_col1, dashboard_col2, dashboard_col3, dashboard_col4 = st.columns(4)

with dashboard_col1:
    card("Observations", f"{len(data)}")

with dashboard_col2:
    card("Input features", f"{len(FEATURE_COLUMNS)}")

with dashboard_col3:
    card("Selected SVD components", f"{selected_k}")

with dashboard_col4:
    card(
        "Retained input energy",
        f"{cumulative_energy[selected_k - 1]:.2f}%"
    )

st.markdown("")

# =========================================================
# Tabs
# =========================================================

tab_overview, tab_standardization, tab_svd, tab_models, tab_prediction = st.tabs(
    [
        "📊 Project Overview",
        "📐 Standardization",
        "🔷 SVD Analysis",
        "📈 Model Comparison",
        "🔮 New Prediction"
    ]
)

# =========================================================
# Overview tab
# =========================================================

with tab_overview:
    st.header("Project Overview")

    left, right = st.columns([1.35, 1])

    with left:
        st.markdown(
            """
            <div class="section-box">
            <h3>Objective</h3>
            <p>
            This project predicts building Cooling Load from architectural
            design variables. Two models are compared:
            </p>
            <ol>
                <li>Full regression using all eight standardized features.</li>
                <li>Reduced regression using four SVD components.</li>
            </ol>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            """
            <div class="section-box">
            <h3>Mathematical workflow</h3>
            <ol>
                <li>Standardize the eight input variables.</li>
                <li>Fit the full least-squares regression model.</li>
                <li>Apply SVD to the standardized feature matrix.</li>
                <li>Retain the smallest number of components exceeding 90% energy.</li>
                <li>Fit the reduced regression model.</li>
                <li>Compare both models using four performance metrics.</li>
            </ol>
            </div>
            """,
            unsafe_allow_html=True
        )

    with right:
        st.markdown(
            """
            <div class="section-box">
            <h3>Dataset structure</h3>
            """,
            unsafe_allow_html=True
        )

        dataset_summary = pd.DataFrame({
            "Item": [
                "Observations",
                "Input variables",
                "Prediction target",
                "Matrix rank",
                "Selected components"
            ],
            "Value": [
                len(data),
                len(FEATURE_COLUMNS),
                "Cooling Load",
                matrix_rank,
                selected_k
            ]
        })

        st.dataframe(
            dataset_summary,
            hide_index=True,
            use_container_width=True
        )

        st.markdown("</div>", unsafe_allow_html=True)

    st.subheader("Dataset preview")
    st.dataframe(
        data.head(10),
        use_container_width=True
    )

    st.markdown(
        """
        <div class="warning-box">
        <b>Important methodological note:</b>
        Surface Area, Wall Area, and Roof Area satisfy an exact linear
        relationship. Therefore, the feature matrix has perfect
        multicollinearity and rank 7.
        </div>
        """,
        unsafe_allow_html=True
    )

# =========================================================
# Standardization tab
# =========================================================

with tab_standardization:
    st.header("Standardization of the Feature Matrix")

    st.latex(
        r"z_{ij}=\frac{x_{ij}-\mu_j}{s_j}"
    )

    st.write(
        """
        Standardization puts variables with different units and numerical
        ranges on a comparable scale. Cooling Load is kept in its original
        units because it is the prediction target.
        """
    )

    standardization_table = pd.DataFrame({
        "Feature": FEATURE_COLUMNS,
        "Mean": means,
        "Population SD": standard_deviations
    })

    st.dataframe(
        standardization_table.style.format({
            "Mean": "{:.4f}",
            "Population SD": "{:.4f}"
        }),
        hide_index=True,
        use_container_width=True
    )

    st.subheader("First-building standardized vector")

    first_vector_table = pd.DataFrame({
        "Feature": FEATURE_COLUMNS,
        "Original value": first_features,
        "Standardized value": first_standardized
    })

    st.dataframe(
        first_vector_table.style.format({
            "Original value": "{:.4f}",
            "Standardized value": "{:.4f}"
        }),
        hide_index=True,
        use_container_width=True
    )

    st.markdown(
        """
        <div class="section-box">
        <b>Interpretation:</b>
        A positive standardized value means that the observation is above the
        feature mean. A negative value means that it is below the feature mean.
        </div>
        """,
        unsafe_allow_html=True
    )

# =========================================================
# SVD tab
# =========================================================

with tab_svd:
    st.header("Singular Value Decomposition")

    st.latex(
        r"X_s=U\Sigma V^T"
    )

    st.write(
        """
        SVD identifies orthogonal directions of variation in the standardized
        feature matrix. The components are ordered by their singular values.
        """
    )

    singular_table = pd.DataFrame({
        "Component": np.arange(1, len(singular_values) + 1),
        "Singular value": singular_values,
        "Cumulative energy (%)": cumulative_energy
    })

    st.dataframe(
        singular_table.style.format({
            "Singular value": "{:.4f}",
            "Cumulative energy (%)": "{:.4f}"
        }),
        hide_index=True,
        use_container_width=True
    )

    energy_col1, energy_col2, energy_col3 = st.columns(3)

    with energy_col1:
        card("Matrix rank", str(matrix_rank))

    with energy_col2:
        card("Selected k", str(selected_k))

    with energy_col3:
        card(
            "Energy retained",
            f"{cumulative_energy[selected_k - 1]:.4f}%"
        )

    st.subheader("Singular values and cumulative energy")

    figure, axis1 = plt.subplots(figsize=(10, 4.8))

    components = np.arange(1, len(singular_values) + 1)

    axis1.bar(
        components,
        singular_values,
        color="#1f6f8b",
        alpha=0.85
    )

    axis1.set_xlabel("SVD component")
    axis1.set_ylabel("Singular value", color="#1f6f8b")
    axis1.tick_params(axis="y", labelcolor="#1f6f8b")
    axis1.set_xticks(components)

    axis2 = axis1.twinx()

    axis2.plot(
        components,
        cumulative_energy,
        color="#d1495b",
        marker="o",
        linewidth=2.5
    )

    axis2.axhline(
        90,
        color="#6c757d",
        linestyle="--",
        linewidth=1.5
    )

    axis2.axvline(
        selected_k,
        color="#159570",
        linestyle=":",
        linewidth=2
    )

    axis2.set_ylabel(
        "Cumulative energy (%)",
        color="#d1495b"
    )

    axis2.tick_params(
        axis="y",
        labelcolor="#d1495b"
    )

    axis2.set_ylim(0, 105)

    axis2.text(
        selected_k + 0.1,
        92,
        f"k = {selected_k}",
        color="#159570",
        fontweight="bold"
    )

    plt.title(
        "Singular Values and Cumulative Squared-Singular-Value Energy"
    )

    figure.tight_layout()
    st.pyplot(figure)

    st.markdown(
        f"""
        <div class="recommendation">
        <b>SVD decision:</b>
        The first {selected_k} components retain
        {cumulative_energy[selected_k - 1]:.4f}% of the input-matrix energy.
        Therefore, k = {selected_k} is the smallest acceptable choice.
        </div>
        """,
        unsafe_allow_html=True
    )

    st.subheader("Reduced matrix dimensions")

    dimensions_table = pd.DataFrame({
        "Matrix": ["Original standardized matrix Xs",
                   "Retained loading matrix V₄",
                   "Reduced matrix Z"],
        "Dimensions": [
            f"{X_scaled.shape[0]} × {X_scaled.shape[1]}",
            f"{V_k.shape[0]} × {V_k.shape[1]}",
            f"{reduced_matrix.shape[0]} × {reduced_matrix.shape[1]}"
        ]
    })

    st.dataframe(
        dimensions_table,
        hide_index=True,
        use_container_width=True
    )

# =========================================================
# Models tab
# =========================================================

with tab_models:
    st.header("Regression Models and Performance")

    model_col1, model_col2 = st.columns(2)

    with model_col1:
        st.markdown("### Full eight-feature model")

        full_parameters = pd.DataFrame({
            "Parameter": ["Intercept"] + [
                f"w{i}" for i in range(1, 9)
            ],
            "Value": theta_full
        })

        st.dataframe(
            full_parameters.style.format({
                "Value": "{:.4f}"
            }),
            hide_index=True,
            use_container_width=True
        )

    with model_col2:
        st.markdown("### Four-component SVD model")

        reduced_parameters = pd.DataFrame({
            "Parameter": ["Intercept"] + [
                f"c{i}" for i in range(1, selected_k + 1)
            ],
            "Value": theta_reduced
        })

        st.dataframe(
            reduced_parameters.style.format({
                "Value": "{:.4f}"
            }),
            hide_index=True,
            use_container_width=True
        )

    st.subheader("Performance comparison")

    performance_table = pd.DataFrame({
        "Metric": [
            "R²",
            "RMSE (kWh/m²)",
            "MAE (kWh/m²)",
            "MARE (%)"
        ],
        "Full model": [
            metrics_full["R²"],
            metrics_full["RMSE"],
            metrics_full["MAE"],
            metrics_full["MARE (%)"]
        ],
        "SVD-reduced model": [
            metrics_reduced["R²"],
            metrics_reduced["RMSE"],
            metrics_reduced["MAE"],
            metrics_reduced["MARE (%)"]
        ]
    })

    st.dataframe(
        performance_table.style.format({
            "Full model": "{:.4f}",
            "SVD-reduced model": "{:.4f}"
        }),
        hide_index=True,
        use_container_width=True
    )

    plot_col1, plot_col2 = st.columns(2)

    with plot_col1:
        st.markdown("### Model performance overview")

        figure, axis = plt.subplots(figsize=(7, 4.5))

        metric_names = ["R²", "RMSE", "MAE", "MARE"]
        full_values = [
            metrics_full["R²"],
            metrics_full["RMSE"],
            metrics_full["MAE"],
            metrics_full["MARE (%)"]
        ]
        reduced_values = [
            metrics_reduced["R²"],
            metrics_reduced["RMSE"],
            metrics_reduced["MAE"],
            metrics_reduced["MARE (%)"]
        ]

        x_positions = np.arange(len(metric_names))
        bar_width = 0.35

        axis.bar(
            x_positions - bar_width / 2,
            full_values,
            bar_width,
            label="Full model",
            color="#1f6f8b"
        )

        axis.bar(
            x_positions + bar_width / 2,
            reduced_values,
            bar_width,
            label="SVD model",
            color="#d1495b"
        )

        axis.set_xticks(x_positions)
        axis.set_xticklabels(metric_names)
        axis.set_ylabel("Metric value")
        axis.set_title("Full Model versus SVD Model")
        axis.legend()
        axis.grid(axis="y", alpha=0.25)

        figure.tight_layout()
        st.pyplot(figure)

    with plot_col2:
        st.markdown("### Absolute-error distribution")

        figure, axis = plt.subplots(figsize=(7, 4.5))

        axis.boxplot(
            [
                np.abs(y - predictions_full),
                np.abs(y - predictions_reduced)
            ]
        )

        axis.set_xticks([1, 2])
        axis.set_xticklabels([
            "Full model",
            "SVD model"
        ])

        axis.set_ylabel("Absolute error (kWh/m²)")
        axis.set_title("Absolute Prediction Errors")
        axis.grid(axis="y", alpha=0.25)

        figure.tight_layout()
        st.pyplot(figure)

    if metrics_full["R²"] > metrics_reduced["R²"]:
        st.markdown(
            """
            <div class="recommendation">
            <b>Recommendation:</b>
            The full eight-feature model is recommended when prediction accuracy
            is the main priority. The SVD model is useful when a simpler
            four-component representation is preferred.
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.info(
            "The reduced model has the higher R² for the uploaded dataset."
        )

    st.markdown(
        """
        <div class="warning-box">
        <b>Limitation:</b>
        These metrics are in-sample results because the models were fitted and
        evaluated using the same observations. A separate test set or
        cross-validation would be required to evaluate performance on unseen
        buildings.
        </div>
        """,
        unsafe_allow_html=True
    )

# =========================================================
# Prediction tab
# =========================================================

with tab_prediction:
    st.header("Cooling Load Prediction for a New Building")

    st.write(
        """
        Enter building-design values below. The application applies the same
        training-set means and standard deviations before making predictions.
        """
    )

    input_values = []

    input_col1, input_col2 = st.columns(2)

    for index, feature in enumerate(FEATURE_COLUMNS):
        default_value = float(data[feature].iloc[0])

        target_column_box = (
            input_col1 if index % 2 == 0 else input_col2
        )

        with target_column_box:
            value = st.number_input(
                feature,
                value=default_value,
                format="%.4f"
            )

        input_values.append(value)

    if st.button(
        "Generate Cooling Load Predictions",
        type="primary"
    ):
        new_features = np.array(input_values, dtype=float)

        new_standardized = (
            new_features - means
        ) / standard_deviations

        # Full-model prediction
        new_full_row = np.insert(
            new_standardized,
            0,
            1.0
        )

        new_full_prediction = float(
            new_full_row @ theta_full
        )

        # SVD prediction
        new_component_scores = new_standardized @ V_k

        new_reduced_row = np.insert(
            new_component_scores,
            0,
            1.0
        )

        new_reduced_prediction = float(
            new_reduced_row @ theta_reduced
        )

        result_col1, result_col2 = st.columns(2)

        with result_col1:
            card(
                "Full-model prediction",
                f"{new_full_prediction:.4f} kWh/m²"
            )

        with result_col2:
            card(
                "SVD-model prediction",
                f"{new_reduced_prediction:.4f} kWh/m²"
            )

        st.subheader("Prediction comparison")

        prediction_table = pd.DataFrame({
            "Model": [
                "Full eight-feature model",
                "Four-component SVD model"
            ],
            "Predicted Cooling Load (kWh/m²)": [
                new_full_prediction,
                new_reduced_prediction
            ]
        })

        st.dataframe(
            prediction_table.style.format({
                "Predicted Cooling Load (kWh/m²)": "{:.4f}"
            }),
            hide_index=True,
            use_container_width=True
        )

        st.subheader("Standardized input vector")

        standardized_input_table = pd.DataFrame({
            "Feature": FEATURE_COLUMNS,
            "Standardized value": new_standardized
        })

        st.dataframe(
            standardized_input_table.style.format({
                "Standardized value": "{:.4f}"
            }),
            hide_index=True,
            use_container_width=True
        )

        st.subheader("SVD component scores")

        component_table = pd.DataFrame({
            "Component": [
                f"c{i}" for i in range(1, selected_k + 1)
            ],
            "Score": new_component_scores
        })

        st.dataframe(
            component_table.style.format({
                "Score": "{:.4f}"
            }),
            hide_index=True,
            use_container_width=True
        )

# =========================================================
# Footer
# =========================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#627d98; font-size:0.85rem;">
    MEAI 504 | Mathematical AI for Building Cooling Load Prediction
    <br>
    Ordinary Least Squares Regression and SVD-Based Dimensionality Reduction
    </div>
    """,
    unsafe_allow_html=True
)

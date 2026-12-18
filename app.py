import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# إعداد الصفحة
st.set_page_config(
    page_title="Cooling Load Prediction",
    page_icon="🏢",
    layout="wide"
)

st.title("🏢 Building Cooling Load Prediction")
st.subheader("OLS Regression and SVD-Based Dimensionality Reduction")

st.write(
    """
    This application predicts building Cooling Load using standardized
    building-design features, ordinary least-squares regression, and
    SVD-based dimensionality reduction.
    """
)

# أسماء الأعمدة المطلوبة
feature_columns = [
    "Relative_Compactness",
    "Surface_Area",
    "Wall_Area",
    "Roof_Area",
    "Overall_Height",
    "Orientation",
    "Glazing_Area",
    "Glazing_Area_Distribution"
]

target_column = "Cooling_Load"

# رفع ملف Excel
st.sidebar.header("Upload Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload the Excel workbook",
    type=["xlsx", "xls"]
)

if uploaded_file is None:
    st.info("Please upload the Excel workbook from the sidebar to start.")
    st.stop()

# قراءة ملف Excel
try:
    df = pd.read_excel(uploaded_file)
except Exception as error:
    st.error(f"Could not read the Excel file: {error}")
    st.stop()

# التحقق من وجود الأعمدة
required_columns = feature_columns + [target_column]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    st.error(
        "The following required columns are missing: "
        + ", ".join(missing_columns)
    )
    st.write("Columns found in the uploaded file:")
    st.write(list(df.columns))
    st.stop()

# الاحتفاظ بالأعمدة المطلوبة فقط وحذف القيم المفقودة
data = df[required_columns].dropna().copy()

# إنشاء X و y
X = data[feature_columns].astype(float).to_numpy()
y = data[target_column].astype(float).to_numpy()

# التحقق من عدد البيانات
if len(data) == 0:
    st.error("The uploaded file does not contain valid data.")
    st.stop()

# -------------------------------------------------
# Standardization
# -------------------------------------------------

means = X.mean(axis=0)
stds = X.std(axis=0, ddof=0)

# منع القسمة على صفر
if np.any(stds == 0):
    st.error("At least one feature has zero standard deviation.")
    st.stop()

X_scaled = (X - means) / stds

# -------------------------------------------------
# Full eight-feature regression
# -------------------------------------------------

A_full = np.column_stack([
    np.ones(len(X_scaled)),
    X_scaled
])

theta_full = np.linalg.pinv(A_full) @ y

intercept_full = theta_full[0]
coefficients_full = theta_full[1:]

y_pred_full = A_full @ theta_full

# -------------------------------------------------
# SVD
# -------------------------------------------------

U, singular_values, Vt = np.linalg.svd(
    X_scaled,
    full_matrices=False
)

squared_energy = singular_values ** 2

cumulative_energy = (
    np.cumsum(squared_energy)
    / np.sum(squared_energy)
    * 100
)

# اختيار أصغر عدد من المكونات التي تحقق 90%
k = int(np.argmax(cumulative_energy >= 90) + 1)

V_k = Vt[:k, :].T

# المصفوفة المختزلة
Z = X_scaled @ V_k

# -------------------------------------------------
# Reduced SVD regression
# -------------------------------------------------

A_reduced = np.column_stack([
    np.ones(len(Z)),
    Z
])

theta_reduced = np.linalg.pinv(A_reduced) @ y

intercept_reduced = theta_reduced[0]
coefficients_reduced = theta_reduced[1:]

y_pred_reduced = A_reduced @ theta_reduced

# -------------------------------------------------
# Evaluation metrics
# -------------------------------------------------

def calculate_metrics(actual, predicted):
    absolute_errors = np.abs(actual - predicted)

    return {
        "R2": r2_score(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "MAE": mean_absolute_error(actual, predicted),
        "MARE": np.mean(absolute_errors / np.abs(actual)) * 100
    }


metrics_full = calculate_metrics(y, y_pred_full)
metrics_reduced = calculate_metrics(y, y_pred_reduced)

# -------------------------------------------------
# Sidebar information
# -------------------------------------------------

st.sidebar.success(f"Observations: {len(data)}")
st.sidebar.write(f"Number of input features: {len(feature_columns)}")
st.sidebar.write(f"Matrix rank: {np.linalg.matrix_rank(X_scaled)}")
st.sidebar.write(f"Selected SVD components: {k}")
st.sidebar.write(
    f"Retained energy: {cumulative_energy[k - 1]:.4f}%"
)

# -------------------------------------------------
# Tabs
# -------------------------------------------------

tab_dataset, tab_full, tab_svd, tab_evaluation, tab_prediction = st.tabs(
    [
        "Dataset",
        "Full Regression",
        "SVD Analysis",
        "Model Evaluation",
        "Prediction"
    ]
)

# -------------------------------------------------
# Dataset tab
# -------------------------------------------------

with tab_dataset:
    st.header("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Observations", len(data))

    with col2:
        st.metric("Input Features", len(feature_columns))

    with col3:
        st.metric(
            "Matrix Rank",
            np.linalg.matrix_rank(X_scaled)
        )

    st.subheader("Dataset Preview")
    st.dataframe(data.head(10), use_container_width=True)

    st.subheader("Feature Means and Standard Deviations")

    statistics_table = pd.DataFrame({
        "Feature": feature_columns,
        "Mean": means,
        "Population Standard Deviation": stds
    })

    st.dataframe(
        statistics_table.style.format({
            "Mean": "{:.4f}",
            "Population Standard Deviation": "{:.4f}"
        }),
        use_container_width=True
    )

# -------------------------------------------------
# Full regression tab
# -------------------------------------------------

with tab_full:
    st.header("Full Eight-Feature Regression")

    st.latex(r"\hat{y}=b+\sum_{j=1}^{8} w_j z_j")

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
        use_container_width=True
    )

    st.subheader("Regression Equation")

    equation = (
        f"ŷ = {intercept_full:.4f} "
        + " ".join(
            [
                f"{coefficient:+.4f} z{i}"
                for i, coefficient in enumerate(
                    coefficients_full,
                    start=1
                )
            ]
        )
    )

    st.code(equation)

    st.info(
        "The matrix contains perfect multicollinearity because "
        "Surface Area = Wall Area + 2(Roof Area)."
    )

# -------------------------------------------------
# SVD tab
# -------------------------------------------------

with tab_svd:
    st.header("SVD and Dimensionality Reduction")

    st.latex(r"X_s=U\Sigma V^T")

    singular_values_table = pd.DataFrame({
        "Component": np.arange(1, len(singular_values) + 1),
        "Singular Value": singular_values,
        "Cumulative Energy (%)": cumulative_energy
    })

    st.dataframe(
        singular_values_table.style.format({
            "Singular Value": "{:.4f}",
            "Cumulative Energy (%)": "{:.4f}"
        }),
        use_container_width=True
    )

    st.success(
        f"The smallest number of components retaining at least 90% "
        f"of the energy is k = {k}."
    )

    st.write(
        f"Retained energy: {cumulative_energy[k - 1]:.4f}%"
    )

    st.write(
        f"Feature reduction: "
        f"{(len(feature_columns) - k) / len(feature_columns) * 100:.2f}%"
    )

    # رسم singular values والطاقة التراكمية
    figure, axis1 = plt.subplots(figsize=(9, 4))

    components = np.arange(1, len(singular_values) + 1)

    axis1.bar(
        components,
        singular_values,
        color="steelblue",
        alpha=0.8
    )

    axis1.set_xlabel("SVD Component")
    axis1.set_ylabel("Singular Value", color="steelblue")
    axis1.tick_params(axis="y", labelcolor="steelblue")
    axis1.set_xticks(components)

    axis2 = axis1.twinx()

    axis2.plot(
        components,
        cumulative_energy,
        color="darkred",
        marker="o",
        linewidth=2
    )

    axis2.axhline(
        90,
        color="gray",
        linestyle="--",
        label="90% threshold"
    )

    axis2.axvline(
        k,
        color="green",
        linestyle=":",
        label=f"k = {k}"
    )

    axis2.set_ylabel(
        "Cumulative Energy (%)",
        color="darkred"
    )

    axis2.tick_params(axis="y", labelcolor="darkred")
    axis2.set_ylim(0, 105)
    axis2.legend(loc="lower right")

    plt.title("Singular Values and Cumulative Energy")
    figure.tight_layout()

    st.pyplot(figure)

# -------------------------------------------------
# Evaluation tab
# -------------------------------------------------

with tab_evaluation:
    st.header("Model Evaluation")

    evaluation_table = pd.DataFrame({
        "Metric": [
            "R²",
            "RMSE (kWh/m²)",
            "MAE (kWh/m²)",
            "MARE (%)"
        ],
        "Full Model": [
            metrics_full["R2"],
            metrics_full["RMSE"],
            metrics_full["MAE"],
            metrics_full["MARE"]
        ],
        "Four-Component Model": [
            metrics_reduced["R2"],
            metrics_reduced["RMSE"],
            metrics_reduced["MAE"],
            metrics_reduced["MARE"]
        ]
    })

    st.dataframe(
        evaluation_table.style.format({
            "Full Model": "{:.4f}",
            "Four-Component Model": "{:.4f}"
        }),
        use_container_width=True
    )

    st.subheader("Absolute Error Distribution")

    figure, axis = plt.subplots(figsize=(8, 4))

    axis.boxplot(
        [
            np.abs(y - y_pred_full),
            np.abs(y - y_pred_reduced)
        ],
        tick_labels=[
            "Full Model",
            "SVD Model"
        ]
    )

    axis.set_ylabel("Absolute Error (kWh/m²)")
    axis.set_title("Absolute Prediction Errors")
    axis.grid(axis="y", alpha=0.3)

    st.pyplot(figure)

    st.write(
        """
        The full eight-feature model performs better on all four metrics.
        The SVD-reduced model uses 50% fewer predictors but loses some
        information useful for predicting Cooling Load.
        
        These results are in-sample because both models were fitted and
        evaluated using the same 150 observations.
        """
    )

# -------------------------------------------------
# Prediction tab
# -------------------------------------------------

with tab_prediction:
    st.header("New Building Prediction")

    st.write(
        "Enter the eight building-design values to obtain predictions "
        "from both models."
    )

    input_values = []

    for feature in feature_columns:
        default_value = float(data[feature].iloc[0])

        value = st.number_input(
            feature,
            value=default_value,
            format="%.4f"
        )

        input_values.append(value)

    if st.button("Predict Cooling Load"):

        new_features = np.array(input_values, dtype=float)

        new_standardized = (
            new_features - means
        ) / stds

        # Full-model prediction
        new_full_row = np.insert(
            new_standardized,
            0,
            1.0
        )

        prediction_full = (
            new_full_row @ theta_full
        )

        # SVD-reduced prediction
        new_components = new_standardized @ V_k

        new_reduced_row = np.insert(
            new_components,
            0,
            1.0
        )

        prediction_reduced = (
            new_reduced_row @ theta_reduced
        )

        column1, column2 = st.columns(2)

        with column1:
            st.metric(
                "Full-Model Prediction",
                f"{prediction_full:.4f} kWh/m²"
            )

        with column2:
            st.metric(
                "SVD-Model Prediction",
                f"{prediction_reduced:.4f} kWh/m²"
            )

        st.subheader("Standardized Feature Vector")
        st.write(new_standardized)

        st.subheader("SVD Component Scores")
        st.write(new_components)

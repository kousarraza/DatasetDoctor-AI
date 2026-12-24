import io
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_absolute_error, mean_squared_error, r2_score,
    confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.inspection import permutation_importance

st.set_page_config(page_title="DatasetDoctor AI", page_icon="🩺", layout="wide")

st.markdown("""
<style>
.main {background-color: #f7f9fc;}
.block-container {padding-top: 1.5rem;}
div[data-testid="stMetric"] {
  background: white; padding: 14px; border-radius: 12px;
  border: 1px solid #e8edf5;
}
</style>
""", unsafe_allow_html=True)

st.title("🩺 DatasetDoctor AI")
st.subheader("Diagnose. Clean. Analyze. Predict. Explain.")
st.caption("An intelligent dataset quality and machine-learning readiness assistant.")

with st.sidebar:
    st.header("Upload your dataset")
    uploaded = st.file_uploader("Choose CSV or Excel file", type=["csv", "xlsx", "xls"])
    st.divider()
    st.markdown("**What this tool checks**")
    st.write("• Missing and duplicate records")
    st.write("• Numeric outliers")
    st.write("• Data types and distributions")
    st.write("• Potential target leakage signals")
    st.write("• Baseline ML performance")
    st.write("• Feature importance")

if uploaded is None:
    st.info("Upload a CSV or Excel file to begin, or explore the built-in sample dataset.")
    if st.button("Load sample dataset"):
        from sklearn.datasets import load_breast_cancer
        sample = load_breast_cancer(as_frame=True)
        df = sample.frame
        df["diagnosis"] = df.pop("target").map({0: "malignant", 1: "benign"})
        st.session_state["sample_df"] = df
        st.rerun()
    if "sample_df" not in st.session_state:
        st.markdown("### How it works")
        st.markdown("1. Upload a dataset.  2. Review its health report.  3. Follow cleaning recommendations.  4. Train a baseline model.")
        st.stop()
    df = st.session_state["sample_df"].copy()
else:
    try:
        if uploaded.name.lower().endswith(".csv"):
            df = pd.read_csv(uploaded)
        else:
            df = pd.read_excel(uploaded)
    except Exception as e:
        st.error(f"Could not read the file: {e}")
        st.stop()

if df.empty:
    st.error("The uploaded dataset is empty.")
    st.stop()

# Basic safety / usability limits
if len(df) > 200000:
    st.warning("Large dataset detected. The app will use a 200,000-row sample for interactive analysis.")
    df = df.sample(200000, random_state=42)

st.success(f"Loaded dataset: {df.shape[0]:,} rows × {df.shape[1]:,} columns")

tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview & Diagnosis", "🧹 Recommendations", "🤖 Train a model", "📥 Export"])

with tab1:
    st.header("Dataset overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Columns", f"{df.shape[1]:,}")
    c3.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
    c4.metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")

    missing_pct = float(df.isna().sum().sum() / max(df.size, 1) * 100)
    duplicate_pct = float(df.duplicated().mean() * 100)
    # Transparent heuristic score; not a universal statistical quality measure.
    score = max(0, min(100, 100 - min(missing_pct * 1.5, 50) - min(duplicate_pct * 0.5, 20)))
    st.subheader("Dataset health indicator")
    st.progress(int(score))
    st.metric("Heuristic health score", f"{score:.1f}/100")
    st.caption("A simple screening indicator based on missing-cell and duplicate-row percentages. It is not a validated measure of overall dataset quality.")

    st.subheader("Data preview")
    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Column profile")
    profile = pd.DataFrame({
        "Column": df.columns.astype(str),
        "Data type": [str(x) for x in df.dtypes],
        "Missing": df.isna().sum().values,
        "Missing (%)": (df.isna().mean().values * 100).round(2),
        "Unique values": df.nunique(dropna=True).values
    })
    st.dataframe(profile, use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.subheader("Missing values by column")
        miss = df.isna().sum().sort_values(ascending=False)
        miss = miss[miss > 0]
        if len(miss):
            fig, ax = plt.subplots()
            miss.head(20).plot(kind="bar", ax=ax)
            ax.set_ylabel("Missing cells")
            ax.tick_params(axis="x", rotation=60)
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.success("No missing values detected.")
    with right:
        st.subheader("Numeric distributions")
        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        if numeric_cols:
            selected_num = st.selectbox("Choose numeric column", numeric_cols, key="hist_col")
            fig, ax = plt.subplots()
            df[selected_num].dropna().hist(ax=ax, bins=25)
            ax.set_title(selected_num)
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("No numeric columns found.")

    st.subheader("Potential numeric outliers (IQR screening)")
    numeric = df.select_dtypes(include=np.number)
    outlier_rows = []
    for col in numeric.columns:
        s = numeric[col].dropna()
        if len(s) < 4:
            continue
        q1, q3 = s.quantile(.25), s.quantile(.75)
        iqr = q3 - q1
        if iqr == 0:
            count = 0
        else:
            count = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        outlier_rows.append({"Column": col, "IQR outlier count": count,
                             "Outlier (%)": round(count / max(len(s), 1) * 100, 2)})
    if outlier_rows:
        st.dataframe(pd.DataFrame(outlier_rows).sort_values("IQR outlier count", ascending=False), use_container_width=True)
    else:
        st.info("Not enough numeric data for IQR screening.")

with tab2:
    st.header("Smart data-quality recommendations")
    issues = []
    for col in df.columns:
        nmiss = int(df[col].isna().sum())
        if nmiss:
            pct = nmiss / len(df) * 100
            advice = "Consider median imputation for numeric columns or most-frequent imputation for categorical columns. Review whether missingness itself is informative."
            issues.append(("Missing values", col, f"{nmiss} ({pct:.1f}%)", advice))
        if df[col].nunique(dropna=True) <= 1:
            issues.append(("Constant column", col, str(df[col].nunique(dropna=True)), "Consider removing this column because it contains no variation."))
        if df[col].nunique(dropna=True) == len(df) and len(df) > 1:
            issues.append(("Possible identifier", col, "Nearly unique", "Check whether this is an ID. Identifiers may not generalize and can cause leakage if used as predictors."))
    dup = int(df.duplicated().sum())
    if dup:
        issues.append(("Duplicate rows", "All columns", str(dup), "Inspect duplicates before removing them; repeated observations may be legitimate in some domains."))

    if issues:
        st.dataframe(pd.DataFrame(issues, columns=["Issue", "Column", "Evidence", "Recommendation"]), use_container_width=True)
    else:
        st.success("No common screening issues detected.")

    st.subheader("Potential target leakage checks")
    st.caption("These are warning signals, not proof of leakage. Confirm using domain knowledge and the data collection process.")
    leak_candidates = []
    for col in df.columns:
        name = str(col).lower()
        if any(term in name for term in ["target", "label", "outcome", "result", "diagnosis", "class", "future", "post_", "after_"]):
            leak_candidates.append(col)
    if leak_candidates:
        st.warning("Review these columns carefully before selecting predictors: " + ", ".join(map(str, leak_candidates)))
    else:
        st.info("No obvious leakage-related column names found. Leakage can still exist without recognizable names.")

    st.subheader("Download diagnosis report")
    report = [
        "DatasetDoctor AI - Dataset Diagnosis",
        f"Rows: {len(df)}",
        f"Columns: {df.shape[1]}",
        f"Missing cells: {int(df.isna().sum().sum())}",
        f"Duplicate rows: {int(df.duplicated().sum())}",
        f"Heuristic health score: {score:.1f}/100",
        "",
        "Column profile:",
        profile.to_string(index=False),
        "",
        "Recommendations:",
        pd.DataFrame(issues, columns=["Issue", "Column", "Evidence", "Recommendation"]).to_string(index=False) if issues else "No common screening issues detected."
    ]
    st.download_button("Download diagnosis report (TXT)", "\n".join(report), "datasetdoctor_report.txt", "text/plain")

with tab3:
    st.header("Train a baseline machine-learning model")
    st.warning("Use this as an initial benchmark, not as proof that a model is production-ready. Check class balance, sampling, leakage, and domain validity.")
    target = st.selectbox("Select target column", options=list(df.columns))
    task = st.radio("Problem type", ["Classification", "Regression"], horizontal=True)
    model_name = st.selectbox("Model", ["Random Forest", "Linear / Logistic Regression"])
    test_size = st.slider("Test set (%)", 10, 40, 20, 5) / 100

    if st.button("Train baseline model", type="primary"):
        data = df.dropna(subset=[target]).copy()
        if len(data) < 20:
            st.error("At least 20 non-missing target rows are recommended for this baseline.")
        elif data[target].nunique() < 2:
            st.error("The selected target must contain at least two distinct values.")
        elif task == "Classification" and data[target].nunique() > 30:
            st.error("This simple interface supports up to 30 target classes. Consider grouping or reframing the task.")
        else:
            X = data.drop(columns=[target])
            y = data[target]
            # Remove obvious constant and all-null predictors
            X = X.loc[:, X.nunique(dropna=True) > 1]
            if X.shape[1] == 0:
                st.error("No usable predictor columns remain.")
            else:
                numeric_features = X.select_dtypes(include=np.number).columns.tolist()
                categorical_features = [c for c in X.columns if c not in numeric_features]
                transformers = []
                if numeric_features:
                    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
                    transformers.append(("num", num_pipe, numeric_features))
                if categorical_features:
                    cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                          ("onehot", OneHotEncoder(handle_unknown="ignore"))])
                    transformers.append(("cat", cat_pipe, categorical_features))
                prep = ColumnTransformer(transformers)
                if task == "Classification":
                    stratify = y if y.value_counts().min() >= 2 else None
                    if model_name == "Random Forest":
                        estimator = RandomForestClassifier(n_estimators=150, random_state=42, class_weight="balanced")
                    else:
                        estimator = LogisticRegression(max_iter=1500, class_weight="balanced")
                else:
                    stratify = None
                    if model_name == "Random Forest":
                        estimator = RandomForestRegressor(n_estimators=150, random_state=42)
                    else:
                        estimator = LinearRegression()

                pipe = Pipeline([("preprocessor", prep), ("model", estimator)])
                try:
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=test_size, random_state=42, stratify=stratify
                    )
                    pipe.fit(X_train, y_train)
                    pred = pipe.predict(X_test)
                    st.session_state["trained_pipe"] = pipe
                    st.session_state["trained_features"] = list(X.columns)
                    st.session_state["trained_target"] = str(target)
                    st.session_state["trained_task"] = task
                    st.session_state["test_X"] = X_test
                    st.session_state["test_y"] = y_test
                    st.session_state["test_pred"] = pred
                    st.session_state["test_score"] = None

                    st.subheader("Evaluation results")
                    if task == "Classification":
                        metrics = {
                            "Accuracy": accuracy_score(y_test, pred),
                            "Precision (weighted)": precision_score(y_test, pred, average="weighted", zero_division=0),
                            "Recall (weighted)": recall_score(y_test, pred, average="weighted", zero_division=0),
                            "F1 (weighted)": f1_score(y_test, pred, average="weighted", zero_division=0)
                        }
                        cols = st.columns(4)
                        for col, (name, value) in zip(cols, metrics.items()):
                            col.metric(name, f"{value:.3f}")
                        fig, ax = plt.subplots()
                        ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=ax, xticks_rotation=45)
                        st.pyplot(fig)
                        plt.close(fig)
                    else:
                        rmse = mean_squared_error(y_test, pred) ** 0.5
                        metrics = {"MAE": mean_absolute_error(y_test, pred), "RMSE": rmse, "R²": r2_score(y_test, pred)}
                        cols = st.columns(3)
                        for col, (name, value) in zip(cols, metrics.items()):
                            col.metric(name, f"{value:.3f}")
                    st.success("Baseline model trained successfully.")
                    st.caption("Metrics depend on this dataset, target, split and preprocessing. Compare against simple baselines and use cross-validation before drawing conclusions.")

                    st.subheader("Permutation feature importance")
                    try:
                        pi = permutation_importance(pipe, X_test, y_test, n_repeats=5, random_state=42,
                                                    scoring="f1_weighted" if task == "Classification" else "r2")
                        imp = pd.DataFrame({"Feature": X.columns, "Importance": pi.importances_mean})
                        imp = imp.sort_values("Importance", ascending=False).head(15)
                        st.dataframe(imp, use_container_width=True)
                        fig, ax = plt.subplots()
                        ax.barh(imp["Feature"][::-1], imp["Importance"][::-1])
                        ax.set_xlabel("Mean permutation importance")
                        st.pyplot(fig)
                        plt.close(fig)
                    except Exception as e:
                        st.info(f"Feature importance could not be calculated: {e}")
                except Exception as e:
                    st.error(f"Model training failed: {e}")
                    st.info("Check whether the selected target has enough examples per class and whether the dataset contains unusual values.")

    if "trained_pipe" in st.session_state:
        st.subheader("Saved model session")
        st.write(f"Target: **{st.session_state['trained_target']}** | Task: **{st.session_state['trained_task']}**")
        st.caption("The model is stored only in this Streamlit session; it is not permanently saved.")

with tab4:
    st.header("Export your work")
    st.write("Download the uploaded dataset or a simple cleaned copy with duplicate rows removed.")
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button("Download original dataset as CSV", csv_bytes, "dataset_export.csv", "text/csv")
    cleaned = df.drop_duplicates().copy()
    cleaned_bytes = cleaned.to_csv(index=False).encode("utf-8")
    st.download_button("Download copy with exact duplicate rows removed", cleaned_bytes, "dataset_deduplicated.csv", "text/csv")
    st.caption("No missing values are automatically deleted or imputed in the exported dataset. Review recommendations before changing source data.")

st.divider()
st.caption("DatasetDoctor AI | Hackathon prototype | Always validate automated recommendations with domain expertise.")

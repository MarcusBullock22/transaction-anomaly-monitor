import pandas as pd
import streamlit as st
from monitor.detection import FEATURES, evaluate, score, train
from monitor.sample import sample

st.set_page_config(page_title="AI Data Quality Monitor", layout="wide")

st.title("AI Data Quality Monitor")

st.write("AI-powered anomaly detection for identifying potential data quality issues.")


@st.cache_resource
def baseline():
    training, records = sample()
    model = train(training)
    return model, score(model, records)


model, df = baseline()
true_positives, false_positives, precision, recall = evaluate(df)
st.sidebar.header("Data Input")

uploaded_file = st.sidebar.file_uploader("Upload a CSV file", type=["csv"])

if uploaded_file is not None:
    uploaded_df = pd.read_csv(uploaded_file)

    missing_columns = [
        column for column in FEATURES if column not in uploaded_df.columns
    ]

    if missing_columns:
        st.sidebar.error(
            "Uploaded CSV is missing required columns: " + ", ".join(missing_columns)
        )
    else:
        uploaded_df = score(model, uploaded_df)

        st.sidebar.success("CSV analyzed successfully.")

        st.subheader("Uploaded Dataset Results")

        upload_col1, upload_col2 = st.columns(2)

        upload_col1.metric("Uploaded Records", len(uploaded_df))

        upload_col2.metric("Flagged Records", int(uploaded_df["ai_anomaly"].sum()))

        st.dataframe(
            uploaded_df[uploaded_df["ai_anomaly"] == 1].sort_values(
                "anomaly_score", ascending=False
            ),
            use_container_width=True,
        )
else:
    st.sidebar.info("Using synthetic demonstration dataset.")

st.subheader("Synthetic Transaction Data")


st.metric("Total Records", len(df))

st.metric("AI Flagged Records", int(df["ai_anomaly"].sum()))

st.dataframe(df, use_container_width=True)

st.subheader("AI Flagged Records")

flagged_records = df[df["ai_anomaly"] == 1].sort_values(
    "anomaly_score", ascending=False
)

st.dataframe(flagged_records, use_container_width=True)

st.subheader("Model Performance")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Correctly Detected", int(true_positives))

col2.metric("False Positives", int(false_positives))

col3.metric("Precision", f"{precision:.1%}")

col4.metric("Recall", f"{recall:.1%}")

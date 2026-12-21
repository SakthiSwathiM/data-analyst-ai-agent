import streamlit as st
import pandas as pd
from profiler import profile_dataset
from agent import run_analysis_agent

st.set_page_config(page_title="Data Analyst AI Agent", page_icon="📊", layout="wide")
st.title("📊 Autonomous Data Analyst AI Agent")
st.caption("Upload any CSV dataset, inspect its profile, and ask questions in plain English.")

uploaded_file = st.file_uploader(
    "Upload a file",
    type=["csv", "xlsx", "xls", "pdf", "docx", "txt", "json"],
)

if uploaded_file:
    import io
import pandas as pd
from pypdf import PdfReader
from docx import Document

def load_uploaded_file(uploaded_file):
    name = uploaded_file.name.lower()
    raw_bytes = uploaded_file.getvalue()

    if name.endswith(".csv"):
        return "dataframe", pd.read_csv(io.BytesIO(raw_bytes))
    if name.endswith((".xlsx", ".xls")):
        return "dataframe", pd.read_excel(io.BytesIO(raw_bytes))
    if name.endswith(".json"):
        return "dataframe", pd.read_json(io.BytesIO(raw_bytes))
    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw_bytes))
        text = "\n".join((page.extract_text() or "") for page in reader.pages)
        return "text", text
    if name.endswith(".docx"):
        doc = Document(io.BytesIO(raw_bytes))
        text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        return "text", text
    if name.endswith(".txt"):
        return "text", raw_bytes.decode("utf-8", errors="replace")

    return "text", raw_bytes.decode("utf-8", errors="replace")
    df = pd.read_csv(uploaded_file)
    profile = profile_dataset(df)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows", profile["rows"])
    col2.metric("Columns", profile["columns"])
    col3.metric("Missing Values", sum(profile["missing_values"].values()))
    col4.metric("Duplicates", profile["duplicates"])

    with st.expander("Preview Dataset & Column Summary"):
        st.dataframe(df.head(10), use_container_width=True)
        st.json(profile["dtypes"])

    st.divider()
    question = st.text_input(
        "Ask your AI Analyst a question:",
        placeholder="e.g., What are the top 5 categories by revenue? Show a bar chart."
    )

    if st.button("Run Analysis", type="primary") and question:
        with st.spinner("Agent is analyzing data and writing code..."):
            result = run_analysis_agent(df, profile, question)

        if result["success"]:
            st.success(f"Completed in {result['attempts']} attempt(s).")
            st.subheader("Key Insights")
            st.write(result["insight"])

            if result["fig"] is not None:
                st.plotly_chart(result["fig"], use_container_width=True)

            if result["result_df"] is not None:
                st.dataframe(result["result_df"], use_container_width=True)

            with st.expander("View Generated Python Code"):
                st.code(result["code"], language="python")
        else:
            st.error("Agent could not complete the task after multiple retries.")
            st.code(result["error"], language="text")

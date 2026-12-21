import io
import os
import pandas as pd
import streamlit as st
from docx import Document
from google import genai
from pypdf import PdfReader

from agent import run_analysis_agent
from profiler import profile_dataset

st.set_page_config(page_title="Data Analyst AI Agent", page_icon="📊", layout="wide")
st.title("📊 Autonomous Data Analyst AI Agent")
st.caption("Upload CSV, Excel, JSON, PDF, DOCX, or TXT files, inspect them, and ask questions in plain English.")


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


def answer_from_document(text: str, question: str) -> str:
    api_key = st.secrets.get("GEMINI_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        return "Missing GEMINI_API_KEY in Streamlit Secrets or environment variables."

    client = genai.Client(api_key=api_key)
    prompt = (
        "Answer the user's question using only the uploaded document text below.\n\n"
        f"Document:\n{text[:30000]}\n\n"
        f"Question: {question}"
    )
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    return response.text or "No response returned."


def build_data_report_md(file_name: str, question: str, result: dict) -> str:
    parts = [
        "# Data Analysis Report",
        f"- **File:** {file_name}",
        f"- **Question:** {question}",
        f"- **Attempts:** {result.get('attempts', 'N/A')}",
        "",
        "## Key Insights",
        str(result.get("insight") or ""),
        "",
    ]
    if result.get("result_df") is not None:
        parts.extend([
            "## Result Table (CSV Preview)",
            "```csv",
            result["result_df"].to_csv(index=False).strip(),
            "```",
            "",
        ])
    if result.get("code"):
        parts.extend([
            "## Generated Python Code",
            "```python",
            str(result["code"]),
            "```",
        ])
    return "\n".join(parts)


def build_doc_report_md(file_name: str, question: str, answer: str) -> str:
    return "\n".join([
        "# Document Analysis Report",
        f"- **File:** {file_name}",
        f"- **Question:** {question}",
        "",
        "## Answer",
        answer,
    ])


uploaded_file = st.file_uploader(
    "Upload a file",
    type=["csv", "xlsx", "xls", "pdf", "docx", "txt", "json"],
)

if uploaded_file:
    try:
        kind, content = load_uploaded_file(uploaded_file)
    except Exception as e:
        st.exception(e)
        st.stop()

    base_name = os.path.splitext(uploaded_file.name)[0]

    if kind == "dataframe":
        df = content
        profile = profile_dataset(df)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Rows", profile["rows"])
        col2.metric("Columns", profile["columns"])
        col3.metric("Missing Values", sum(profile["missing_values"].values()))
        col4.metric("Duplicates", profile["duplicates"])

        with st.expander("Preview Dataset & Column Summary"):
            st.dataframe(df.head(10), width="stretch")
            st.json(profile["dtypes"])

        st.divider()
        question = st.text_input(
            "Ask your AI Analyst a question:",
            placeholder="e.g., What are the top 5 categories by revenue? Show a bar chart.",
        )

        data_state_key = f"data_result_{uploaded_file.name}"
        if st.button("Run Analysis", type="primary") and question:
            with st.spinner("Agent is analyzing data and writing code..."):
                result = run_analysis_agent(df, profile, question)
            st.session_state[data_state_key] = {"question": question, "result": result}

        saved = st.session_state.get(data_state_key)
        if saved:
            result = saved["result"]
            saved_question = saved["question"]

            if result["success"]:
                st.success(f"Completed in {result['attempts']} attempt(s).")
                st.subheader("Key Insights")
                st.write(result["insight"])

                if result["fig"] is not None:
                    st.plotly_chart(result["fig"], width="stretch")

                if result["result_df"] is not None:
                    st.dataframe(result["result_df"], width="stretch")
                    csv_bytes = result["result_df"].to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="⬇️ Download Result Table (CSV)",
                        data=csv_bytes,
                        file_name=f"{base_name}_result.csv",
                        mime="text/csv",
                        key=f"dl_csv_{uploaded_file.name}",
                    )

                with st.expander("View Generated Python Code"):
                    st.code(result["code"], language="python")

                report_md = build_data_report_md(uploaded_file.name, saved_question, result)
                st.download_button(
                    label="⬇️ Download Analysis Report (Markdown)",
                    data=report_md.encode("utf-8"),
                    file_name=f"{base_name}_analysis_report.md",
                    mime="text/markdown",
                    key=f"dl_data_md_{uploaded_file.name}",
                )
            else:
                st.error("Agent could not complete the task after multiple retries.")
                st.code(result["error"], language="text")
    else:
        text = content or ""
        st.subheader("Document Preview")
        st.text_area("Extracted text", text[:10000], height=260)

        st.divider()
        question = st.text_input(
            "Ask a question about this document:",
            placeholder="e.g., Summarize the key points or list eligible candidates.",
        )

        doc_state_key = f"doc_result_{uploaded_file.name}"
        if st.button("Analyze Document", type="primary") and question:
            if not text.strip():
                st.warning("No readable text could be extracted from this file (it may be scanned images).")
            else:
                with st.spinner("Reading document with Gemini..."):
                    answer = answer_from_document(text, question)
                st.session_state[doc_state_key] = {"question": question, "answer": answer}

        saved_doc = st.session_state.get(doc_state_key)
        if saved_doc:
            answer = saved_doc["answer"]
            saved_question = saved_doc["question"]
            st.subheader("Answer")
            st.write(answer)

            doc_report_md = build_doc_report_md(uploaded_file.name, saved_question, answer)
            st.download_button(
                label="⬇️ Download Document Report (Markdown)",
                data=doc_report_md.encode("utf-8"),
                file_name=f"{base_name}_document_report.md",
                mime="text/markdown",
                key=f"dl_doc_md_{uploaded_file.name}",
            )

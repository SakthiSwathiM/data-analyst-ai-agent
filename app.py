import base64
import html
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


def collect_figures(result: dict) -> list:
    figs = []
    if isinstance(result.get("figs"), (list, tuple)):
        figs.extend([f for f in result["figs"] if f is not None])
    if result.get("fig") is not None and result["fig"] not in figs:
        figs.append(result["fig"])
    return figs


def fig_to_html_block(fig, index: int) -> str:
    try:
        png_bytes = fig.to_image(format="png", width=1100, height=550, scale=2)
        b64 = base64.b64encode(png_bytes).decode("ascii")
        return (
            f'<div class="chart-card">'
            f'<h3>Chart {index}</h3>'
            f'<img src="data:image/png;base64,{b64}" '
            f'alt="Chart {index}" '
            f'style="max-width:100%;height:auto;border:1px solid #d1d5db;border-radius:8px;" />'
            f'</div>'
        )
    except Exception:
        # Fallback: embed interactive Plotly HTML if kaleido/Chromium is unavailable
        try:
            plotly_html = fig.to_html(full_html=False, include_plotlyjs="cdn")
            return f'<div class="chart-card"><h3>Chart {index}</h3>{plotly_html}</div>'
        except Exception:
            return f'<div class="chart-card"><p>Chart {index} could not be exported.</p></div>'


def build_complete_data_report_html(file_name: str, question: str, result: dict) -> bytes:
    figs = collect_figures(result)
    charts_section = ""
    if figs:
        blocks = [fig_to_html_block(fig, i + 1) for i, fig in enumerate(figs)]
        charts_section = "<h2>Charts & Visualizations</h2>\n" + "\n".join(blocks)

    table_section = ""
    if result.get("result_df") is not None:
        table_section = (
            "<h2>Result Table</h2>\n"
            + result["result_df"].to_html(index=False, border=1)
        )

    code_section = ""
    if result.get("code"):
        code_section = (
            "<h2>Generated Python Code</h2>\n"
            f"<pre><code>{html.escape(str(result['code']))}</code></pre>"
        )

    report = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Complete Analysis Report - {html.escape(file_name)}</title>
  <style>
    body {{ font-family: Arial, sans-serif; max-width: 1000px; margin: 32px auto; padding: 0 18px; color: #1f2937; }}
    h1, h2, h3 {{ color: #111827; }}
    .meta {{ background: #f9fafb; border: 1px solid #e5e7eb; padding: 14px; border-radius: 8px; margin-bottom: 20px; }}
    .chart-card {{ margin: 18px 0; }}
    table {{ border-collapse: collapse; width: 100%; margin: 14px 0; }}
    th, td {{ padding: 8px 12px; text-align: left; border: 1px solid #d1d5db; }}
    pre {{ background: #f3f4f6; padding: 14px; border-radius: 8px; overflow-x: auto; }}
  </style>
</head>
<body>
  <h1>Complete Data Analysis Report</h1>
  <div class="meta">
    <strong>File:</strong> {html.escape(file_name)}<br/>
    <strong>Question:</strong> {html.escape(question)}<br/>
    <strong>Attempts:</strong> {html.escape(str(result.get('attempts', 'N/A')))}
  </div>
  <h2>Key Insights</h2>
  <p>{html.escape(str(result.get('insight') or '')).replace(chr(10), '<br/>')}</p>
  {charts_section}
  {table_section}
  {code_section}
</body>
</html>"""
    return report.encode("utf-8")


def build_complete_doc_report_html(file_name: str, question: str, answer: str) -> bytes:
    report = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Document Report - {html.escape(file_name)}</title>
  <style>
    body {{ font-family: Arial, sans-serif; max-width: 960px; margin: 32px auto; padding: 0 18px; color: #1f2937; }}
    h1, h2 {{ color: #111827; }}
    .meta {{ background: #f9fafb; border: 1px solid #e5e7eb; padding: 14px; border-radius: 8px; margin-bottom: 20px; }}
  </style>
</head>
<body>
  <h1>Document Analysis Report</h1>
  <div class="meta">
    <strong>File:</strong> {html.escape(file_name)}<br/>
    <strong>Question:</strong> {html.escape(question)}
  </div>
  <h2>Answer</h2>
  <p>{html.escape(answer).replace(chr(10), '<br/>')}</p>
</body>
</html>"""
    return report.encode("utf-8")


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

                for fig in collect_figures(result):
                    st.plotly_chart(fig, width="stretch")

                if result["result_df"] is not None:
                    st.dataframe(result["result_df"], width="stretch")

                with st.expander("View Generated Python Code"):
                    st.code(result["code"], language="python")

                full_report_html = build_complete_data_report_html(
                    uploaded_file.name, saved_question, result
                )
                st.download_button(
                    label="⬇️ Download Full Analysis Report (HTML + Charts)",
                    data=full_report_html,
                    file_name=f"{base_name}_complete_report.html",
                    mime="text/html",
                    key=f"dl_complete_html_{uploaded_file.name}",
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

            doc_report_html = build_complete_doc_report_html(
                uploaded_file.name, saved_question, answer
            )
            st.download_button(
                label="⬇️ Download Document Report (HTML)",
                data=doc_report_html,
                file_name=f"{base_name}_document_report.html",
                mime="text/html",
                key=f"dl_doc_html_{uploaded_file.name}",
            )

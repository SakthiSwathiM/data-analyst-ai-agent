# 📊 Autonomous Data Analyst AI Agent

An end-to-end AI web app that loads CSV datasets, profiles schema & data quality, writes and executes Python/Pandas/Plotly code using the Gemini API, and self-corrects errors automatically.

## Features
- **Automatic Data Profiling:** Displays rows, columns, missing values, duplicates, and column data types.
- **Natural Language Analysis:** Ask questions in plain English to generate insights, summary tables, and interactive Plotly charts.
- **Self-Correcting Code Execution:** Captures runtime tracebacks and automatically retries (up to 3 attempts) if generated code fails.
- **Code Transparency:** Expandable viewer to inspect the exact Python code written by the agent.

## Tech Stack
- Python, Streamlit, Pandas, Plotly, Google Gemini API (`google-genai`), python-dotenv

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
**Live App:** https://sakthi-data-analyst-ai.streamlit.app/

## Demo
![Autonomous Data Analyst AI Agent Demo](Screenshot%202026-12-21%20113527.png)

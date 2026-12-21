import os
import traceback
import pandas as pd
import plotly.express as px
from google import genai
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"

def _clean_code(text: str) -> str:
    """Strips markdown code fences if the model includes them."""
    text = text.strip()
    if text.startswith("```python"):
        text = text[len("```python"):]
    elif text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    return text.strip()

def run_analysis_agent(df: pd.DataFrame, profile: dict, user_question: str, max_retries: int = 3):
    """Generates, executes, and self-corrects Python analysis code."""
    system_prompt = f"""
You are an expert Data Analyst AI Agent.
You have a pandas DataFrame already loaded as `df`.
Here is the dataset profile:
- Rows: {profile['rows']}, Columns: {profile['columns']}
- Column names & types: {profile['dtypes']}
- Missing values: {profile['missing_values']}
- Sample rows:
{profile['sample_rows']}

Write ONLY executable Python code (no explanation text) that answers the user's question.
Rules:
1. Store your final text summary/insight in a string variable called `insight`.
2. If a chart helps, store a Plotly figure object in a variable called `fig` (using `px`). Otherwise set `fig = None`.
3. Optionally store any relevant output DataFrame in a variable called `result_df` (or set `result_df = None`).
4. Do NOT call `fig.show()`, `plt.show()`, or `print()`. Do NOT load any files.
"""

    prompt = f"{system_prompt}\nUser Question: {user_question}"
    last_error = ""
    code = ""

    for attempt in range(1, max_retries + 1):
        response = client.models.generate_content(model=MODEL, contents=prompt)
        code = _clean_code(response.text)

        local_env = {"df": df.copy(), "pd": pd, "px": px, "fig": None, "insight": "", "result_df": None}
        try:
            exec(code, {"__builtins__": __builtins__}, local_env)
            return {
                "success": True,
                "attempts": attempt,
                "code": code,
                "insight": local_env.get("insight", "Analysis complete."),
                "fig": local_env.get("fig"),
                "result_df": local_env.get("result_df"),
            }
        except Exception:
            last_error = traceback.format_exc()
            prompt = (
                f"{system_prompt}\nUser Question: {user_question}\n\n"
                f"Your previous code failed:\n{code}\n\n"
                f"Error traceback:\n{last_error}\n\n"
                f"Fix the bug and return ONLY corrected Python code."
            )

    return {
        "success": False,
        "attempts": max_retries,
        "code": code,
        "error": last_error
    }
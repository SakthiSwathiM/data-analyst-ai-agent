import pandas as pd

def profile_dataset(df: pd.DataFrame) -> dict:
    """Returns a structured summary of the dataset for both UI and AI context."""
    return {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "column_names": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
        "duplicates": int(df.duplicated().sum()),
        "sample_rows": df.head(5).to_string(index=False),
        "numeric_summary": df.describe().round(2).to_string() if not df.select_dtypes(include="number").empty else "No numeric columns"
    }
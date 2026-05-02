import pandas as pd
from typing import Any


def result_to_summary(result_type: str, result_data: Any, max_rows: int = 5) -> str:
    if result_data is None:
        return "No result."

    if result_type == "scalar":
        return f"Result: {result_data}"

    if result_type == "dataframe" and isinstance(result_data, pd.DataFrame):
        df = result_data
        summary_lines = [f"DataFrame with {df.shape[0]} rows x {df.shape[1]} columns."]
        if df.shape[0] > 0:
            summary_lines.append(f"Columns: {list(df.columns)}")
            preview = df.head(max_rows).to_string(index=False)
            summary_lines.append(f"Preview:\n{preview}")
        return "\n".join(summary_lines)

    return str(result_data)[:500]
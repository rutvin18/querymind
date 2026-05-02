import pandas as pd
from typing import Optional
import json


def load_csv(uploaded_file) -> Optional[pd.DataFrame]:
    try:
        if uploaded_file.name.endswith(".csv"):
            try:
                df = pd.read_csv(uploaded_file, encoding="utf-8")
            except UnicodeDecodeError:
                uploaded_file.seek(0)
                try:
                    df = pd.read_csv(uploaded_file, encoding="latin1")
                except UnicodeDecodeError:
                    uploaded_file.seek(0)
                    df = pd.read_csv(uploaded_file, encoding="cp1252")
        elif uploaded_file.name.endswith((".xlsx", ".xls")):
            df = pd.read_excel(uploaded_file)
        else:
            return None
        return df
    except Exception as e:
        raise ValueError(f"Failed to load file: {str(e)}")


def _safe_serialize(obj):
    """Convert non-JSON-serializable objects to strings."""
    if hasattr(obj, 'isoformat'):
        return obj.isoformat()
    if hasattr(obj, 'item'):
        return obj.item()
    return str(obj)


def infer_schema(df: pd.DataFrame) -> dict:
    # Convert sample rows safely
    sample_rows = []
    for record in df.head(3).to_dict(orient="records"):
        safe_record = {}
        for k, v in record.items():
            try:
                json.dumps(v)
                safe_record[k] = v
            except (TypeError, ValueError):
                safe_record[k] = str(v)
        sample_rows.append(safe_record)

    schema = {
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "columns": [],
        "sample": sample_rows,
    }

    for col in df.columns:
        col_info = {
            "name": col,
            "dtype": str(df[col].dtype),
            "null_count": int(df[col].isnull().sum()),
            "unique_count": int(df[col].nunique()),
        }

        if pd.api.types.is_numeric_dtype(df[col]):
            col_info["stats"] = {
                "min": float(df[col].min()) if not df[col].isnull().all() else None,
                "max": float(df[col].max()) if not df[col].isnull().all() else None,
                "mean": float(df[col].mean()) if not df[col].isnull().all() else None,
            }
        elif pd.api.types.is_object_dtype(df[col]):
            top_vals = df[col].value_counts().head(5).index.tolist()
            col_info["sample_values"] = [str(v) for v in top_vals]

        schema["columns"].append(col_info)

    return schema


def get_schema_summary(df: pd.DataFrame) -> str:
    lines = [f"Dataset: {df.shape[0]} rows x {df.shape[1]} columns", ""]
    lines.append("Columns:")
    for col in df.columns:
        dtype = str(df[col].dtype)
        nulls = df[col].isnull().sum()
        line = f"  - {col} ({dtype})"
        if nulls > 0:
            line += f" [{nulls} nulls]"
        lines.append(line)
    return "\n".join(lines)

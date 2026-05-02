import streamlit as st
import pandas as pd
from typing import Optional
import plotly.graph_objects as go


def render_message(role: str, content: str):
    with st.chat_message(role):
        st.markdown(content)


def render_result_message(
    query: str,
    code: str,
    result_type: str,
    result_data,
    explanation: str,
    chart: Optional[go.Figure],
    intent: str,
):
    with st.chat_message("assistant"):

        st.markdown(
            f'<span style="background:#1e1b4b;color:#a78bfa;padding:2px 10px;'
            f'border-radius:12px;font-size:11px;font-family:monospace;">⚡ {intent}</span>',
            unsafe_allow_html=True,
        )
        st.markdown("")

        st.markdown(explanation)

        if chart is not None:
            st.plotly_chart(chart, use_container_width=True)

        if result_type == "dataframe" and isinstance(result_data, pd.DataFrame):
            if len(result_data) > 100:
                st.caption(f"Showing first 100 of {len(result_data)} rows")
                st.dataframe(result_data.head(100), use_container_width=True)
            else:
                st.dataframe(result_data, use_container_width=True)

        elif result_type == "scalar":
            st.markdown(
                f'<div style="background:#0f172a;border:1px solid #334155;'
                f'border-radius:8px;padding:16px 24px;font-family:monospace;'
                f'font-size:24px;color:#a78bfa;display:inline-block;">'
                f'{result_data}</div>',
                unsafe_allow_html=True,
            )

        with st.expander("View generated code", expanded=False):
            st.code(code, language="python")


def render_error_message(query: str, error: str):
    with st.chat_message("assistant"):
        st.error(f"Could not process: {query}")
        with st.expander("Error details"):
            st.code(error, language="text")
        st.markdown("Try rephrasing your question or check that column names match your dataset.")


def render_dataset_preview(df: pd.DataFrame):
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Rows", f"{df.shape[0]:,}")
    with col2:
        st.metric("Columns", df.shape[1])
    with col3:
        nulls = df.isnull().sum().sum()
        st.metric("Null Values", f"{nulls:,}")

    with st.expander("Dataset preview (first 5 rows)"):
        st.dataframe(df.head(5), use_container_width=True)

    with st.expander("Column info"):
        info_data = []
        for col in df.columns:
            info_data.append({
                "Column": col,
                "Type": str(df[col].dtype),
                "Non-null": int(df[col].count()),
                "Unique": int(df[col].nunique()),
            })
        st.dataframe(pd.DataFrame(info_data), use_container_width=True)
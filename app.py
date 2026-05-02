import streamlit as st
from dotenv import load_dotenv
import pandas as pd

load_dotenv()

from core.data_loader import load_csv, get_schema_summary
from core.intent_engine import detect_intent, get_suggested_chart
from core.llm_handler import generate_pandas_code, generate_explanation
from core.sandbox import execute_code, format_result
from ui.chat import (
    render_result_message,
    render_error_message,
    render_dataset_preview,
)
from ui.charts import render_chart
from utils.helpers import result_to_summary


st.set_page_config(
    page_title="QueryMind",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Inter:wght@300;400;500;600&display=swap');

.stApp {
    background: linear-gradient(135deg, #0a0a0f 0%, #0f0f1a 50%, #0a0f1a 100%);
    font-family: 'Inter', sans-serif;
}
[data-testid="stSidebar"] {
    background: rgba(15, 15, 30, 0.95) !important;
    border-right: 1px solid rgba(167, 139, 250, 0.15);
}
h1, h2, h3 {
    font-family: 'IBM Plex Mono', monospace !important;
    color: #e2e8f0 !important;
}
[data-testid="stMetric"] {
    background: rgba(167, 139, 250, 0.05);
    border: 1px solid rgba(167, 139, 250, 0.15);
    border-radius: 8px;
    padding: 12px;
}
.stButton > button {
    background: linear-gradient(135deg, #6C63FF, #4f46e5);
    color: white;
    border: none;
    border-radius: 8px;
    font-family: 'IBM Plex Mono', monospace;
}
</style>
""", unsafe_allow_html=True)


if "messages" not in st.session_state:
    st.session_state.messages = []
if "df" not in st.session_state:
    st.session_state.df = None
if "file_name" not in st.session_state:
    st.session_state.file_name = None


with st.sidebar:
    st.markdown("## ⚡ QueryMind")
    st.markdown(
        '<p style="color:#64748b;font-size:12px;font-family:monospace;">AI-Powered Data Analyst</p>',
        unsafe_allow_html=True,
    )
    st.divider()

    uploaded_file = st.file_uploader(
        "Upload Dataset",
        type=["csv", "xlsx", "xls"],
        help="Upload a CSV or Excel file to start querying",
    )

    if uploaded_file is not None:
        if uploaded_file.name != st.session_state.file_name:
            try:
                df = load_csv(uploaded_file)
                st.session_state.df = df
                st.session_state.file_name = uploaded_file.name
                st.session_state.messages = []
                st.success(f"Loaded: {uploaded_file.name}")
            except ValueError as e:
                st.error(str(e))

    if st.session_state.df is not None:
        st.divider()
        st.markdown("**Dataset Info**")
        df = st.session_state.df
        st.markdown(
            f'<p style="font-family:monospace;font-size:12px;color:#94a3b8;">'
            f'📁 {st.session_state.file_name}<br>'
            f'📊 {df.shape[0]:,} rows × {df.shape[1]} cols</p>',
            unsafe_allow_html=True,
        )

        st.markdown("**Columns**")
        for col in df.columns:
            dtype = str(df[col].dtype)
            color = "#a78bfa" if "int" in dtype or "float" in dtype else "#48cae4"
            st.markdown(
                f'<p style="font-family:monospace;font-size:11px;margin:2px 0;">'
                f'<span style="color:{color};">■</span> {col} '
                f'<span style="color:#475569;">({dtype})</span></p>',
                unsafe_allow_html=True,
            )

        st.divider()
        if st.button("Clear Chat"):
            st.session_state.messages = []
            st.rerun()

    st.divider()
    st.markdown(
        '<p style="font-size:11px;color:#334155;font-family:monospace;">'
        'Powered by Gemini API<br>Built with Streamlit + Plotly</p>',
        unsafe_allow_html=True,
    )


if st.session_state.df is None:
    st.markdown(
        """
        <div style="text-align:center;padding:80px 20px;">
            <h1 style="font-size:48px;background:linear-gradient(135deg,#a78bfa,#48cae4);
            -webkit-background-clip:text;-webkit-text-fill-color:transparent;
            font-family:'IBM Plex Mono',monospace;">QueryMind</h1>
            <p style="color:#64748b;font-size:16px;margin-top:8px;">
            Upload a CSV and ask questions in plain English
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cols = st.columns(3)
    examples = [
        ("📊", "Aggregation", "What is the total revenue by region?"),
        ("🔍", "Filtering", "Show all rows where sales > 10000"),
        ("📈", "Trends", "How did monthly orders trend over the year?"),
        ("🏆", "Ranking", "What are the top 10 products by profit?"),
        ("🔗", "Correlation", "What is the relationship between price and quantity?"),
        ("📋", "Summary", "Give me an overview of this dataset"),
    ]
    for i, (icon, label, example) in enumerate(examples):
        with cols[i % 3]:
            st.markdown(
                f"""<div style="background:rgba(167,139,250,0.05);border:1px solid rgba(167,139,250,0.15);
                border-radius:10px;padding:16px;margin:4px 0;">
                <p style="font-size:20px;margin:0;">{icon}</p>
                <p style="color:#a78bfa;font-family:monospace;font-size:11px;margin:4px 0;">{label}</p>
                <p style="color:#94a3b8;font-size:13px;margin:0;font-style:italic;">"{example}"</p>
                </div>""",
                unsafe_allow_html=True,
            )

else:
    df = st.session_state.df

    if not st.session_state.messages:
        st.markdown("### Dataset Overview")
        render_dataset_preview(df)
        st.markdown("---")
        st.markdown(
            '<p style="color:#64748b;font-family:monospace;font-size:13px;">'
            '💬 Ask anything about your data below</p>',
            unsafe_allow_html=True,
        )

    for msg in st.session_state.messages:
        if msg["role"] == "user":
            with st.chat_message("user"):
                st.markdown(msg["content"])
        elif msg["role"] == "assistant":
            if msg.get("type") == "result":
                chart = render_chart(
                    msg.get("result_data"),
                    msg.get("chart_type", "table"),
                    msg.get("query", ""),
                ) if isinstance(msg.get("result_data"), pd.DataFrame) else None

                render_result_message(
                    query=msg["query"],
                    code=msg["code"],
                    result_type=msg["result_type"],
                    result_data=msg["result_data"],
                    explanation=msg["explanation"],
                    chart=chart,
                    intent=msg["intent"],
                )
            elif msg.get("type") == "error":
                render_error_message(msg["query"], msg["error"])

    query = st.chat_input("Ask a question about your data...")

    if query:
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.spinner("Analysing..."):
            try:
                intent, confidence = detect_intent(query)
                chart_type = get_suggested_chart(intent)

                code = generate_pandas_code(query, df, intent, chart_type)

                success, raw_result, error_msg = execute_code(code, df)
                if not success:
                    raise RuntimeError(error_msg)

                formatted = format_result(raw_result)
                result_type = formatted["type"]
                result_data = formatted["data"]

                summary = result_to_summary(result_type, result_data)
                explanation = generate_explanation(query, code, summary)

                chart = None
                if result_type == "dataframe" and isinstance(result_data, pd.DataFrame):
                    chart = render_chart(result_data, chart_type, query)

                render_result_message(
                    query=query,
                    code=code,
                    result_type=result_type,
                    result_data=result_data,
                    explanation=explanation,
                    chart=chart,
                    intent=intent.value,
                )

                st.session_state.messages.append({
                    "role": "assistant",
                    "type": "result",
                    "query": query,
                    "code": code,
                    "result_type": result_type,
                    "result_data": result_data,
                    "explanation": explanation,
                    "chart_type": chart_type,
                    "intent": intent.value,
                })

            except Exception as e:
                error_str = str(e)
                render_error_message(query, error_str)
                st.session_state.messages.append({
                    "role": "assistant",
                    "type": "error",
                    "query": query,
                    "error": error_str,
                })
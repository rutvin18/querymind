import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import Optional


CHART_COLORS = [
    "#6C63FF", "#48CAE4", "#F77F00", "#06D6A0",
    "#EF476F", "#FFD166", "#118AB2", "#073B4C",
]


def render_chart(
    df: pd.DataFrame,
    chart_type: str,
    query: str = "",
) -> Optional[go.Figure]:

    if df is None or df.empty or len(df.columns) < 1:
        return None

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    categorical_cols = df.select_dtypes(exclude="number").columns.tolist()

    try:
        # Multiple numeric columns + one categorical = grouped bar chart
        if len(categorical_cols) == 1 and len(numeric_cols) >= 2 and len(df) <= 50:
            melted = df.melt(
                id_vars=categorical_cols[0],
                value_vars=numeric_cols,
                var_name="Metric",
                value_name="Value",
            )
            fig = px.bar(
                melted,
                x=categorical_cols[0],
                y="Value",
                color="Metric",
                barmode="group",
                color_discrete_sequence=CHART_COLORS,
                title=query[:80] if query else "Comparison",
            )
            _style_figure(fig)
            return fig

        if chart_type == "bar" and len(categorical_cols) >= 1 and len(numeric_cols) >= 1:
            fig = px.bar(
                df,
                x=categorical_cols[0],
                y=numeric_cols[0],
                color_discrete_sequence=CHART_COLORS,
                title=query[:80] if query else "Result",
            )
            _style_figure(fig)
            return fig

        elif chart_type == "line" and len(numeric_cols) >= 1:
            x_col = categorical_cols[0] if categorical_cols else df.columns[0]
            fig = px.line(
                df,
                x=x_col,
                y=numeric_cols[0],
                color_discrete_sequence=CHART_COLORS,
                title=query[:80] if query else "Trend",
                markers=True,
            )
            _style_figure(fig)
            return fig

        elif chart_type == "pie" and len(categorical_cols) >= 1 and len(numeric_cols) >= 1:
            fig = px.pie(
                df,
                names=categorical_cols[0],
                values=numeric_cols[0],
                color_discrete_sequence=CHART_COLORS,
                title=query[:80] if query else "Distribution",
            )
            _style_figure(fig)
            return fig

        elif chart_type == "histogram" and len(numeric_cols) >= 1:
            fig = px.histogram(
                df,
                x=numeric_cols[0],
                color_discrete_sequence=CHART_COLORS,
                title=query[:80] if query else "Distribution",
                nbins=30,
            )
            _style_figure(fig)
            return fig

        elif chart_type == "scatter" and len(numeric_cols) >= 2:
            fig = px.scatter(
                df,
                x=numeric_cols[0],
                y=numeric_cols[1],
                color_discrete_sequence=CHART_COLORS,
                title=query[:80] if query else "Correlation",
            )
            _style_figure(fig)
            return fig

        else:
            return _smart_fallback(df, query)

    except Exception:
        return None


def _smart_fallback(df: pd.DataFrame, query: str = "") -> Optional[go.Figure]:
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    categorical_cols = df.select_dtypes(exclude="number").columns.tolist()

    try:
        if len(categorical_cols) >= 1 and len(numeric_cols) >= 1 and len(df) <= 50:
            fig = px.bar(
                df,
                x=categorical_cols[0],
                y=numeric_cols[0],
                color_discrete_sequence=CHART_COLORS,
                title=query[:80] if query else "Result",
            )
            _style_figure(fig)
            return fig
        elif len(numeric_cols) >= 1:
            fig = px.histogram(
                df,
                x=numeric_cols[0],
                color_discrete_sequence=CHART_COLORS,
                title=query[:80] if query else "Distribution",
            )
            _style_figure(fig)
            return fig
    except Exception:
        pass
    return None


def _style_figure(fig: go.Figure):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,15,25,0.6)",
        font=dict(family="monospace", color="#e2e8f0", size=12),
        title_font=dict(size=14, color="#a78bfa"),
        margin=dict(l=40, r=40, t=50, b=40),
        xaxis=dict(
            gridcolor="rgba(255,255,255,0.05)",
            linecolor="rgba(255,255,255,0.1)",
        ),
        yaxis=dict(
            gridcolor="rgba(255,255,255,0.05)",
            linecolor="rgba(255,255,255,0.1)",
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0.3)",
            bordercolor="rgba(255,255,255,0.1)",
        ),
    )
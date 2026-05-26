from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


BLUE = "#2563EB"
RED = "#EF4444"


def apply_layout(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height,
        template="plotly_white",
        margin=dict(l=24, r=24, t=52, b=28),
        font=dict(family="Arial, Microsoft YaHei, sans-serif", size=13, color="#111827"),
        plot_bgcolor="white",
        paper_bgcolor="white",
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#E5E7EB")
    return fig


def survival_curve(life_table: pd.DataFrame) -> go.Figure:
    fig = px.line(
        life_table,
        x="age",
        y="lx",
        title="生存曲线 lx",
        labels={"age": "年龄", "lx": "生存人数 lx"},
        color_discrete_sequence=[BLUE],
    )
    fig.update_traces(line=dict(width=3))
    return apply_layout(fig)


def mortality_curve(life_table: pd.DataFrame) -> go.Figure:
    fig = px.line(
        life_table,
        x="age",
        y="qx",
        title="死亡率曲线 qx",
        labels={"age": "年龄", "qx": "死亡概率 qx"},
        color_discrete_sequence=[RED],
    )
    fig.update_yaxes(tickformat=".2%")
    fig.update_traces(line=dict(width=3))
    return apply_layout(fig)

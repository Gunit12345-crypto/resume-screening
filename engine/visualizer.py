"""Plotly chart visualizer tailored for a modern SaaS recruitment intelligence platform.

Inspired by Linear, Stripe, and Vercel design aesthetics:
- Crisp typography (Inter / System)
- Slate-900 text and Slate-400 muted labels
- Soft border lines (#e2e8f0) and subtle grid (#f8fafc)
- Sophisticated color palette (Indigo, Emerald, Amber, Rose)
"""

from typing import Dict, List, Optional
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


# Linear / Stripe inspired palette
COLOR_PRIMARY = "#3b82f6"    # Vibrant Blue
COLOR_INDIGO = "#6366f1"     # Indigo
COLOR_SUCCESS = "#10b981"    # Emerald
COLOR_WARNING = "#f59e0b"    # Amber
COLOR_DANGER = "#f43f5e"     # Rose
COLOR_PURPLE = "#8b5cf6"     # Purple
COLOR_TEXT_MAIN = "#0f172a"  # Slate 900
COLOR_TEXT_MUTED = "#64748b" # Slate 500
COLOR_GRID = "#f1f5f9"       # Slate 100
COLOR_BORDER = "#e2e8f0"     # Slate 200

LAYOUT_DEFAULTS = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family='Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif', color=COLOR_TEXT_MAIN, size=12),
    margin=dict(l=20, r=20, t=40, b=30),
)


def create_ranking_chart(df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart showing ranked candidate scores with rounded visual feel."""
    if df.empty:
        return go.Figure()

    sorted_df = df.sort_values("Overall Score", ascending=True)

    colors = [
        COLOR_SUCCESS if score >= 80 else (COLOR_PRIMARY if score >= 50 else COLOR_WARNING)
        for score in sorted_df["Overall Score"]
    ]

    fig = go.Figure(
        go.Bar(
            x=sorted_df["Overall Score"],
            y=sorted_df["Candidate_Unique"],
            orientation="h",
            marker=dict(
                color=colors,
                line=dict(color="#ffffff", width=2),
                cornerradius=6
            ),
            text=[f"  {s:.1f}%" for s in sorted_df["Overall Score"]],
            textposition="inside",
            insidetextanchor="end",
            textfont=dict(color="#ffffff", family="Inter, sans-serif", size=11),
            hovertemplate="<b>%{y}</b><br>Overall Score: %{x:.1f}%<extra></extra>"
        )
    )

    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title=dict(text="<b>Candidate Score Rankings</b>", font=dict(size=13, color=COLOR_TEXT_MAIN), x=0.01),
        xaxis=dict(title="", range=[0, 105], showgrid=True, gridcolor=COLOR_GRID, zeroline=False),
        yaxis=dict(title="", showgrid=False, tickfont=dict(size=11, color=COLOR_TEXT_MAIN)),
        height=300
    )
    return fig


def create_recommendation_donut(df: pd.DataFrame) -> go.Figure:
    """Modern donut chart with subtle borders and clear proportions."""
    if df.empty:
        return go.Figure()

    counts = df["Recommendation"].value_counts().reset_index()
    counts.columns = ["Recommendation", "Count"]

    color_map = {
        "Strong Match": COLOR_SUCCESS,
        "Good Match": COLOR_PRIMARY,
        "Needs Review": COLOR_WARNING
    }
    pie_colors = [color_map.get(rec, COLOR_TEXT_MUTED) for rec in counts["Recommendation"]]

    total = len(df)
    fig = go.Figure(
        go.Pie(
            labels=counts["Recommendation"],
            values=counts["Count"],
            hole=0.68,
            marker=dict(colors=pie_colors, line=dict(color="#ffffff", width=2.5)),
            textinfo="value",
            textfont=dict(family="Inter, sans-serif", size=12, color="#ffffff"),
            hovertemplate="<b>%{label}</b><br>Count: %{value} (%{percent})<extra></extra>"
        )
    )

    # Center annotation
    fig.add_annotation(
        text=f"<b style='font-size:22px; color:{COLOR_TEXT_MAIN}'>{total}</b><br><span style='font-size:11px; color:{COLOR_TEXT_MUTED}'>Candidates</span>",
        x=0.5, y=0.5,
        font=dict(family="Inter, sans-serif"),
        showarrow=False
    )

    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title=dict(text="<b>Recommendation Tiers</b>", font=dict(size=13, color=COLOR_TEXT_MAIN), x=0.01),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5, font=dict(size=11)),
        height=300
    )
    return fig


def create_skill_frequency_chart(df: pd.DataFrame) -> go.Figure:
    """Bar chart showing most frequently matched skills across all candidates."""
    if df.empty:
        return go.Figure()

    frequency: Dict[str, int] = {}
    for skills_list in df["Matched Skills"]:
        for skill in skills_list:
            frequency[skill] = frequency.get(skill, 0) + 1

    if not frequency:
        fig = go.Figure()
        fig.update_layout(**LAYOUT_DEFAULTS, title="No required skills matched in resumes")
        return fig

    skill_df = pd.DataFrame(list(frequency.items()), columns=["Skill", "Candidates"]).sort_values("Candidates", ascending=True)

    fig = go.Figure(
        go.Bar(
            x=skill_df["Candidates"],
            y=skill_df["Skill"],
            orientation="h",
            marker=dict(
                color=COLOR_INDIGO,
                line=dict(color="#ffffff", width=2),
                cornerradius=5
            ),
            text=[f" {c}" for c in skill_df["Candidates"]],
            textposition="outside",
            textfont=dict(color=COLOR_TEXT_MUTED, size=11),
            hovertemplate="<b>%{y}</b><br>Detected in: %{x} candidate(s)<extra></extra>"
        )
    )

    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title=dict(text="<b>Skill Distribution (Detected)</b>", font=dict(size=13, color=COLOR_TEXT_MAIN), x=0.01),
        xaxis=dict(title="", showgrid=True, gridcolor=COLOR_GRID, dtick=1, zeroline=False),
        yaxis=dict(title="", tickfont=dict(size=11, color=COLOR_TEXT_MAIN)),
        height=300
    )
    return fig


def create_score_scatter_chart(df: pd.DataFrame) -> go.Figure:
    """Scatter comparison of Skill Match % vs TF-IDF Relevance % with clean grid."""
    if df.empty or "TF-IDF Similarity" not in df.columns:
        return go.Figure()

    valid_df = df.copy()
    valid_df["TF-IDF Display"] = valid_df["TF-IDF Similarity"].fillna(0.0)

    fig = px.scatter(
        valid_df,
        x="Skill Match",
        y="TF-IDF Display",
        text="Candidate",
        color="Recommendation",
        color_discrete_map={
            "Strong Match": COLOR_SUCCESS,
            "Good Match": COLOR_PRIMARY,
            "Needs Review": COLOR_WARNING
        },
        hover_data=["Filename", "Overall Score"],
        title="<b>Skill Match vs. Semantic Relevance</b>"
    )

    fig.update_traces(
        marker=dict(size=11, line=dict(width=1.5, color="#ffffff")),
        textposition="top center",
        textfont=dict(size=10, family="Inter, sans-serif")
    )

    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title=dict(font=dict(size=13, color=COLOR_TEXT_MAIN), x=0.01),
        xaxis=dict(title="Exact Skill Match (%)", range=[-5, 110], showgrid=True, gridcolor=COLOR_GRID, zeroline=False),
        yaxis=dict(title="TF-IDF Relevance (%)", range=[-5, 110], showgrid=True, gridcolor=COLOR_GRID, zeroline=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=10)),
        height=320
    )
    return fig


def create_candidate_comparison_radar(
    selected_df: pd.DataFrame,
    total_required_skills: int
) -> go.Figure:
    """Multi-candidate radar chart with sleek transparency and clean polar coordinates."""
    if selected_df.empty:
        return go.Figure()

    categories = [
        "Overall Score",
        "Skill Match",
        "Context Relevance",
        "Technical Breadth"
    ]

    fig = go.Figure()
    palette = [COLOR_PRIMARY, COLOR_SUCCESS, COLOR_INDIGO]

    for idx, (_, row) in enumerate(selected_df.iterrows()):
        tfidf = row["TF-IDF Similarity"] if row["TF-IDF Similarity"] is not None else 0.0
        breadth_pct = (len(row["Matched Skills"]) / total_required_skills * 100.0) if total_required_skills > 0 else 0.0

        values = [
            row["Overall Score"],
            row["Skill Match"],
            tfidf,
            min(100.0, breadth_pct)
        ]
        values.append(values[0])
        radar_categories = categories + [categories[0]]

        color = palette[idx % len(palette)]
        fig.add_trace(
            go.Scatterpolar(
                r=values,
                theta=radar_categories,
                fill="toself",
                name=row["Candidate"],
                line=dict(color=color, width=2.5),
                opacity=0.45
            )
        )

    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], showline=False, gridcolor=COLOR_GRID, tickfont=dict(size=9)),
            angularaxis=dict(tickfont=dict(size=11, family="Inter, sans-serif", color=COLOR_TEXT_MAIN)),
            bgcolor="rgba(0,0,0,0)"
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family='Inter, -apple-system, sans-serif', color=COLOR_TEXT_MAIN, size=11),
        margin=dict(l=35, r=35, t=30, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5, font=dict(size=11)),
        height=360
    )
    return fig

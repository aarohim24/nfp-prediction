"""
app.py
======
Dash web application for the NFP Peak Day Prediction project.

Displays dataset statistics, model validation results, and interactive
figures from the Fehring et al. Marquette NFP dataset analysis.

To run locally:
    python3 app.py

For production (Render.com):
    gunicorn app:server
"""

import os
import json
import requests as http_requests

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from dash import Dash, html, dcc, Input, Output, State, callback
import dash_bootstrap_components as dbc

# Expose Flask server for Gunicorn / Render
from src.data_loader import load_and_clean, build_subject_split
from src.validation  import evaluate_on_test_set

# ---- Palette (mirrors assets/style.css) ------------------------------
C = {
    "blush":      "#f5ddd6",
    "rose":       "#d4919a",
    "rose_deep":  "#b5616c",
    "rose_light": "#f9e8e5",
    "sage":       "#a8c5a0",
    "sage_light": "#ddeedd",
    "ivory":      "#faf7f4",
    "stone":      "#7a6e6e",
    "ink":        "#3d3535",
    "white":      "#ffffff",
}

FONT_DISPLAY = "DM Serif Display, Georgia, serif"
FONT_BODY    = "DM Sans, system-ui, sans-serif"

# ---- Load data once at startup ----------------------------------------
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

df = load_and_clean(DATA_DIR)
train_subj, test_subj = build_subject_split(df, random_seed=42)
results = evaluate_on_test_set(df, train_subj, test_subj)

results_df = results["results_df"]
metrics    = results["metrics"]
wilcoxon   = results["wilcoxon"]

# ---- Helpers ----------------------------------------------------------

def encode_png(path: str) -> str:
    """Base64-encode a PNG for inline display."""
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()


def plotly_error_violin() -> go.Figure:
    """Interactive violin + box comparison of absolute errors."""
    fig = go.Figure()

    for col, name, color in [
        ("baseline_error", "Standard Days Baseline", C["rose"]),
        ("bayesian_error", "Bayesian Luteal Model",  C["sage"]),
    ]:
        vals = results_df[col].dropna().values
        fig.add_trace(go.Violin(
            y=vals,
            name=name,
            box_visible=True,
            meanline_visible=True,
            line_color=color,
            fillcolor=color,
            opacity=0.55,
            points=False,
        ))

    fig.update_layout(
        paper_bgcolor=C["white"],
        plot_bgcolor=C["ivory"],
        font_family=FONT_BODY,
        font_color=C["ink"],
        margin=dict(l=20, r=20, t=20, b=20),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=12),
        ),
        yaxis=dict(
            title="Absolute Error (days)",
            gridcolor=C["blush"],
            zeroline=False,
        ),
        xaxis=dict(showgrid=False),
        violingap=0.3,
        showlegend=True,
        height=380,
    )
    return fig


def plotly_scatter(model: str = "both") -> go.Figure:
    """Predicted vs actual scatter for one or both models."""
    fig = go.Figure()
    actual = results_df["peak_day"]
    lo = actual.min() - 1
    hi = actual.max() + 1

    # Identity line
    fig.add_trace(go.Scatter(
        x=[lo, hi], y=[lo, hi],
        mode="lines",
        line=dict(color=C["stone"], dash="dash", width=1.2),
        name="Perfect prediction",
        showlegend=True,
    ))

    pairs = []
    if model in ("both", "baseline"):
        pairs.append(("baseline_pred", "Standard Days Baseline", C["rose"]))
    if model in ("both", "bayesian"):
        pairs.append(("bayesian_pred", "Bayesian Luteal Model", C["sage"]))

    for pred_col, name, color in pairs:
        pred = results_df[pred_col]
        mae  = (pred - actual).abs().mean()
        fig.add_trace(go.Scatter(
            x=actual, y=pred,
            mode="markers",
            name=f"{name} (MAE {mae:.2f}d)",
            marker=dict(color=color, size=6, opacity=0.5, line=dict(width=0)),
        ))

    fig.update_layout(
        paper_bgcolor=C["white"],
        plot_bgcolor=C["ivory"],
        font_family=FONT_BODY,
        font_color=C["ink"],
        xaxis=dict(title="Actual Peak Day", gridcolor=C["blush"], range=[lo, hi]),
        yaxis=dict(title="Predicted Peak Day", gridcolor=C["blush"], range=[lo, hi]),
        margin=dict(l=20, r=20, t=20, b=20),
        height=380,
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    return fig


def plotly_cycle_hist() -> go.Figure:
    """Cycle length histogram."""
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=df["cycle_length"].dropna(),
        xbins=dict(start=14.5, end=50.5, size=1),
        marker_color=C["rose"],
        marker_line_color=C["white"],
        marker_line_width=0.5,
        opacity=0.8,
        name="Cycle length",
    ))
    mean_cl = df["cycle_length"].mean()
    fig.add_vline(
        x=mean_cl,
        line_dash="dash",
        line_color=C["stone"],
        annotation_text=f"Mean {mean_cl:.1f}d",
        annotation_font_color=C["stone"],
        annotation_font_size=11,
    )
    fig.update_layout(
        paper_bgcolor=C["white"],
        plot_bgcolor=C["ivory"],
        font_family=FONT_BODY,
        font_color=C["ink"],
        xaxis=dict(title="Cycle Length (days)", gridcolor=C["blush"]),
        yaxis=dict(title="Number of Cycles", gridcolor=C["blush"]),
        margin=dict(l=20, r=20, t=20, b=20),
        height=320,
        showlegend=False,
    )
    return fig


def plotly_phase_hist() -> go.Figure:
    """Follicular vs luteal phase length overlay histogram."""
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=df["follicular_length"].dropna(),
        xbins=dict(start=2.5, end=38.5, size=1),
        marker_color=C["rose"],
        marker_line_color=C["white"],
        marker_line_width=0.5,
        opacity=0.65,
        name=f"Follicular (SD {df['follicular_length'].std():.1f}d)",
    ))
    fig.add_trace(go.Histogram(
        x=df["luteal_length"].dropna(),
        xbins=dict(start=2.5, end=38.5, size=1),
        marker_color=C["sage"],
        marker_line_color=C["white"],
        marker_line_width=0.5,
        opacity=0.65,
        name=f"Luteal (SD {df['luteal_length'].std():.1f}d)",
    ))
    fig.update_layout(
        barmode="overlay",
        paper_bgcolor=C["white"],
        plot_bgcolor=C["ivory"],
        font_family=FONT_BODY,
        font_color=C["ink"],
        xaxis=dict(title="Phase Length (days)", gridcolor=C["blush"]),
        yaxis=dict(title="Number of Cycles", gridcolor=C["blush"]),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=20, r=20, t=20, b=20),
        height=320,
    )
    return fig


# ---- Layout components ------------------------------------------------

def stat_card(number: str, label: str) -> html.Div:
    return html.Div(className="stat-card", children=[
        html.Div(number, className="stat-number"),
        html.Div(label,  className="stat-label"),
    ])


def section_heading(title: str, sub: str) -> html.Div:
    return html.Div([
        html.H2(title, className="section-heading"),
        html.P(sub, className="section-sub"),
    ])


def pill(text: str, sage: bool = False) -> html.Span:
    cls = "metric-pill-sage" if sage else "metric-pill"
    return html.Span(text, className=cls)


# ---- App init ---------------------------------------------------------
app = Dash(
    __name__,
    title="Cycle Insight  |  NFP Prediction",
    meta_tags=[
        {"name": "viewport", "content": "width=device-width, initial-scale=1"},
        {"name": "description", "content": "Menstrual cycle ovulation prediction using the Marquette NFP dataset and Bayesian statistical modelling."},
    ],
)
server = app.server  # required for Gunicorn / Render

# ---- Layout -----------------------------------------------------------
app.layout = html.Div(style={"fontFamily": FONT_BODY}, children=[

    # Hero
    html.Div(className="hero", children=[
        html.Div([
            html.Div("Fehring et al. · Marquette NFP Dataset · 2012", className="hero-badge"),
            html.H1("Cycle Insight", className="hero-title mt-sm"),
            html.P(
                "A validated ovulation prediction model grounded in real clinical data. "
                "The Bayesian luteal method anchors predictions backward from next menses, "
                "exploiting the stability of the luteal phase to outperform the Standard Days calendar rule.",
                className="hero-subtitle mt-sm",
            ),
            html.Div(
                style={"display": "flex", "gap": "10px", "flexWrap": "wrap", "marginTop": "18px"},
                children=[
                    pill("28.3% MAE improvement"),
                    pill("p < 0.0001", sage=True),
                    pill("Effect size r = 0.41", sage=True),
                ],
            ),
        ]),
    ]),

    # Stat cards row
    html.Div(className="stats-row", children=[
        stat_card(f"{metrics['n_train_cycles']:,}", "Training Cycles"),
        stat_card(str(metrics["n_train_subjects"]), "Training Subjects"),
        stat_card(str(metrics["n_test_cycles"]),    "Test Cycles"),
        stat_card(str(metrics["n_test_subjects"]),  "Test Subjects"),
        stat_card(f"{df['cycle_length'].mean():.1f}d", "Mean Cycle"),
        stat_card(f"{df['luteal_length'].std():.1f}d", "Luteal SD"),
    ]),

    html.Div(className="divider"),

    # Results section
    html.Div(className="content-section", children=[
        section_heading(
            "Validation Results",
            "Test set performance on held-out subjects. Error is absolute deviation from the recorded peak day.",
        ),
        html.Div(
            style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(220px, 1fr))", "gap": "16px"},
            children=[
                html.Div(className="plot-card", children=[
                    html.Div("Standard Days Baseline", style={"fontFamily": FONT_DISPLAY, "fontSize": "1.1rem", "color": C["rose_deep"], "marginBottom": "12px"}),
                    html.Div([html.Span("MAE  ", style={"color": C["stone"], "fontSize": "0.85rem"}), html.Span(f"{metrics['baseline_mae']:.3f} days", style={"fontWeight": "500"})]),
                    html.Div([html.Span("RMSE ", style={"color": C["stone"], "fontSize": "0.85rem"}), html.Span(f"{metrics['baseline_rmse']:.3f} days", style={"fontWeight": "500"})]),
                    html.Div([html.Span("Med  ", style={"color": C["stone"], "fontSize": "0.85rem"}), html.Span(f"{metrics['baseline_median']:.1f} days", style={"fontWeight": "500"})]),
                ]),
                html.Div(className="plot-card", style={"borderColor": C["sage"]}, children=[
                    html.Div("Bayesian Luteal Model", style={"fontFamily": FONT_DISPLAY, "fontSize": "1.1rem", "color": "#4a8a42", "marginBottom": "12px"}),
                    html.Div([html.Span("MAE  ", style={"color": C["stone"], "fontSize": "0.85rem"}), html.Span(f"{metrics['bayesian_mae']:.3f} days", style={"fontWeight": "600", "color": "#4a8a42"})]),
                    html.Div([html.Span("RMSE ", style={"color": C["stone"], "fontSize": "0.85rem"}), html.Span(f"{metrics['bayesian_rmse']:.3f} days", style={"fontWeight": "500"})]),
                    html.Div([html.Span("Med  ", style={"color": C["stone"], "fontSize": "0.85rem"}), html.Span(f"{metrics['bayesian_median']:.1f} days", style={"fontWeight": "500"})]),
                ]),
                html.Div(className="plot-card", style={"borderColor": C["blush"], "background": C["rose_light"]}, children=[
                    html.Div("Wilcoxon Signed Rank", style={"fontFamily": FONT_DISPLAY, "fontSize": "1.1rem", "color": C["rose_deep"], "marginBottom": "12px"}),
                    html.Div([html.Span("W       ", style={"color": C["stone"], "fontSize": "0.85rem"}), html.Span(f"{wilcoxon['W']:.0f}", style={"fontWeight": "500"})]),
                    html.Div([html.Span("p value ", style={"color": C["stone"], "fontSize": "0.85rem"}), html.Span("< 0.0001", style={"fontWeight": "600", "color": C["rose_deep"]})]),
                    html.Div([html.Span("r       ", style={"color": C["stone"], "fontSize": "0.85rem"}), html.Span(f"{wilcoxon['effect_r']:.3f}", style={"fontWeight": "500"})]),
                ]),
            ],
        ),
    ]),

    html.Div(className="divider"),

    # ---- Live API prediction demo ------------------------------------
    html.Div(className="content-section", id="try-it", children=[
        section_heading(
            "Try It Live",
            "Enter your current cycle length and past luteal phase lengths to get a personalised prediction from the API.",
        ),
        html.Div(
            style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(260px, 1fr))", "gap": "20px", "marginBottom": "20px"},
            children=[
                html.Div([
                    html.Label(
                        "Current cycle length (days, 21 to 35)",
                        style={"fontSize": "0.82rem", "color": C["stone"], "fontWeight": "500", "display": "block", "marginBottom": "8px"},
                    ),
                    dcc.Slider(
                        id="demo-cycle-length",
                        min=21, max=35, step=1, value=28,
                        marks={v: str(v) for v in range(21, 36, 2)},
                        tooltip={"placement": "bottom", "always_visible": True},
                    ),
                ]),
                html.Div([
                    html.Label(
                        "Past luteal lengths, comma separated (e.g. 12, 13, 12)",
                        style={"fontSize": "0.82rem", "color": C["stone"], "fontWeight": "500", "display": "block", "marginBottom": "8px"},
                    ),
                    dcc.Input(
                        id="demo-luteal-history",
                        type="text",
                        placeholder="12, 13, 12.5",
                        debounce=False,
                        style={
                            "width": "100%",
                            "padding": "10px 14px",
                            "border": f"1.5px solid {C['blush']}",
                            "borderRadius": "8px",
                            "fontFamily": FONT_BODY,
                            "fontSize": "0.9rem",
                            "color": C["ink"],
                            "background": C["white"],
                            "outline": "none",
                        },
                    ),
                ]),
            ],
        ),
        html.Button(
            "Get Prediction",
            id="demo-predict-btn",
            n_clicks=0,
            style={
                "background": f"linear-gradient(135deg, {C['rose']}, {C['rose_deep']})",
                "color": C["white"],
                "border": "none",
                "borderRadius": "999px",
                "padding": "12px 32px",
                "fontSize": "0.9rem",
                "fontFamily": FONT_BODY,
                "fontWeight": "500",
                "cursor": "pointer",
                "letterSpacing": "0.3px",
                "marginBottom": "24px",
            },
        ),
        html.Div(id="demo-prediction-output"),
    ]),

    html.Div(className="divider"),

    # ---- Static validation plots (methodology section, unchanged) ----
    html.Div(className="content-section", children=[
        section_heading(
            "Explore the Predictions",
            "Toggle between models to compare how closely predictions track the actual peak day.",
        ),
        html.Div(className="control-row", children=[
            html.Div([
                html.Label("Show model", style={"fontSize": "0.82rem", "color": C["stone"], "fontWeight": "500", "marginBottom": "6px", "display": "block"}),
                dcc.RadioItems(
                    id="model-toggle",
                    options=[
                        {"label": " Both",     "value": "both"},
                        {"label": " Baseline", "value": "baseline"},
                        {"label": " Bayesian", "value": "bayesian"},
                    ],
                    value="both",
                    inline=True,
                    inputStyle={"marginRight": "4px"},
                    style={"fontSize": "0.9rem", "color": C["ink"], "gap": "16px", "display": "flex"},
                ),
            ]),
        ]),
        html.Div(className="plot-card", children=[
            dcc.Graph(id="scatter-plot", figure=plotly_scatter(), config={"displayModeBar": False}),
            html.P("Predicted vs actual peak day. Points closer to the dashed line indicate more accurate predictions.", className="plot-caption"),
        ]),

        html.Div(className="mt-md plot-card", children=[
            dcc.Graph(id="violin-plot", figure=plotly_error_violin(), config={"displayModeBar": False}),
            html.P("Distribution of absolute prediction errors. Narrower, lower distributions are better.", className="plot-caption"),
        ]),
    ]),

    html.Div(className="divider"),

    # Cycle variability section
    html.Div(className="content-section", children=[
        section_heading(
            "Why Backward Anchoring Works",
            "The luteal phase (gold) is far less variable than the follicular phase (rose), making it the better anchor for prediction.",
        ),
        html.Div(
            style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(300px, 1fr))", "gap": "20px"},
            children=[
                html.Div(className="plot-card", children=[
                    dcc.Graph(figure=plotly_cycle_hist(), config={"displayModeBar": False}),
                    html.P("Overall cycle length distribution across all 1,499 clean cycles.", className="plot-caption"),
                ]),
                html.Div(className="plot-card", children=[
                    dcc.Graph(figure=plotly_phase_hist(), config={"displayModeBar": False}),
                    html.P(
                        f"Follicular SD = {df['follicular_length'].std():.1f}d vs luteal SD = {df['luteal_length'].std():.1f}d. "
                        "Luteal stability directly justifies the Bayesian backward anchoring approach.",
                        className="plot-caption",
                    ),
                ]),
            ],
        ),
    ]),

    html.Div(className="divider"),

    # Method explainer
    html.Div(className="content-section", children=[
        section_heading(
            "The Clinical Insight",
            "Two sentences on why cycle phase prediction connects to wearable health.",
        ),
        html.Div(
            style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(260px, 1fr))", "gap": "16px"},
            children=[
                html.Div(className="plot-card", children=[
                    html.H3("Standard Days Method", style={"fontFamily": FONT_DISPLAY, "color": C["rose_deep"], "fontSize": "1.1rem", "marginBottom": "10px"}),
                    html.P(
                        "Predicts ovulation as cycle length minus a fixed 14-day luteal constant. "
                        "Simple and clinically validated, but treats the highly variable follicular phase as fixed.",
                        style={"fontSize": "0.9rem", "color": C["stone"]},
                    ),
                ]),
                html.Div(className="plot-card", children=[
                    html.H3("Bayesian Luteal Model", style={"fontFamily": FONT_DISPLAY, "color": "#4a8a42", "fontSize": "1.1rem", "marginBottom": "10px"}),
                    html.P(
                        "Builds a personal posterior estimate of each subject's luteal phase length from their own prior cycles. "
                        "As more cycles accumulate, the posterior converges toward the true individual mean, yielding more precise predictions.",
                        style={"fontSize": "0.9rem", "color": C["stone"]},
                    ),
                ]),
                html.Div(className="plot-card", children=[
                    html.H3("Wearable Physiology", style={"fontFamily": FONT_DISPLAY, "color": C["rose_deep"], "fontSize": "1.1rem", "marginBottom": "10px"}),
                    html.P(
                        "Resting heart rate rises 1 to 3 bpm in the luteal phase, HRV decreases, and basal temperature "
                        "elevates after ovulation. Accurate phase prediction lets wearable algorithms personalise "
                        "HRV and recovery baselines per cycle phase rather than treating all days as equivalent.",
                        style={"fontSize": "0.9rem", "color": C["stone"]},
                    ),
                ]),
            ],
        ),
    ]),

    # Footer
    html.Div(className="footer", children=[
        html.P(
            "Data: Fehring, R. J. (2012). Menstrual Cycle Data. Marquette University. Dataset 7.",
            className="footer-text",
        ),
        html.A(
            "epublications.marquette.edu/data_nfp/7",
            href="https://epublications.marquette.edu/data_nfp/7",
            target="_blank",
            className="footer-link",
        ),
    ]),
])

# ---- Callbacks --------------------------------------------------------

@callback(
    Output("scatter-plot", "figure"),
    Input("model-toggle", "value"),
)
def update_scatter(model: str) -> go.Figure:
    return plotly_scatter(model)


@callback(
    Output("demo-prediction-output", "children"),
    Input("demo-predict-btn", "n_clicks"),
    State("demo-cycle-length", "value"),
    State("demo-luteal-history", "value"),
    prevent_initial_call=True,
)
def live_predict(n_clicks: int, cycle_length: int, luteal_str: str):
    """
    Call the FastAPI /predict endpoint and render the result.

    The API URL is read from the NFP_API_URL environment variable so it
    can be overridden in production without changing source code.
    """
    if not luteal_str or not luteal_str.strip():
        return html.P(
            "Please enter at least one past luteal length.",
            style={"color": C["rose_deep"], "fontSize": "0.9rem"},
        )

    try:
        past_luteal = [
            float(x.strip())
            for x in luteal_str.split(",")
            if x.strip()
        ]
    except ValueError:
        return html.P(
            "Could not parse luteal lengths. Please enter numbers separated by commas.",
            style={"color": C["rose_deep"], "fontSize": "0.9rem"},
        )

    api_url = os.environ.get("NFP_API_URL", "http://localhost:8000")
    payload  = {
        "current_cycle_length": int(cycle_length),
        "past_luteal_lengths":  past_luteal,
    }

    try:
        resp = http_requests.post(
            f"{api_url}/predict",
            json=payload,
            timeout=6,
        )
    except http_requests.exceptions.ConnectionError:
        return html.P(
            f"API is not reachable at {api_url}. "
            "Start it with: uvicorn src.api:app --port 8000",
            style={"color": C["stone"], "fontSize": "0.88rem", "fontStyle": "italic"},
        )
    except http_requests.exceptions.Timeout:
        return html.P(
            "API request timed out. Please try again.",
            style={"color": C["stone"], "fontSize": "0.88rem"},
        )

    if resp.status_code == 422:
        detail = resp.json().get("detail", [])
        msgs   = "; ".join(d.get("msg", "") for d in detail) if isinstance(detail, list) else str(detail)
        return html.P(
            f"Validation error: {msgs}",
            style={"color": C["rose_deep"], "fontSize": "0.88rem"},
        )

    if resp.status_code != 200:
        return html.P(
            f"API returned status {resp.status_code}.",
            style={"color": C["rose_deep"], "fontSize": "0.88rem"},
        )

    data = resp.json()
    ci   = data["confidence_interval_95"]

    return html.Div(
        className="plot-card",
        style={"borderColor": C["rose"], "background": C["rose_light"]},
        children=[
            html.Div(
                style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(160px, 1fr))", "gap": "16px"},
                children=[
                    html.Div([
                        html.Div("Predicted Peak Day", style={"fontSize": "0.75rem", "color": C["stone"], "textTransform": "uppercase", "letterSpacing": "0.5px", "marginBottom": "4px"}),
                        html.Div(f"Day {data['bayesian_estimate']:.1f}", style={"fontFamily": FONT_DISPLAY, "fontSize": "1.8rem", "color": C["rose_deep"], "lineHeight": "1"}),
                        html.Div(f"95% CI  {ci['lower']:.1f} to {ci['upper']:.1f}", style={"fontSize": "0.78rem", "color": C["stone"], "marginTop": "4px"}),
                    ]),
                    html.Div([
                        html.Div("Baseline Estimate", style={"fontSize": "0.75rem", "color": C["stone"], "textTransform": "uppercase", "letterSpacing": "0.5px", "marginBottom": "4px"}),
                        html.Div(f"Day {data['baseline_estimate']:.1f}", style={"fontFamily": FONT_DISPLAY, "fontSize": "1.8rem", "color": C["stone"], "lineHeight": "1"}),
                        html.Div("Standard Days Method", style={"fontSize": "0.78rem", "color": C["stone"], "marginTop": "4px"}),
                    ]),
                    html.Div([
                        html.Div("Luteal Posterior", style={"fontSize": "0.75rem", "color": C["stone"], "textTransform": "uppercase", "letterSpacing": "0.5px", "marginBottom": "4px"}),
                        html.Div(f"{data['posterior_luteal_mean']:.1f} days", style={"fontFamily": FONT_DISPLAY, "fontSize": "1.8rem", "color": "#4a8a42", "lineHeight": "1"}),
                        html.Div(f"SD {data['posterior_luteal_sigma']:.2f}d  |  {data['cycles_of_history']} cycles used", style={"fontSize": "0.78rem", "color": C["stone"], "marginTop": "4px"}),
                    ]),
                ],
            ),
            html.P(data["note"], className="plot-caption mt-sm"),
        ],
    )


# ---- Entry point ------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=int(os.environ.get("PORT", 8050)))

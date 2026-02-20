# ==========================================================
# ✈️ Aircraft Predictive Maintenance Dashboard (Pro Edition)
# ==========================================================
import dash
from dash import dcc, html
from dash.dependencies import Input, Output
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
import datetime
import os   # <-- Added for portability

# -----------------------------
# MODEL SETTINGS
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # <-- Added
MODEL_PATH = os.path.join(BASE_DIR, "model.h5")        # <-- Modified

model = load_model(MODEL_PATH)

TIME_STEPS = 50
FEATURES = 21
sensor_names = [f"Sensor {i+1}" for i in range(FEATURES)]

# Dummy scaler (replace with saved one if available)
scaler = MinMaxScaler(feature_range=(0, 1))
scaler.fit(np.random.rand(100, FEATURES))

# Simulate live sensor data
def generate_live_data():
    return {name: np.random.uniform(0.1, 1.0) for name in sensor_names}

# -----------------------------
# Initialize Dash App
# -----------------------------
app = dash.Dash(__name__)
app.title = "Aircraft Predictive Maintenance System"

risk_history = []

app.layout = html.Div(
    style={"backgroundColor": "#0b132b", "color": "white", "fontFamily": "Segoe UI", "padding": "25px"},
    children=[
        html.H1("✈️ Aircraft Predictive Maintenance System",
                style={"textAlign": "center", "color": "#00aaff"}),

        html.Hr(style={"borderColor": "#00aaff"}),

        html.Div([
            html.Div([
                html.H3("🧭 Overall System Health", style={"color": "#00ffcc"}),
                html.H2(id="health-status", style={"color": "white"})
            ], style={"textAlign": "center"}),

            html.Div([
                html.H3("⚠️ Predicted Failure Risk", style={"color": "#00ffcc"}),
                dcc.Graph(id="risk-gauge", style={"height": "230px"})
            ], style={"textAlign": "center"}),

            html.Div([
                html.H3("⏱️ Estimated Time to Failure", style={"color": "#00ffcc"}),
                html.H2(id="ttf-display", style={"color": "white"})
            ], style={"textAlign": "center"})
        ], style={
            "display": "grid",
            "gridTemplateColumns": "1fr 1fr 1fr",
            "gap": "20px",
            "marginBottom": "30px"
        }),

        html.Div([
            html.Div([
                html.H3("📈 Failure Risk Trend (Last 50 Updates)", style={"color": "#00ffcc"}),
                dcc.Graph(id="risk-trend", style={"height": "350px"})
            ], style={"flex": "1", "marginRight": "20px"}),

            html.Div([
                html.H3("🔥 Top 5 Risky Sensors", style={"color": "#00ffcc"}),
                dcc.Graph(id="critical-sensors", style={"height": "350px"})
            ], style={"flex": "1"})
        ], style={"display": "flex"}),

        html.Div([
            html.H3("⚠️ System Alerts", style={"color": "#00ffcc", "marginBottom": "10px"}),
            html.Div(id="alert-panel",
                     style={"backgroundColor": "#1c2541", "padding": "15px", "borderRadius": "10px",
                            "boxShadow": "0 0 15px rgba(0,0,0,0.6)", "fontSize": "18px"})
        ], style={"marginTop": "30px"}),

        html.Div(id="last-update", style={"textAlign": "center", "marginTop": "15px", "color": "#00ffcc"}),

        dcc.Interval(id="interval-component", interval=4000, n_intervals=0)
    ]
)

@app.callback(
    [Output("health-status", "children"),
     Output("risk-gauge", "figure"),
     Output("ttf-display", "children"),
     Output("risk-trend", "figure"),
     Output("critical-sensors", "figure"),
     Output("alert-panel", "children"),
     Output("last-update", "children")],
    Input("interval-component", "n_intervals")
)
def update_dashboard(n):
    try:
        data = [generate_live_data() for _ in range(TIME_STEPS)]
        df = pd.DataFrame(data)
        scaled = scaler.transform(df.values)
        X_input = scaled.reshape((1, TIME_STEPS, FEATURES))

        risk = float(model.predict(X_input)[0][0])
        ttf = max(int((1 - risk) * 100), 0)

        risk_history.append(risk)
        if len(risk_history) > 50:
            risk_history.pop(0)

        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=risk * 100,
            title={"text": "Failure Risk (%)"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#00aaff"},
                "steps": [
                    {"range": [0, 40], "color": "#00cc66"},
                    {"range": [40, 70], "color": "#ffcc00"},
                    {"range": [70, 100], "color": "#ff4444"}
                ]
            }
        ))
        gauge.update_layout(paper_bgcolor="#0b132b", font={"color": "white"})

        trend_fig = go.Figure()
        trend_fig.add_trace(go.Scatter(
            y=[r * 100 for r in risk_history],
            mode="lines+markers",
            line=dict(color="#00aaff", width=3),
            marker=dict(size=6),
            name="Failure Risk (%)"
        ))
        trend_fig.update_layout(
            paper_bgcolor="#0b132b",
            plot_bgcolor="#1c2541",
            font=dict(color="white"),
            yaxis_title="Risk (%)",
            xaxis_title="Update #",
            yaxis=dict(range=[0, 100])
        )

        latest_values = df.iloc[-1]
        sensor_risks = latest_values.sort_values(ascending=False).head(5)
        sensor_fig = go.Figure(go.Bar(
            x=sensor_risks.values,
            y=sensor_risks.index,
            orientation='h',
            marker_color=['#ff4444' if v > 0.7 else '#ffcc00' for v in sensor_risks.values]
        ))
        sensor_fig.update_layout(
            paper_bgcolor="#0b132b",
            plot_bgcolor="#1c2541",
            font=dict(color="white"),
            xaxis_title="Sensor Value (normalized)",
            title="Most Risky Sensors"
        )

        if risk > 0.7:
            health = "❌ CRITICAL"
            alerts = [
                f"⚠️ Failure risk extremely high ({risk*100:.1f}%).",
                f"🛠️ Immediate maintenance required.",
                "🚨 Critical sensors: " + ", ".join(sensor_risks.index[:3])
            ]
        elif risk > 0.4:
            health = "🟠 MODERATE"
            alerts = [
                f"🟠 System showing moderate risk ({risk*100:.1f}%).",
                f"⚙️ Recommend inspection soon.",
                "📊 Watch sensors: " + ", ".join(sensor_risks.index[:3])
            ]
        else:
            health = "✅ STABLE"
            alerts = [
                f"✅ System stable ({risk*100:.1f}%).",
                f"⏱️ Estimated remaining cycles: {ttf}.",
                "📈 All sensors within normal range."
            ]

        alert_panel = html.Ul([html.Li(a) for a in alerts])
        last_update = f"Last Updated: {datetime.datetime.now().strftime('%H:%M:%S')}"

        return (
            health,
            gauge,
            f"{ttf} Cycles Remaining",
            trend_fig,
            sensor_fig,
            alert_panel,
            last_update
        )

    except Exception as e:
        return ("Error", go.Figure(), "N/A", go.Figure(), go.Figure(), f"Error: {str(e)}", "")

if __name__ == "__main__":
    app.run(debug=True)
import marimo

__generated_with = "0.17.8"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    IMPORTING LIBRARIES
    """)
    return


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import joblib

    bundle = joblib.load("taxi_fare_model.pkl")
    lr = bundle["model"]
    scaler = bundle["scaler"]
    mean_features_base = bundle["mean_features"] 

    distance_slider = mo.ui.slider(1, 60, step=1, value=10, label="Trip distance (km)")
    duration_slider = mo.ui.slider(1, 60, step=1, value=15, label="Trip duration (min)")
    hour_slider     = mo.ui.slider(0, 23, step=1, value=10, label="Call hour")
    surge_slider    = mo.ui.slider(0.0, 3.0, step=0.1, value=1.0, label="Surge rate (×)")

    distance_slider, duration_slider, hour_slider, surge_slider
    return (
        distance_slider,
        duration_slider,
        hour_slider,
        lr,
        mean_features_base,
        mo,
        pd,
        scaler,
        surge_slider,
    )


@app.cell
def _(
    distance_slider,
    duration_slider,
    hour_slider,
    lr,
    mean_features_base,
    mo,
    pd,
    scaler,
    surge_slider,
):
    mean_features = mean_features_base.copy()

    mean_features["trip_distance"]   = distance_slider.value
    mean_features["trip_duration_min"] = duration_slider.value
    mean_features["call_hour"]       = hour_slider.value
    mean_features["surge_rate"]      = surge_slider.value

    df_input = pd.DataFrame([mean_features])
    scaled   = scaler.transform(df_input)
    pred     = lr.predict(scaled)[0]

    mo.md(f"""
    ### Predicted price: ${pred:.2f}

    - Distance: {distance_slider.value} km
    - Duration: {duration_slider.value} min
    - Time: {hour_slider.value}:00
    - Surge: ×{surge_slider.value}
    """)
    return


if __name__ == "__main__":
    app.run()

# Flight Delay Predictor

Binary classification — predict whether a flight arrives **≥15 minutes late** using only information available **24 hours before departure**.

## Architecture

```
┌─────────────────┐   POST /predict   ┌──────────────────┐
│   React UI      │ ────────────────► │  FastAPI         │
│   (Port 3000)   │ ◄──────────────── │  (Port 8000)     │
└─────────────────┘   JSON response   └────────┬─────────┘
                                               │
                                      ┌────────▼─────────┐
                                      │  LightGBM Model  │
                                      │  + SHAP Values   │
                                      └──────────────────┘
```

## Features

| Feature Group | Features | Method |
|---|---|---|
| Schedule | Departure and arrival time, day of week, month | Plain numbers |
| Route | Distance, scheduled minutes | Typical values per route, from past flights |
| Airport traffic | Usual flights per hour at both airports | Average from past flights |
| Delay history | Airline, airports, route, aircraft, and combinations such as airport by hour and airline by route | Smoothed rates; out-of-fold in training |
| Calendar | Holiday proximity | Binary flag (±2 days of US holidays) |
| Weather (when a forecast covers the flight) | Wind, gusts, thunderstorms, rain, snow and low cloud at both airports, plus conditions across the airline's network | NOAA National Blend of Models |

The app and the training code build these through the same `FeaturePipeline`, so both see the same inputs.

**T-24h Rule (strict):** every feature is knowable 24 hours before departure. No post-departure information is used.

## Quick Start

### Option 1: Docker (recommended)

```bash
# Requires: Docker + Docker Compose + trained model artifacts in backend/artifacts/
docker-compose up --build

# Frontend: http://localhost:3000
# Backend API: http://localhost:8000
# API docs: http://localhost:8000/docs
```

### Option 2: Local development

**Backend:**
```bash
# Run from the project root: the saved pipeline needs the src/ package
pip install -r requirements.txt
ARTIFACTS_DIR=backend/artifacts uvicorn backend.app.main:app --reload --port 8000
```

**Frontend:**
```bash
cd frontend
npm install
VITE_API_URL=http://localhost:8000 npm run dev
```

**Tests:**
```bash
python -m pytest
(cd frontend && npm test)
```

### Option 3: Free hosting on Streamlit Community Cloud

`hosting/streamlit_app.py` shows the React page inside a Streamlit app and answers it with the backend's own functions, so no separate API server is needed. Run it from the project root:

```bash
pip install -r hosting/requirements.txt
streamlit run hosting/streamlit_app.py
```

To put it online, sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub, choose **Create app**, and set the main file path to `hosting/streamlit_app.py`. Under **Advanced settings**, pick Python 3.12. The app sleeps after 12 hours without visitors, and any visitor can wake it.

The built page is kept in `hosting/site` because Streamlit doesn't build it. After changing anything in `frontend/`, rebuild it and commit the result:

```bash
cd frontend && npm run build:streamlit
```

## Weather

There are two models. The **weather model** is used when a NOAA forecast covers the flight, which is up to about 3 days ahead. Otherwise, or if NOAA can't be reached, the **base model** uses flight history alone. The response says which one was used: `forecast` is `null` when weather wasn't included.

Training only uses forecasts issued at least 25 hours before departure, exactly as NOAA published them at the time. The live app uses the newest forecast, refreshed every 6 hours (a 30 MB download, about 3 seconds, kept in memory).

Forecasts: [NOAA National Blend of Models](https://registry.opendata.aws/noaa-nbm). This project is not affiliated with or endorsed by NOAA.

## Training Pipeline

### 1. Get data
Download BTS On-Time Performance data from:
https://www.transtats.bts.gov/DL_SelectFields.aspx?gnoyr_VQ=FGJ

Required fields: `FL_DATE`, `OP_CARRIER`, `ORIGIN`, `DEST`, `CRS_DEP_TIME`, `CRS_ARR_TIME`, `CRS_ELAPSED_TIME`, `ArrDelay`, `DepDelay`, `TAIL_NUM`, `DISTANCE`, `Year`, `Month`, `DayofMonth`, `DayOfWeek`

### 2. Get past weather forecasts

```bash
python -m src.weather.archive 2024 Dataset/weather_2024.parquet
```

This reads about 11 GB from NOAA's public archive and keeps about 18 MB. No account or key is needed. Without this file, only the base model is trained.

### 3. Train model

Put one CSV per month in `Dataset/extracted/` as `month_1.csv` to `month_12.csv`, then:

```bash
python run_training.py
```

This first trains on January to August, calibrates on September and October, and scores November and December once (the numbers to quote, in `reports/test_metrics.json`). It then trains the final model on all 12 months. That model's calibration and risk cut-offs come from held-out weeks across the year.

### 4. Evaluate

```python
from src.model.evaluate import evaluate_model
metrics = evaluate_model(model, X_test, y_test, output_dir=Path("reports/"))
print(f"PR-AUC: {metrics['pr_auc']:.4f}")
```

## Project Structure

```
flight-delay-predictor/
├── notebooks/
│   ├── 01_eda.ipynb                # Exploratory data analysis
│   ├── 02_feature_engineering.ipynb
│   ├── 03_training.ipynb
│   └── 04_evaluation.ipynb
├── src/
│   ├── data/
│   │   ├── loader.py               # BTS data loading + blacklist enforcement
│   │   └── splitter.py             # Temporal train/val/test split
│   ├── features/
│   │   ├── cyclic.py               # Sin/cos time encoding
│   │   ├── target_encoding.py      # K-Fold smoothed target encoding
│   │   ├── geospatial.py           # Haversine distance
│   │   ├── rates.py                # Smoothed delay rates
│   │   └── pipeline.py             # Full feature pipeline
│   ├── model/
│   │   ├── train.py                # LightGBM training
│   │   ├── evaluate.py             # PR-AUC, SHAP, calibration plots
│   │   └── optimize.py             # Optuna hyperparameter tuning
│   ├── weather/
│   │   ├── nbm.py                  # NOAA forecast download + parsing
│   │   ├── archive.py              # Past forecasts for training
│   │   ├── features.py             # Forecast → model features
│   │   ├── live.py                 # Newest forecast, kept in memory
│   │   ├── predictor.py            # Weather model used by both apps
│   │   └── airports.json           # Forecast station + time zone per airport
│   └── utils/
│       ├── leakage_check.py        # Feature audit
│       ├── calibration.py          # Score → probability, SHAP → points
│       └── risk.py                 # Probability → Low/Medium/High
├── backend/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── app/
│   │   ├── main.py                 # FastAPI routes
│   │   ├── model.py                # Model loading + inference
│   │   ├── features.py             # Online feature engineering
│   │   └── schemas.py              # Pydantic request/response models
│   └── artifacts/                  # Trained model + encoders (gitignored)
├── frontend/
│   ├── Dockerfile
│   ├── nginx.conf
│   └── src/
│       ├── App.jsx
│       ├── components/
│       │   ├── Shell.jsx           # Page layout, wide and narrow
│       │   ├── FlightForm.jsx      # With ComboField.jsx, Field.jsx
│       │   ├── RouteMap.jsx
│       │   ├── GaugeMeter.jsx
│       │   ├── ForecastPanel.jsx
│       │   ├── FactorsChart.jsx    # With AllFactors.jsx
│       │   └── DepartureTimes.jsx
│       └── utils/                  # api.js, search.js, flightCheck.js, factors.js
├── tests/                          # pytest suite
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## API Reference

### POST /predict

```json
// Request
{
  "airline": "F9",
  "origin": "MCO",
  "destination": "EWR",
  "scheduled_departure": "2027-07-10T20:30:00",
  "tail_number": null
}

// Response (factors shortened)
{
  "delay_probability": 0.4339,
  "prediction": 1,
  "risk_level": "High",
  "top_factors": [
    {"feature": "month",                   "impact": 0.0941},
    {"feature": "airline_hour_delay_rate", "impact": 0.0527}
  ],
  "threshold_used": 0.2013,
  "high_threshold": 0.3624,
  "model_used": "history",
  "forecast": null,
  "forecast_status": "too_far_ahead",
  "late_rate_for_risk": 0.421,
  "baseline": 0.1892,
  "all_factors": [{"feature": "month", "impact": 0.0941, "value": 7}],
  "past_record": {"level": "route", "late_rate": 0.2472, "flights": 6351},
  "route_seen": true
}
```

- `impact` is the change in delay probability: 0.0941 means +9.4 percentage points. `baseline` plus the impacts of `all_factors` is `delay_probability`. `value` is what the model was told.
- `forecast_status` is `included`, `too_far_ahead`, `not_covered` or `unavailable`.
- `late_rate_for_risk` is how often flights with this risk level were late in held-out weeks of 2024.
- `past_record` is how often such flights were late in 2024: this airline on this route, or the whole route (`route`), or the whole origin airport (`airport`) when there were fewer than 100 flights.

Unknown airlines and airports, equal airports and past departures are refused with status 422 and `{"error", "detail", "field"}`, where `field` names the input to correct.

**Risk levels** (cut-offs are set during training and saved in `params.json`):

| Level | With weather: probability | Share of flights | Actually late | Without weather: probability | Share of flights | Actually late |
|---|---|---|---|---|---|---|
| Low | below 22% | 65% | 13% | below 20% | 56% | 14% |
| Medium | 22%-40% | 25% | 29% | 20%-36% | 34% | 27% |
| High | above 40% | 10% | 51% | above 36% | 10% | 42% |

Shares and late rates are from held-out weeks of 2024.

### POST /departure-times

Takes the same request and answers for the same flight at other hours of its day. All rows use one model and one forecast. `delay_probability` is `null` where the other model would have to answer. Hours with fewer than 100 flights from the origin in 2024 are left out.

```json
{
  "model_used": "weather",
  "forecast_issued": "2026-12-23T00:00Z",
  "times": [
    {"time": "12:30", "is_original": true,  "delay_probability": 0.7365, "risk_level": "High"},
    {"time": "23:30", "is_original": false, "delay_probability": 0.3352, "risk_level": "Medium"}
  ]
}
```

### GET /health

Returns model status and version. Responds with 503 when the model is not loaded.

## Design Decisions

| Decision | Rationale |
|---|---|
| LightGBM over deep learning | Handles mixed types natively, trains fast, interpretable via SHAP |
| PR-AUC as primary metric | Flight delays are ~20% base rate — PR-AUC more informative than ROC-AUC on imbalanced data |
| Temporal split (no shuffle) | Simulates real deployment — model only ever sees future flights at inference |
| Out-of-fold delay rates | A flight's own result never reaches its own features |
| Calibrated probabilities | Raw scores were too high; a straight-line correction in log-odds fixes that and keeps SHAP values additive |
| Threshold selection | Maximises F1 on held-out flights |

## Performance

Trained on January to August 2024, tested once on November and December 2024 (1.16 million flights), without tail numbers:

| Metric | Original model | Base model | Weather model | Reference |
|---|---|---|---|---|
| PR-AUC | 0.232 | 0.248 | **0.336** | 0.179 for random guessing |
| ROC-AUC | 0.599 | 0.618 | **0.667** | 0.5 for random guessing |
| Brier score (lower is better) | 0.151 | 0.145 | **0.139** | 0.147 for always quoting the average |

In this test the weather model understated the risk on stormy days (`reports/calibration_curve.png`), because it was calibrated on a calm September and October. The shipped version is calibrated on weeks from the whole year.

The original model's figures were measured with tail numbers, which helped it slightly.
The shipped models are then retrained on all 12 months. All data is from 2024, so year-to-year changes are untested.

## License

MIT

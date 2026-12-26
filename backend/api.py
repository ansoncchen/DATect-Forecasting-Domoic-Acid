"""
DATect Web Application API
FastAPI backend providing forecasting, visualization, and analysis endpoints
"""

import logging
import os
from pathlib import Path
from datetime import datetime, date
from typing import Dict, List, Literal
from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel


from forecasting import ForecastEngine
import config
from backend import band, live
from backend.band import forecast_band
from forecasting.metrics import alert_parts
from forecasting.raw_data_forecaster import load_raw_da_measurements
from forecasting.tuned_config import get_eval_windows
from backend.visualizations import generate_time_series_comparison, generate_waterfall_plot
from backend import precomputed, track_record
from backend.records import clean_for_json  # noqa: F401 (re-exported)

# Configure logging
logger = logging.getLogger(__name__)

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if not os.path.isabs(config.FINAL_OUTPUT_PATH):
    config.FINAL_OUTPUT_PATH = os.path.join(project_root, config.FINAL_OUTPUT_PATH)


app = FastAPI(
    title="DATect API",
    description="Domoic Acid Forecasting System REST API",
    version="1.0.0"
)

# CORS middleware (configurable for production)
allowed_origins_env = os.getenv("ALLOWED_ORIGINS")
if allowed_origins_env:
    origins = [o.strip() for o in allowed_origins_env.split(",") if o.strip()]
else:
    # Local dev only — set ALLOWED_ORIGINS for production (comma-separated)
    origins = ["http://localhost:3000", "http://localhost:5173"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False if "*" in origins else True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Lazy singletons, so the server starts fast
forecast_engine = None
# Precomputed store (Delta), loaded at startup when DATECT_PRECOMPUTED_DIR is set
precomputed.load_from_env()

@lru_cache(maxsize=1)
def load_data_cached() -> pd.DataFrame:
    """Load final output data once per process for reuse."""
    return pd.read_parquet(config.FINAL_OUTPUT_PATH)

def get_data_copy() -> pd.DataFrame:
    """Return a safe copy of cached data for mutation."""
    return load_data_cached().copy()

def get_forecast_engine() -> ForecastEngine:
    global forecast_engine
    if forecast_engine is None:
        forecast_engine = ForecastEngine()
    return forecast_engine

def _single_forecast(site: str, forecast_date, task: str, model_type: str):
    """(generate_single_forecast output, model_version): from the precomputed store
    when it holds this request for the same code, config and data, from the daily update
    for a week after the committed dataset
    (DATECT_PRECOMPUTED_DIR), computed on demand otherwise (model_version None)."""
    later = live.forecast(site, forecast_date) if model_type == "ensemble" else None
    if later is not None:
        return later, "daily update"
    hit = precomputed.forecast(site, forecast_date, task, model_type)
    if hit is not None:
        return hit.result, hit.model_version
    result = get_forecast_engine().generate_single_forecast(
        config.FINAL_OUTPUT_PATH, forecast_date, site, task, model_type
    )
    return result, None

@lru_cache(maxsize=1)
def get_site_mapping() -> dict:
    """Get cached site name mapping for flexible API access"""
    data = load_data_cached()
    return {s.lower().replace(' ', '-'): s for s in data['site'].unique()}

def resolve_site(site: str) -> str:
    """Resolve site name to canonical form using cached mapping"""
    mapping = get_site_mapping()
    return mapping.get(site.lower(), site)


# The models a forecast request may name (the engine's SUPPORTED_MODELS minus its
# "xgb" alias); anything else is a 422 before the engine runs.
ForecastModel = Literal["ensemble", "xgboost", "rf", "naive", "linear"]


# Pydantic models
class ForecastRequest(BaseModel):
    date: date
    site: str
    task: Literal["regression"] = "regression"  # the only task; others are a 422
    model: ForecastModel = "ensemble"

class SiteInfo(BaseModel):
    sites: List[str]
    date_range: Dict[str, date]

@app.get("/health")
def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "timestamp": datetime.now().isoformat(),
            "precomputed": precomputed.status()}

@app.get("/api/sites", response_model=SiteInfo)
def get_sites():
    """Get available sites and date range from the dataset."""
    try:
        # Load data to get site information
        data = get_data_copy()
        data['date'] = pd.to_datetime(data['date'])
        
        sites = sorted(data['site'].unique().tolist())
        date_range = {
            "min": data['date'].min().date(),
            "max": _latest_forecast_week().date()
        }
        
        return SiteInfo(sites=sites, date_range=date_range)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load site information: {str(e)}")

@lru_cache(maxsize=1)
def _load_metrics_summary() -> dict:
    """Headline evaluation metrics, read from the committed results in results/.

    The dashboard shows these instead of hardcoding numbers that drift from the
    latest evaluation: the deterministic chronological holdout, overall and per
    site, and the reliability counts of every window.
    """
    import json

    window = get_eval_windows()
    start, end = window["holdout_start"], window["holdout_end"]
    tag = f"{start.replace('-', '')}_{end.replace('-', '')}"
    results = Path(project_root) / "results"
    chrono = json.loads(
        (results / "chronological" / f"chronological_regression_ensemble_{tag}.json").read_text()
    )

    reliability = {}
    for name in ("holdout", "validation", "recent"):
        sites = sorted(track_record.window_rows(name)["site"].unique())
        reliability[name] = {
            "summary": track_record.window_summary(name),
            "per_site": {site: track_record.window_summary(name, site) for site in sites},
        }

    return {
        "overall": chrono["overall"],
        "per_site": chrono["per_site"],
        "reliability": reliability,
        "source": {
            "chronological": f"results/chronological/chronological_regression_ensemble_{tag}.json",
            "band": track_record.BAND_PREDICTIONS_PATH,
        },
    }


EARLIEST_DATE, LATEST_DATE = pd.Timestamp("1900-01-01"), pd.Timestamp("2200-01-01")


def _request_date(day) -> pd.Timestamp:
    """A request's date as a Timestamp, or 422 outside the supported range. Pandas
    cannot represent dates far from the present, and nothing here is near them."""
    try:
        when = pd.Timestamp(day)
    except (ValueError, OverflowError) as e:
        raise HTTPException(status_code=422, detail=f"Date out of range: {day}") from e
    if not EARLIEST_DATE <= when <= LATEST_DATE:
        raise HTTPException(status_code=422, detail=f"Date out of range: {day}")
    return when


def _known_site(site: str) -> str:
    """Canonical site name, or 404 for a site DATect does not forecast."""
    resolved = resolve_site(site)
    if resolved not in config.SITES:
        raise HTTPException(status_code=404, detail=f"Unknown site: {site}")
    return resolved


@app.get("/api/track-record")
def get_track_record(window: track_record.Window = "holdout", site: str | None = None):
    """Chronological forecasts for a window with every summary computed here:
    overall (or one site's), per site, and the rows behind them."""
    site = _known_site(site) if site is not None else None
    start, end = track_record.window_bounds(window)
    rows = track_record.window_rows(window, site)
    per_site = {s: track_record.window_summary(window, s) for s in sorted(rows["site"].unique())}
    return clean_for_json({
        "window": {"name": window, "start": start, "end": end},
        "summary": track_record.window_summary(window, site),
        "per_site": per_site,
        "rows": track_record.records(rows),
    })


@app.get("/api/sites/{site}/history")
def get_site_history(site: str, since: date = date(2019, 1, 1), until: date | None = None):
    """Each real measurement at a site with the forecast made for it, its band and alert."""
    site = _known_site(site)
    _request_date(since)
    if until:
        _request_date(until)
    rows = track_record.site_history(site, since.isoformat(), until.isoformat() if until else None)
    return clean_for_json({"site": site, "rows": rows})


@app.get("/api/metrics/summary")
def get_metrics_summary():
    """Headline holdout metrics (overall, per site, reliability) from results/."""
    try:
        return clean_for_json(_load_metrics_summary())
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=f"Evaluation results not found: {e}") from e


@app.get("/api/live")
def get_live():
    """The coming week's forecasts and their score so far, from the daily update."""
    body = live.LATEST.get()
    if body is None:
        raise HTTPException(status_code=503, detail="The current forecasts could not be loaded.")
    return body


@app.get("/api/config")
def get_config():
    """Get current system configuration."""
    return {
        "spike_threshold": config.SPIKE_THRESHOLD,
        "regression_alert_threshold": config.SPIKE_REGRESSION_ALERT_THRESHOLD,
        "classifier_alert_cutoff": config.SPIKE_ALERT_PROB_THRESHOLD,
        "alert_levels": _alert_levels(),
        "band_level": band.chosen_variant()["coverage"],
        "category_bins": [0, *config.DA_CATEGORY_BINS[1:-1], None],
        "category_labels": CATEGORY_LABELS,
        "eval_windows": get_eval_windows(),
        "sites_north_to_south": _sites_north_to_south(),
        "newest_measurement_date": _raw_measurements()["date"].max().date().isoformat(),
        "latest_forecast_week": _latest_forecast_week().date().isoformat(),
    }


def _sites_north_to_south() -> list:
    return sorted(config.SITES, key=lambda site: -config.SITES[site][0])


def _latest_forecast_week() -> pd.Timestamp:
    """This week once the daily update was read, else the newest weekly row of the dataset."""
    later = live.weeks()
    return pd.Timestamp(later["latest_week"]) if later else pd.to_datetime(load_data_cached()["date"]).max()


def _alert_levels() -> list:
    """The dashboard's alert levels, each with the classifier score it starts from."""
    return [
        {"name": "Quiet", "cutoff": None},
        {"name": "Watch", "cutoff": config.SPIKE_ALERT_PROB_THRESHOLD},
        {"name": "Warning", "cutoff": config.ALERT_WARNING_PROB_CUTOFF},
    ]

# Data explorer charts
@app.get("/api/visualizations/comparison/{site}")
def get_time_series_comparison_single(site: str):
    """Generate time series comparison for a single site."""
    try:
        data = get_data_copy()
        actual_site = resolve_site(site)
        
        plot_data = generate_time_series_comparison(data, actual_site)
        return {"success": True, "plot": plot_data}  # plot_data is already in correct format
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate time series comparison: {str(e)}")

@app.get("/api/visualizations/waterfall")
def get_waterfall_plot():
    """Generate waterfall plot for all sites."""
    try:
        data = get_data_copy()
        plot_data = generate_waterfall_plot(data)
        return {"success": True, "plot": plot_data}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate waterfall plot: {str(e)}")


CATEGORY_LABELS = ['Low (<5)', 'Moderate (5–<20)', 'High (20–<40)', 'Extreme (≥40)']


@lru_cache(maxsize=1)
def _committed_measurements() -> pd.DataFrame:
    return load_raw_da_measurements()


def _raw_measurements() -> pd.DataFrame:
    """Real DA measurements, one row per site-day at the max: the committed ones
    (``load_raw_da_measurements``), then the daily update's."""
    committed = _committed_measurements()  # only these are cached: the daily update's change
    later = live.measurements()
    return pd.concat([committed, later], ignore_index=True) if len(later) else committed


def _recent_measurements(site: str, anchor_date, n: int = 6) -> list:
    """The last ``n`` real measurements at ``site`` dated on or before the anchor, oldest first."""
    m = _raw_measurements()
    seen = m[(m["site"] == site) & (m["date"] <= pd.Timestamp(anchor_date))].sort_values("date").tail(n)
    return [{"date": d.date().isoformat(), "value": float(v)} for d, v in zip(seen["date"], seen["da_raw"])]


def _no_forecast(site: str, forecast_date: pd.Timestamp, error: str, source: dict | None = None) -> dict:
    """A forecast that could not be made, in the same shape as one that was, with the
    measurements the forecast would have seen."""
    anchor = forecast_date - pd.Timedelta(days=config.FORECAST_HORIZON_DAYS)
    recent = _recent_measurements(site, anchor)
    return {
        "success": False, "forecast_date": forecast_date.strftime('%Y-%m-%d'), "site": site,
        "anchor_date": anchor.date().isoformat(), "error": error,
        "band": None, "band_reason": None, "band_p_exceed": None, "category_probabilities": None,
        "alert": None, "last_measurement": recent[-1] if recent else None,
        "recent_measurements": recent,
        **(source or {"source": "computed", "model_version": None}),
    }


def _forecast_payload(site: str, forecast_date: pd.Timestamp, model_type: str) -> dict:
    """One week's regression forecast with its conformal band, the alert's parts and
    the measurements the forecast could see (dashboard design, section 6)."""
    if forecast_date > _latest_forecast_week():
        return _no_forecast(site, forecast_date, f"No forecast: {forecast_date.date().isoformat()} is past the "
                            f"newest data ({_latest_forecast_week().date().isoformat()})")
    anchor = forecast_date - pd.Timedelta(days=config.FORECAST_HORIZON_DAYS)
    known = _recent_measurements(site, anchor, 1)
    if known and (anchor - pd.Timestamp(known[0]["date"])).days > config.MAX_RESULT_AGE_DAYS:
        return _no_forecast(site, forecast_date, f"No recent result, so no forecast: the last one before "
                            f"{anchor.date().isoformat()} is more than {config.MAX_RESULT_AGE_DAYS} days old")
    result, version = _single_forecast(site, forecast_date, "regression", model_type)
    source = {"source": "precomputed" if version is not None else "computed", "model_version": version}
    if result is None or "predicted_da" not in result:
        why = "too little training data" if known else "no measurement at this site"
        error = f"No forecast: {why} before {anchor.date().isoformat()}"
        return _no_forecast(site, forecast_date, error, source)

    predicted = float(result["predicted_da"])
    anchor = pd.Timestamp(result["anchor_date"])
    recent = _recent_measurements(site, anchor)
    last = recent[-1] if recent else None
    if model_type == "ensemble":
        band_info = forecast_band(predicted, anchor)
        band_reason = None if band_info is not None else "fewer than 30 earlier forecast errors"
    else:
        band_info, band_reason = None, "calibrated for the ensemble only"
    alert = alert_parts(
        result.get("spike_probability"), float(result.get("ensemble_prediction", predicted)),
        last["value"] if last else None,
        prob_cutoff=config.SPIKE_ALERT_PROB_THRESHOLD,
        regression_cutoff=config.SPIKE_REGRESSION_ALERT_THRESHOLD,
        warning_cutoff=config.ALERT_WARNING_PROB_CUTOFF, threshold=config.SPIKE_THRESHOLD,
    )

    return {
        "success": True,
        "forecast_date": forecast_date.strftime('%Y-%m-%d'),
        "site": site,
        "anchor_date": anchor.date().isoformat(),
        "regression": result,
        "band": band_info,
        "band_reason": band_reason,
        "band_p_exceed": band_info["p_exceed"] if band_info else None,
        "category_probabilities": band_info["category_probabilities"] if band_info else None,
        "alert": alert,
        "last_measurement": last,
        "recent_measurements": recent,
        **source,
    }


@app.post("/api/forecast/enhanced")
def generate_enhanced_forecast(request: ForecastRequest):
    """The dashboard's forecast: regression only (categories come from the band)."""
    try:
        site = resolve_site(request.site)
        return clean_for_json(_forecast_payload(site, _request_date(request.date), request.model))
    except HTTPException:
        raise
    except Exception as e:
        return {"success": False, "forecast_date": str(request.date), "site": request.site, "error": str(e)}


@app.get("/api/forecast/all")
def get_all_sites_forecast(
    date: date | None = None,
    model: ForecastModel = "ensemble",
):
    """One week's forecast for every site, north to south (default: the latest week).
    A site whose forecast fails is reported with its error; the others still show."""
    day = _request_date(date) if date is not None else _latest_forecast_week()
    sites = []
    for site in _sites_north_to_south():
        try:
            payload = _forecast_payload(site, day, model)
        except Exception as e:
            logger.warning("Forecast for %s on %s failed: %s", site, day.date(), e)
            payload = _no_forecast(site, day, f"Forecast failed: {e}")
        ok = payload["success"]
        sites.append({
            "site": site,
            "anchor_date": payload.get("anchor_date"),
            "predicted_da": payload["regression"]["predicted_da"] if ok else None,
            "band": payload.get("band"),
            "alert": payload.get("alert"),
            "last_measurement": payload.get("last_measurement"),
            "source": payload["source"],
            "error": payload.get("error"),
        })
    return clean_for_json({"date": day.date().isoformat(), "sites": sites})


# Serve built frontend if present (single-origin deploy)
try:
    frontend_dist = os.path.join(project_root, "frontend", "dist")
    if os.path.isdir(frontend_dist):
        logging.info("Frontend dist found, mounting static files")
        app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="static")
    else:
        logging.warning(f"Frontend dist not found at: {frontend_dist}")
except Exception as e:
    logging.error(f"Error setting up static files: {e}")
    pass

def run_server(host: str = "0.0.0.0", port: int = None, use_granian: bool = None):
    """
    Run the API server with the best available ASGI server.
    
    Priority: Granian (fastest) > Uvicorn (standard)
    
    Args:
        host: Host to bind to
        port: Port to bind to (default: PORT env var or 8000)
        use_granian: Force Granian (True) or Uvicorn (False), auto-detect if None
    """
    if port is None:
        port = int(os.getenv("PORT", "8000"))
    
    # Auto-detect best server
    if use_granian is None:
        use_granian = os.getenv("DATECT_USE_GRANIAN", "1").lower() in ("1", "true", "yes")
    
    if use_granian:
        try:
            from granian import Granian
            from granian.constants import Interfaces
            
            logging.info(f"Starting Granian server (Rust-based, 20-40% faster) on {host}:{port}")
            
            granian = Granian(
                "backend.api:app",
                address=host,
                port=port,
                interface=Interfaces.ASGI,
                workers=int(os.getenv("WORKERS", "1")),
            )
            granian.serve()
            return
            
        except ImportError:
            logging.warning("Granian not available, falling back to Uvicorn")
        except Exception as e:
            logging.warning(f"Granian failed to start: {e}, falling back to Uvicorn")
    
    # Fallback to Uvicorn
    import uvicorn
    logging.info(f"Starting Uvicorn server on {host}:{port}")
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run_server()

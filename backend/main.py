from contextlib import asynccontextmanager
from pathlib import Path
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from ml_utils import compute_features, fetch_stock_data, run_mpt_optimization

MODEL_PATH = Path(__file__).parent / "model.joblib"
artifact = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global artifact
    if MODEL_PATH.exists():
        artifact = joblib.load(MODEL_PATH)
        print(f"Loaded model from {MODEL_PATH} (trained on {artifact.get('trained_on')})")
    else:
        print("Warning: model.joblib not found in backend/. Run train_local.py first.")
    yield


app = FastAPI(
    title="FinSight AI — Investment Analysis API",
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class OptimizeRequest(BaseModel):
    tickers: list[str]
    risk_free_rate: float = 0.04
    risk_profile: str = "Moderate"
    investment_amount: float = 10000.0


@app.get("/api/health")
def health_check():
    return {"status": "ok", "model_loaded": artifact is not None}


@app.get("/api/predict/{ticker}")
def predict_stock(
    ticker: str,
    risk_profile: str = Query(default="Moderate", description="KYC Risk Profile: Conservative, Moderate, Aggressive"),
):
    if artifact is None:
        raise HTTPException(
            status_code=503,
            detail="ML model is not loaded. Run train_local.py inside backend/ and restart.",
        )

    try:
        symbol = ticker.strip().upper()
        raw_df = fetch_stock_data(symbol, period="6mo")
        feat_df = compute_features(raw_df)
        if feat_df.empty:
            raise ValueError("Insufficient historical rows to compute technical indicators.")

        features = artifact["features"]
        model = artifact["model"]
        latest_row = feat_df[features].iloc[[-1]]

        prob_up = float(model.predict_proba(latest_row)[0][1])
        if prob_up >= 0.55:
            signal = "BUY"
        elif prob_up <= 0.45:
            signal = "SELL"
        else:
            signal = "HOLD"

        recent = raw_df.tail(60)
        history = [
            {"date": idx.strftime("%Y-%m-%d"), "close": round(float(val), 2)}
            for idx, val in recent["Close"].items()
        ]

        latest_close = round(float(raw_df["Close"].iloc[-1]), 2)
        prev_close = float(raw_df["Close"].iloc[-2]) if len(raw_df) > 1 else latest_close
        daily_change_pct = round(((latest_close - prev_close) / prev_close) * 100, 2)

        rsi_val = round(float(feat_df["RSI_14"].iloc[-1]), 2)
        vol_10d_pct = round(float(feat_df["Volatility_10d"].iloc[-1]) * 100, 2)
        sma_5_ratio = round(float(feat_df["SMA_5_Ratio"].iloc[-1]), 4)
        sma_20_ratio = round(float(feat_df["SMA_20_Ratio"].iloc[-1]), 4)
        ann_vol_pct = round(float(raw_df["Close"].pct_change().dropna().std() * np.sqrt(252) * 100), 2)

        # Explainable AI (XAI) human-readable signal drivers
        xai_drivers = []
        if rsi_val >= 70:
            xai_drivers.append({"label": f"RSI {rsi_val} (Overbought)", "tone": "bearish"})
        elif rsi_val <= 30:
            xai_drivers.append({"label": f"RSI {rsi_val} (Oversold)", "tone": "bullish"})
        else:
            xai_drivers.append({"label": f"RSI {rsi_val} (Neutral)", "tone": "neutral"})

        sma20_diff = (sma_20_ratio - 1.0) * 100
        if sma_20_ratio >= 1.01:
            xai_drivers.append({"label": f"Price +{sma20_diff:.1f}% above 20D SMA (Uptrend)", "tone": "bullish"})
        elif sma_20_ratio <= 0.99:
            xai_drivers.append({"label": f"Price {sma20_diff:.1f}% below 20D SMA (Downtrend)", "tone": "bearish"})
        else:
            xai_drivers.append({"label": "Price near 20D SMA (Consolidating)", "tone": "neutral"})

        if ann_vol_pct >= 35:
            xai_drivers.append({"label": f"Annualized Volatility {ann_vol_pct:.1f}% (High Risk)", "tone": "bearish"})
        elif ann_vol_pct <= 20:
            xai_drivers.append({"label": f"Annualized Volatility {ann_vol_pct:.1f}% (Low Risk)", "tone": "bullish"})
        else:
            xai_drivers.append({"label": f"Annualized Volatility {ann_vol_pct:.1f}% (Moderate)", "tone": "neutral"})

        # Internal Volatility Risk check based on Risk Profile
        profile = risk_profile.strip().capitalize()
        suitability_warning = None
        if profile == "Conservative" and ann_vol_pct >= 28.0:
            suitability_warning = (
                f"Volatility Risk Warning: {symbol} exhibits {ann_vol_pct:.1f}% annualized volatility, "
                f"which exceeds the internal risk threshold for a Conservative investor profile."
            )
        elif profile == "Moderate" and ann_vol_pct >= 50.0:
            suitability_warning = (
                f"Volatility Risk Warning: {symbol} exhibits elevated volatility ({ann_vol_pct:.1f}% annualized). "
                f"Consider limiting position size under a Moderate risk profile."
        )


        return {
            "ticker": symbol,
            "latest_price": latest_close,
            "daily_change_pct": daily_change_pct,
            "signal": signal,
            "prob_up_pct": round(prob_up * 100, 2),
            "annualized_volatility_pct": ann_vol_pct,
            "suitability_warning": suitability_warning,
            "xai_drivers": xai_drivers,
            "indicators": {
                "rsi_14": rsi_val,
                "volatility_10d_pct": vol_10d_pct,
                "sma_5_ratio": sma_5_ratio,
                "sma_20_ratio": sma_20_ratio,
            },
            "history": history,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/api/optimize")
def optimize_portfolio(req: OptimizeRequest):
    try:
        return run_mpt_optimization(
            tickers=req.tickers,
            risk_free_rate=req.risk_free_rate,
            risk_profile=req.risk_profile,
            investment_amount=req.investment_amount,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Optimization error: {str(e)}")

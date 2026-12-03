import numpy as np
import pandas as pd
import yfinance as yf


def fetch_stock_data(ticker: str, period: str = "6mo") -> pd.DataFrame:
    """Download historical OHLCV data for a given ticker via yfinance."""
    df = yf.download(ticker, period=period, auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(
            f"No market data found for ticker '{ticker}'. Verify symbol (e.g., AAPL, NVDA, 0700.HK)."
        )
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the 8 scale-invariant technical indicators used during training."""
    data = df.copy()

    data["Return_1d"] = data["Close"].pct_change()
    data["Return_5d"] = data["Close"].pct_change(5)
    data["Volatility_10d"] = data["Return_1d"].rolling(10).std()

    data["SMA_5_Ratio"] = data["Close"] / data["Close"].rolling(5).mean()
    data["SMA_20_Ratio"] = data["Close"] / data["Close"].rolling(20).mean()

    delta = data["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    data["RSI_14"] = 100 - (100 / (1 + rs))

    ema12 = data["Close"].ewm(span=12, adjust=False).mean()
    ema26 = data["Close"].ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    data["MACD_Diff_Norm"] = (macd - signal) / (data["Close"] + 1e-9)

    data["Vol_Change"] = (
        data["Volume"].pct_change().replace([np.inf, -np.inf], np.nan).clip(-3, 3)
    )
    return data.dropna()


def run_mpt_optimization(
    tickers: list[str],
    risk_free_rate: float = 0.04,
    num_portfolios: int = 3000,
    risk_profile: str = "Moderate",
    investment_amount: float = 10000.0,
) -> dict:
    """Run Monte Carlo simulation under Modern Portfolio Theory tailored to KYC risk profile."""
    clean_tickers = list(dict.fromkeys([t.strip().upper() for t in tickers if t.strip()]))
    if len(clean_tickers) < 2:
        raise ValueError("Portfolio optimization requires at least 2 distinct stock tickers.")

    raw = yf.download(clean_tickers, period="1y", auto_adjust=True, progress=False)
    if raw.empty:
        raise ValueError("Unable to download historical prices for the provided tickers.")

    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    prices = prices.dropna(axis=1, how="all").dropna()

    valid_tickers = list(prices.columns)
    if len(valid_tickers) < 2:
        raise ValueError("Fewer than 2 valid tickers have sufficient overlapping price history.")

    returns = prices.pct_change().dropna()
    mean_returns = returns.mean() * 252
    cov_matrix = returns.cov() * 252

    rng = np.random.default_rng(42)
    profile = risk_profile.strip().capitalize()
    if profile not in {"Conservative", "Moderate", "Aggressive"}:
        profile = "Moderate"

    best_score = -np.inf
    best_weights = None
    best_ret = 0.0
    best_vol = 0.0
    best_sharpe = 0.0

    for _ in range(num_portfolios):
        w = rng.random(len(valid_tickers))
        w /= w.sum()
        port_ret = float(np.dot(w, mean_returns))
        port_vol = float(np.sqrt(np.dot(w.T, np.dot(cov_matrix, w))))
        sharpe = (port_ret - risk_free_rate) / (port_vol + 1e-9)

        if profile == "Conservative":
            score = -port_vol  # Minimize Volatility
        elif profile == "Aggressive":
            score = port_ret - 0.15 * port_vol  # Return-Focused
        else:
            score = sharpe  # Maximize Sharpe Ratio

        if score > best_score:
            best_score = score
            best_weights = w
            best_ret = port_ret
            best_vol = port_vol
            best_sharpe = sharpe

    strategy_map = {
        "Conservative": "Minimum Volatility (Capital Preservation)",
        "Moderate": "Maximum Sharpe Ratio (Risk-Adjusted Optimal)",
        "Aggressive": "Return-Focused Frontier (Growth Oriented)",
    }

    capital = max(0.0, float(investment_amount))

    return {
        "tickers": valid_tickers,
        "risk_profile": profile,
        "strategy_label": strategy_map[profile],
        "investment_amount": round(capital, 2),
        "weights": [
            {
                "ticker": t,
                "weight_pct": round(float(w) * 100, 2),
                "allocation_usd": round(float(w) * capital, 2),
            }
            for t, w in zip(valid_tickers, best_weights)
        ],
        "expected_annual_return_pct": round(best_ret * 100, 2),
        "expected_annual_volatility_pct": round(best_vol * 100, 2),
        "sharpe_ratio": round(float(best_sharpe), 2),
    }

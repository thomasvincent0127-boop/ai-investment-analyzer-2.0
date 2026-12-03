"""
One-click local training & backtesting script.
Run this inside backend/ to:
1. Download live 5-year SPY market data via yfinance
2. Print real Logistic Regression vs. Random Forest metrics & backtest summary for your slides
3. Save confusion_matrix.png, feature_importance.png, and backtest_curve.png into ../charts/
4. Export a locally trained model.joblib into backend/
"""

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml_utils import compute_features

TICKER = "SPY"
FEATURES = [
    "Return_1d",
    "Return_5d",
    "Volatility_10d",
    "SMA_5_Ratio",
    "SMA_20_Ratio",
    "RSI_14",
    "MACD_Diff_Norm",
    "Vol_Change",
]


def calculate_performance_metrics(daily_returns: pd.Series):
    cum_growth = (1 + daily_returns).cumprod()
    total_return = cum_growth.iloc[-1] - 1
    annualized_return = cum_growth.iloc[-1] ** (252 / len(daily_returns)) - 1
    sharpe_ratio = (daily_returns.mean() / (daily_returns.std() + 1e-9)) * np.sqrt(252)
    max_drawdown = ((cum_growth - cum_growth.cummax()) / cum_growth.cummax()).min()
    return cum_growth, total_return, annualized_return, sharpe_ratio, max_drawdown


def main():
    print(f"Downloading 5-year historical data for {TICKER}...")
    df = yf.download(TICKER, period="5y", auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    print(f"Downloaded {len(df)} trading days ({df.index[0].date()} to {df.index[-1].date()})")

    data = compute_features(df)
    data["Next_Return"] = data["Close"].pct_change().shift(-1)
    data["Target"] = (data["Next_Return"] > 0).astype(int)
    data = data.dropna()

    split_idx = int(len(data) * 0.8)
    train_df = data.iloc[:split_idx]
    test_df = data.iloc[split_idx:].copy()

    X_train, y_train = train_df[FEATURES], train_df["Target"]
    X_test, y_test = test_df[FEATURES], test_df["Target"]

    print(f"Train set: {train_df.index[0].date()} to {train_df.index[-1].date()} ({len(train_df)} rows)")
    print(f"Test set : {test_df.index[0].date()} to {test_df.index[-1].date()} ({len(test_df)} rows)\n")

    lr_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    lr_pipeline.fit(X_train, y_train)
    lr_pred = lr_pipeline.predict(X_test)

    rf_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=200, max_depth=6, min_samples_leaf=10, random_state=42
        )),
    ])
    rf_pipeline.fit(X_train, y_train)
    rf_pred = rf_pipeline.predict(X_test)

    print("=== Model 1: Logistic Regression (Baseline) ===")
    print(f"Accuracy: {accuracy_score(y_test, lr_pred):.4f}")
    print(classification_report(y_test, lr_pred))

    print("=== Model 2: Random Forest Classifier ===")
    print(f"Accuracy: {accuracy_score(y_test, rf_pred):.4f}")
    print(classification_report(y_test, rf_pred))

    fig_dir = Path(__file__).parent.parent / "charts"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Chart 1: Confusion Matrices
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.heatmap(confusion_matrix(y_test, lr_pred), annot=True, fmt="d", cmap="Blues", ax=axes[0])
    axes[0].set_title("Logistic Regression Confusion Matrix")
    axes[0].set_xlabel("Predicted Label")
    axes[0].set_ylabel("Actual Label")

    sns.heatmap(confusion_matrix(y_test, rf_pred), annot=True, fmt="d", cmap="Greens", ax=axes[1])
    axes[1].set_title("Random Forest Confusion Matrix")
    axes[1].set_xlabel("Predicted Label")
    axes[1].set_ylabel("Actual Label")
    plt.tight_layout()
    plt.savefig(fig_dir / "confusion_matrix.png", dpi=150)
    plt.close()

    # Chart 2: Feature Importance
    importances = rf_pipeline.named_steps["clf"].feature_importances_
    feat_imp = pd.Series(importances, index=FEATURES).sort_values()
    plt.figure(figsize=(8, 4.5))
    feat_imp.plot(kind="barh", color="#1a73e8")
    plt.title("Random Forest Feature Importance")
    plt.xlabel("Importance Score")
    plt.ylabel("Technical Indicator")
    plt.tight_layout()
    plt.savefig(fig_dir / "feature_importance.png", dpi=150)
    plt.close()

    # Backtest
    test_df["RF_Pred"] = rf_pred
    test_df["Strategy_Return"] = test_df["RF_Pred"] * test_df["Next_Return"]
    bh_cum, bh_tot, bh_ann, bh_sharpe, bh_dd = calculate_performance_metrics(test_df["Next_Return"])
    st_cum, st_tot, st_ann, st_sharpe, st_dd = calculate_performance_metrics(test_df["Strategy_Return"])

    summary_table = pd.DataFrame({
        "Metric": ["Total Return", "Annualized Return", "Sharpe Ratio", "Max Drawdown"],
        "Buy & Hold (SPY)": [f"{bh_tot:.2%}", f"{bh_ann:.2%}", f"{bh_sharpe:.2f}", f"{bh_dd:.2%}"],
        "ML Strategy (RF)": [f"{st_tot:.2%}", f"{st_ann:.2%}", f"{st_sharpe:.2f}", f"{st_dd:.2%}"],
    })
    print("=== Out-of-Sample Backtest Summary ===")
    print(summary_table.to_string(index=False))

    # Chart 3: Backtest Curve
    plt.figure(figsize=(10, 5))
    plt.plot(bh_cum.index, bh_cum, label="Buy & Hold (SPY)", linestyle="--", color="gray")
    plt.plot(st_cum.index, st_cum, label="ML Strategy (Random Forest)", color="#1a73e8", linewidth=2)
    plt.title("Out-of-Sample Backtest: ML Strategy vs. Buy & Hold")
    plt.xlabel("Date")
    plt.ylabel("Portfolio Value ($1 Initial)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "backtest_curve.png", dpi=150)
    plt.close()

    model_out = Path(__file__).parent / "model.joblib"
    joblib.dump({"model": rf_pipeline, "features": FEATURES, "trained_on": TICKER}, model_out)
    print(f"\nSaved real SPY model to: {model_out}")
    print(f"Saved slide charts to: {fig_dir}")


if __name__ == "__main__":
    main()

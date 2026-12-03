"use client";

import React, { useState, useEffect } from "react";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  PieChart,
  Pie,
  Cell,
  Legend,
} from "recharts";

const API_BASE = "http://127.0.0.1:8000";
const PIE_COLORS = ["#2563eb", "#10b981", "#f59e0b", "#8b5cf6", "#ef4444", "#06b6d4"];

type RiskProfile = "Conservative" | "Moderate" | "Aggressive";

interface XaiDriver {
  label: string;
  tone: "bullish" | "bearish" | "neutral";
}

interface PredictResponse {
  ticker: string;
  latest_price: number;
  daily_change_pct: number;
  signal: "BUY" | "HOLD" | "SELL";
  prob_up_pct: number;
  annualized_volatility_pct: number;
  suitability_warning: string | null;
  xai_drivers: XaiDriver[];
  indicators: {
    rsi_14: number;
    volatility_10d_pct: number;
    sma_5_ratio: number;
    sma_20_ratio: number;
  };
  history: { date: string; close: number }[];
}

interface OptimizeResponse {
  tickers: string[];
  risk_profile: string;
  strategy_label: string;
  investment_amount: number;
  weights: { ticker: string; weight_pct: number; allocation_usd: number }[];
  expected_annual_return_pct: number;
  expected_annual_volatility_pct: number;
  sharpe_ratio: number;
}

const RISK_DESCRIPTIONS: Record<RiskProfile, string> = {
  Conservative: "Capital preservation — minimizes portfolio volatility & flags high-volatility equities.",
  Moderate: "Balanced growth — maximizes risk-adjusted return (Sharpe Ratio).",
  Aggressive: "Growth oriented — prioritizes higher expected return along the efficient frontier.",
};

export default function HomePage() {
  const [riskProfile, setRiskProfile] = useState<RiskProfile>("Moderate");

  const [tickerInput, setTickerInput] = useState("NVDA");
  const [prediction, setPrediction] = useState<PredictResponse | null>(null);
  const [predLoading, setPredLoading] = useState(false);
  const [predError, setPredError] = useState<string | null>(null);

  const [portfolioInput, setPortfolioInput] = useState("AAPL, NVDA, MSFT, TSM");
  const [capitalInput, setCapitalInput] = useState<string>("10000");
  const [portfolio, setPortfolio] = useState<OptimizeResponse | null>(null);
  const [optLoading, setOptLoading] = useState(false);
  const [optError, setOptError] = useState<string | null>(null);

  const handlePredict = async (symbolOverride?: string, profileOverride?: RiskProfile) => {
    const symbol = (symbolOverride ?? tickerInput).trim().toUpperCase();
    const activeProfile = profileOverride ?? riskProfile;
    if (!symbol) return;
    if (symbolOverride) setTickerInput(symbol);

    setPredLoading(true);
    setPredError(null);
    try {
      const res = await fetch(
        `${API_BASE}/api/predict/${encodeURIComponent(symbol)}?risk_profile=${encodeURIComponent(activeProfile)}`
      );
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to fetch prediction.");
      setPrediction(data);
    } catch (err: unknown) {
      setPredError(err instanceof Error ? err.message : "Backend connection error.");
      setPrediction(null);
    } finally {
      setPredLoading(false);
    }
  };

  const handleOptimize = async (profileOverride?: RiskProfile) => {
    const activeProfile = profileOverride ?? riskProfile;
    const tickers = portfolioInput
      .split(",")
      .map((t) => t.trim().toUpperCase())
      .filter(Boolean);

    if (tickers.length < 2) {
      setOptError("Please enter at least 2 tickers separated by commas.");
      return;
    }

    const parsedCapital = Number(capitalInput);
    const investmentAmount = Number.isFinite(parsedCapital) && parsedCapital > 0 ? parsedCapital : 10000;

    setOptLoading(true);
    setOptError(null);
    try {
      const res = await fetch(`${API_BASE}/api/optimize`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          tickers,
          risk_free_rate: 0.04,
          risk_profile: activeProfile,
          investment_amount: investmentAmount,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Portfolio optimization failed.");
      setPortfolio(data);
    } catch (err: unknown) {
      setOptError(err instanceof Error ? err.message : "Backend connection error.");
      setPortfolio(null);
    } finally {
      setOptLoading(false);
    }
  };

  const handleRiskProfileChange = (nextProfile: RiskProfile) => {
    setRiskProfile(nextProfile);
    handlePredict(prediction?.ticker ?? tickerInput, nextProfile);
    handleOptimize(nextProfile);
  };

  useEffect(() => {
    handlePredict("NVDA", "Moderate");
    handleOptimize("Moderate");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const signalBadgeColor = (signal: string) => {
    if (signal === "BUY") return "bg-emerald-100 text-emerald-800 border-emerald-300";
    if (signal === "SELL") return "bg-rose-100 text-rose-800 border-rose-300";
    return "bg-amber-100 text-amber-800 border-amber-300";
  };

  const driverToneColor = (tone: XaiDriver["tone"]) => {
    if (tone === "bullish") return "bg-emerald-50 text-emerald-800 border-emerald-200";
    if (tone === "bearish") return "bg-rose-50 text-rose-800 border-rose-200";
    return "bg-slate-100 text-slate-700 border-slate-200";
  };

  return (
    <main className="min-h-screen bg-slate-50 text-slate-900 px-4 py-8 md:px-10">
      <div className="max-w-6xl mx-auto space-y-6">
        <header className="flex flex-col md:flex-row md:items-center md:justify-between border-b border-slate-200 pb-5 gap-3">
          <div>
            <h1 className="text-3xl font-bold tracking-tight text-slate-900">FinSight AI</h1>
            <p className="text-sm text-slate-600 mt-1">
              COM3115 Financial Technology — ML Stock Trend Analysis &amp; MPT Portfolio Optimizer
            </p>
          </div>
          <span className="inline-flex items-center px-3 py-1 rounded-full text-xs font-medium bg-blue-100 text-blue-800 w-fit">
            Advisory-Only &bull; Non-Custodial &bull; RF + MPT
          </span>
        </header>

        {/* KYC Risk Tolerance Bar */}
        <section className="bg-white rounded-xl shadow-sm border border-slate-200 p-5">
          <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
            <div>
              <h2 className="text-sm font-semibold uppercase tracking-wide text-slate-700">
                Investor Suitability Profile (eKYC Risk Assessment)
              </h2>
              <p className="text-xs text-slate-500 mt-1">{RISK_DESCRIPTIONS[riskProfile]}</p>
            </div>
            <div className="inline-flex rounded-lg border border-slate-200 bg-slate-100 p-1 w-fit">
              {(["Conservative", "Moderate", "Aggressive"] as RiskProfile[]).map((level) => (
                <button
                  key={level}
                  onClick={() => handleRiskProfileChange(level)}
                  className={`px-3.5 py-1.5 rounded-md text-xs font-medium transition ${
                    riskProfile === level
                      ? "bg-white text-blue-700 shadow-sm border border-slate-200"
                      : "text-slate-600 hover:text-slate-900"
                  }`}
                >
                  {level}
                </button>
              ))}
            </div>
          </div>
        </section>

        {/* Section 1: AI Stock Trend Signal */}
        <section className="bg-white rounded-xl shadow-sm border border-slate-200 p-6 space-y-6">
          <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
            <div>
              <h2 className="text-xl font-semibold text-slate-900">
                1. AI Stock Trend Signal &amp; Technical Indicators
              </h2>
              <p className="text-sm text-slate-500">
                Enter any US or HK ticker (e.g., NVDA, AAPL, MSFT, 0700.HK)
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <input
                type="text"
                value={tickerInput}
                onChange={(e) => setTickerInput(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && handlePredict()}
                placeholder="Ticker (e.g., NVDA)"
                className="border border-slate-300 rounded-lg px-3 py-2 text-sm uppercase w-36 focus:outline-none focus:ring-2 focus:ring-blue-500"
              />
              <button
                onClick={() => handlePredict()}
                disabled={predLoading}
                className="bg-blue-600 hover:bg-blue-700 disabled:bg-blue-300 text-white text-sm font-medium px-4 py-2 rounded-lg transition"
              >
                {predLoading ? "Analyzing..." : "Analyze"}
              </button>
              <div className="flex gap-1">
                {["NVDA", "AAPL", "MSFT", "0700.HK"].map((sym) => (
                  <button
                    key={sym}
                    onClick={() => handlePredict(sym)}
                    className="text-xs px-2.5 py-1.5 rounded-md bg-slate-100 hover:bg-slate-200 text-slate-700"
                  >
                    {sym}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {predError && (
            <div className="p-3 rounded-lg bg-rose-50 border border-rose-200 text-rose-700 text-sm">
              {predError}
            </div>
          )}

          {prediction && (
            <div className="space-y-5">
              {prediction.suitability_warning && (
                <div className="p-3.5 rounded-lg bg-rose-50 border border-rose-300 text-rose-900 text-xs leading-relaxed">
                  <strong>{prediction.suitability_warning}</strong>
                </div>
              )}

              <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                <div className="p-4 rounded-lg bg-slate-50 border border-slate-200">
                  <p className="text-xs text-slate-500 uppercase">Latest Price ({prediction.ticker})</p>
                  <p className="text-2xl font-bold mt-1">${prediction.latest_price.toFixed(2)}</p>
                  <p
                    className={`text-xs font-medium mt-1 ${
                      prediction.daily_change_pct >= 0 ? "text-emerald-600" : "text-rose-600"
                    }`}
                  >
                    {prediction.daily_change_pct >= 0 ? "+" : ""}
                    {prediction.daily_change_pct.toFixed(2)}% (1D)
                  </p>
                </div>

                <div className="p-4 rounded-lg bg-slate-50 border border-slate-200">
                  <p className="text-xs text-slate-500 uppercase">AI Signal</p>
                  <div className="mt-2">
                    <span
                      className={`inline-block px-3 py-1 rounded-md border text-lg font-bold ${signalBadgeColor(
                        prediction.signal
                      )}`}
                    >
                      {prediction.signal}
                    </span>
                  </div>
                </div>

                <div className="p-4 rounded-lg bg-slate-50 border border-slate-200">
                  <p className="text-xs text-slate-500 uppercase">Next-Day Up Probability</p>
                  <p className="text-2xl font-bold mt-1">{prediction.prob_up_pct.toFixed(2)}%</p>
                  <p className="text-xs text-slate-500 mt-1">
                    Threshold: &ge;55% BUY / &le;45% SELL
                  </p>
                </div>

                <div className="p-4 rounded-lg bg-slate-50 border border-slate-200">
                  <p className="text-xs text-slate-500 uppercase">14-Day RSI / 10D Vol</p>
                  <p className="text-2xl font-bold mt-1">{prediction.indicators.rsi_14.toFixed(2)}</p>
                  <p className="text-xs text-slate-500 mt-1">
                    Volatility: {prediction.indicators.volatility_10d_pct.toFixed(2)}%
                  </p>
                </div>
              </div>

              {/* Explainable AI Drivers */}
              {prediction.xai_drivers && prediction.xai_drivers.length > 0 && (
                <div className="p-3.5 rounded-lg bg-slate-50 border border-slate-200 flex flex-wrap items-center gap-2">
                  <span className="text-xs font-semibold text-slate-600 mr-1">
                    AI Signal Drivers (Transparency):
                  </span>
                  {prediction.xai_drivers.map((driver, idx) => (
                    <span
                      key={idx}
                      className={`text-xs px-2.5 py-1 rounded-md border font-medium ${driverToneColor(
                        driver.tone
                      )}`}
                    >
                      {driver.label}
                    </span>
                  ))}
                </div>
              )}

              <div>
                <h3 className="text-sm font-medium text-slate-700 mb-3">
                  60-Trading-Day Closing Price Trend ({prediction.ticker})
                </h3>
                <div className="w-full h-72">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={prediction.history}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="date" tick={{ fontSize: 11 }} minTickGap={25} />
                      <YAxis domain={["auto", "auto"]} tick={{ fontSize: 11 }} width={55} />
                      <Tooltip />
                      <Line
                        type="monotone"
                        dataKey="close"
                        name="Close Price"
                        stroke="#2563eb"
                        strokeWidth={2}
                        dot={false}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          )}
        </section>

        {/* Section 2: Portfolio Optimization & Non-Custodial Execution Plan */}
        <section className="bg-white rounded-xl shadow-sm border border-slate-200 p-6 space-y-6">
          <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
            <div>
              <h2 className="text-xl font-semibold text-slate-900">
                2. Intelligent Portfolio Optimization ({riskProfile})
              </h2>
              <p className="text-sm text-slate-500">
                {portfolio?.strategy_label ?? "Monte Carlo MPT simulation across 3,000 weight combinations"}
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <div className="flex items-center border border-slate-300 rounded-lg px-2.5 py-2 bg-white">
                <span className="text-xs text-slate-500 mr-1.5">Capital $</span>
                <input
                  type="number"
                  min={100}
                  step={1000}
                  value={capitalInput}
                  onChange={(e) => setCapitalInput(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && handleOptimize()}
                  className="text-sm w-24 focus:outline-none"
                />
              </div>
              <input
                type="text"
                value={portfolioInput}
                onChange={(e) => setPortfolioInput(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && handleOptimize()}
                placeholder="AAPL, NVDA, MSFT, TSM"
                className="border border-slate-300 rounded-lg px-3 py-2 text-sm uppercase w-56 focus:outline-none focus:ring-2 focus:ring-blue-500"
              />
              <button
                onClick={() => handleOptimize()}
                disabled={optLoading}
                className="bg-emerald-600 hover:bg-emerald-700 disabled:bg-emerald-300 text-white text-sm font-medium px-4 py-2 rounded-lg transition"
              >
                {optLoading ? "Optimizing..." : "Optimize"}
              </button>
            </div>
          </div>

          {optError && (
            <div className="p-3 rounded-lg bg-rose-50 border border-rose-200 text-rose-700 text-sm">
              {optError}
            </div>
          )}

          {portfolio && (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-6 items-center">
              <div className="w-full h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie
                      data={portfolio.weights}
                      dataKey="weight_pct"
                      nameKey="ticker"
                      cx="50%"
                      cy="50%"
                      innerRadius={55}
                      outerRadius={95}
                      paddingAngle={2}
                      labelLine={false}
                    >
                      {portfolio.weights.map((entry, idx) => (
                        <Cell
                          key={entry.ticker}
                          fill={PIE_COLORS[idx % PIE_COLORS.length]}
                        />
                      ))}
                    </Pie>
                    <Tooltip formatter={(val) => `${Number(val).toFixed(2)}%`} />
                    <Legend />
                  </PieChart>
                </ResponsiveContainer>
              </div>

              <div className="space-y-4">
                <div className="grid grid-cols-3 gap-3">
                  <div className="p-3 rounded-lg bg-slate-50 border border-slate-200">
                    <p className="text-xs text-slate-500">Exp. Return</p>
                    <p className="text-xl font-bold text-emerald-700 mt-1">
                      {portfolio.expected_annual_return_pct.toFixed(2)}%
                    </p>
                  </div>
                  <div className="p-3 rounded-lg bg-slate-50 border border-slate-200">
                    <p className="text-xs text-slate-500">Volatility</p>
                    <p className="text-xl font-bold text-slate-800 mt-1">
                      {portfolio.expected_annual_volatility_pct.toFixed(2)}%
                    </p>
                  </div>
                  <div className="p-3 rounded-lg bg-slate-50 border border-slate-200">
                    <p className="text-xs text-slate-500">Sharpe Ratio</p>
                    <p className="text-xl font-bold text-blue-700 mt-1">
                      {portfolio.sharpe_ratio.toFixed(2)}
                    </p>
                  </div>
                </div>

                <div className="overflow-hidden rounded-lg border border-slate-200">
                  <table className="w-full text-sm text-left">
                    <thead className="bg-slate-100 text-slate-600">
                      <tr>
                        <th className="px-4 py-2 font-medium">Ticker</th>
                        <th className="px-4 py-2 font-medium text-right">Optimal Weight</th>
                        <th className="px-4 py-2 font-medium text-right">External Broker Order</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200">
                      {portfolio.weights.map((item, idx) => (
                        <tr key={item.ticker}>
                          <td className="px-4 py-2 font-medium flex items-center gap-2">
                            <span
                              className="inline-block w-3 h-3 rounded-full shrink-0"
                              style={{ backgroundColor: PIE_COLORS[idx % PIE_COLORS.length] }}
                            />
                            {item.ticker}
                          </td>
                          <td className="px-4 py-2 text-right">{item.weight_pct.toFixed(2)}%</td>
                          <td className="px-4 py-2 text-right font-medium text-slate-800">
                            ${item.allocation_usd.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <p className="text-xs text-slate-500">
                  Non-Custodial Action Plan: Execute the suggested amounts above manually on your own
                  external brokerage (e.g., IBKR, Futu). FinSight AI does not hold client funds or execute trades.
                </p>
              </div>
            </div>
          )}
        </section>

        <footer className="rounded-lg bg-amber-50 border border-amber-200 p-4 text-xs text-amber-900 leading-relaxed">
          <strong>Regulatory &amp; Academic Disclaimer:</strong> FinSight AI is a university academic
          prototype developed for COM3115 Financial Technology at The Hang Seng University of Hong
          Kong (HSUHK). This platform operates strictly as a <strong>non-custodial, advisory-only</strong>{" "}
          system—it does not hold client funds, execute trades, or perform automated rebalancing.
          Commercial deployment in Hong Kong would require an SFC <strong>Type 4</strong> license
          (Advising on Securities), whereas automated rebalancing or discretionary asset management
          would require an SFC <strong>Type 9</strong> license. Predictions and portfolio weights are
          generated for educational purposes only and do not constitute licensed financial advice.
        </footer>
      </div>
    </main>
  );
}

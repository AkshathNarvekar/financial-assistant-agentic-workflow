# Financial Assistant Agentic Workflow

An end-to-end **multi-agent quantitative equity intelligence & uncertainty-calibrated forecasting platform** for Indian equities (NSE-500 & global tickers).

---

## System Architecture

```mermaid
flowchart TD
    IN["Multi-Source Data Ingestion<br/>yfinance · ^INDIAVIX · INR=X · FRED/RBI · Multi-Channel RSS · FMP"]

    subgraph SEQ ["Sequential 3-Tier Quantitative Pipeline"]
        T0["Tier 0: Macro Market Cycle (Aarya)<br/>ZigZag (40%) + STC (35%) + 200EMA (25%)<br/>14-Day Hysteresis Dwell (~80D Stability)<br/>Wyckoff Phase + 1.30x Macro Cap"]
        T1["Tier 1: 7-Regime Classifier & Dual Veto (Akshath)<br/>Bar-t Scale-Free Features (Zero Lookahead)<br/>Fast Macro Veto (VIX/FII/USDINR) + LLM News Veto<br/>Dynamic Router (GB/LR/RF/XGB) + Bayesian Scaler"]
        T2["Tier 2: Conformal Price Corridor (Shreyas)<br/>Quantile GBDT Bundle (90,639 OOS Bars)<br/>Non-Crossing 68% & 90% Price Bands<br/>Historical Blue Corridor + 10D Forward Amber Cone"]
        T0 -->|"Macro Cap (1.30x)"| T1
        T1 -->|"Dilation Factor (s_r)"| T2
    end

    subgraph PAR ["Parallel Advisory & Due-Diligence Modules"]
        MF["MiroFish Swarm Simulation<br/>18-Agent 8-Wave Parallel DAG<br/>149-Event Shock Catalogue + 4 Expert Personas<br/>Swarm Consensus, Entropy & 21D Scenarios"]
        FOR["Microcap Forensic Screening (Allen)<br/>Liquidity & Valuation Screen<br/>FMP + yfinance Statement & Holder Fallback<br/>PASS / CAUTION / FLAG Scorecard + Governance Checklist"]
    end

    IN --> T0
    IN --> T1
    IN --> MF
    IN --> FOR

    UI["Unified Streamlit Dashboard & Empirical Audit<br/>PICP 90%: 89.31% | ECE: 0.0069 | Kupiec p=0.0002 | BB rho=0.582 | MAPE +7.7%"]
    T2 --> UI
    MF --> UI
    FOR --> UI
```

---

## How the Market Regime Engine Works (Tier 1)

### 1. Zero-Lookahead Point-in-Time Features (`combined/regime.py`)
Every bar $t$ is classified strictly using backward-looking windows $[t-W, t]$ known at market close:
- **Yang-Zhang Diffusion ($\sigma_{\text{YZ}}$):** Intraday + overnight gap volatility.
- **Parkinson Volatility Ratio ($VR_{5/20}$):** Detects sudden volatility expansion.
- **Donchian Range Coiling:** Measures volatility compression before breakouts.
- **Downside Semivariance Ratio:** Separates panic selling from upside momentum.
- **RSI-14 & Trend $Z$-Score ($Z_{20}$):** Standardized momentum and distance from 20-EMA.

### 2. Seven Continuous Regimes
`Bull Uptrend` · `Bear Downtrend` · `Sideways / Rangebound` · `High Volatility / Market Shock` · `Recovery` · `Accumulation` · `Distribution`

### 3. Dual Veto Gateway (`pipeline/`)
- **Fast Macro Veto (`macro_override.py`):** Triggers when India VIX $> 20$, FII Net Flow $< -2,000\text{ Cr}$, or USD/INR 5-day ROC $> 1.5\%$.
- **Multi-Channel News Veto (`news_sentiment_agent.py`):** Aggregates Company Wire (Google News RSS) + Institutional Market Wire (Moneycontrol, Economic Times) and evaluates severity (0–10), event type, and confidence penalty ($-5\%$ to $-40\%$) via Groq / Gemini LLM.

### 4. Dynamic Router & Bayesian Shrinkage Scaler (`regime_router.py`, `combined/scaler.py`)
- Routes to **Gradient Boosting** ($55.4\%$), **Logistic Regression** ($32.6\%$), or **Random Forest** ($7.0\%$) in normal regimes, and restricts to **XGBoost** ($4.9\%$) during active vetoes.
- Shrinks empirical regime half-width adjustments toward prior $s_0 = 1.00\times$ with a small-sample guard ($N_{\text{cal}} \ge 60$), Kupiec POF gating, and $[0.70\times, 1.50\times]$ bounds.

---

## Unified Dashboard Views (`app.py` / `master_dashboard.py`)

1. **Executive Cockpit:** End-to-end 7-agent perception $\to$ reasoning $\to$ prediction summary.
2. **Temporal Regime Evolution:** Dual-pane historical candlestick + regime transition timeline.
3. **Conformal Price Corridor:** TradingView `Lightweight-Charts` canvas with **SHOCK** markers, historical blue corridor, and 10-day forward amber predictive cone.
4. **Macro Climate (Tier 0 — Aarya):** Wyckoff 4-phase state, 14-day hysteresis dwell, and universe distribution.
5. **Dual Veto & Risk (Tier 1):** Interactive macro stress sliders + live multi-channel RSS & LLM sentiment audit.
6. **MiroFish Swarm Simulation:** 149-event shock catalogue, 18-agent parallel DAG consensus, entropy, and 21-day scenarios.
7. **Forensic Screening (Allen):** Liquidity screen, FMP + `yfinance` statement/holder forensics, automated `PASS / CAUTION / FLAG` scorecard, and manual NSE/BSE/SEBI governance checklist.
8. **Data Lineage & Provenance:** Full source, frequency, and API mapping for every indicator.
9. **Verification & Kupiec Audit:** `90,639` OOS bars, `89.31%` PICP, `0.0069` ECE, `0.582` Bollinger decoupling, and `+7.7%` MAPE improvement (`3.266%` $\to$ `3.015%`).

---

## Quick Start

```powershell
pip install -r requirements.txt
streamlit run app.py
```

# Market cycle package

`src/shankh/agents/market/`

| Module | Role |
|---|---|
| `cycle_signals.py` | Signals (ZigZag, Schaff Trend Cycle, trend context, candlestick, harmonic, Gann, volume), the two-axis vote, confidence, transition risk and the confirmation (hysteresis) rule |
| `universe_cycle.py` | Universe build: NSE symbol list, price and fundamentals download, per-stock classification, state, phase-change feed, fundamentals cache, coverage gate, live single-stock classification |
| `cycle_tools.py` | Nifty 50 classification with persisted confirmation state, macro and valuation readings, LangChain tools |
| `cycle_history.py` | Walk-forward phase history for any price series |
| `cycle_explain.py` | Plain-English reason for a stock's phase |
| `stock_search.py` | Ranked stock search with aliases, typo tolerance and sector words |
| `log_safety.py` | Masks API keys in logged exceptions |
| `cycle_agent.py` | Optional LLM agent wrapping the tools (prompt in `config/prompts/market_cycle.md`) |

The confirmation wait is `_HYSTERESIS_MIN_DWELL` in `universe_cycle.py` (14 daily readings, stocks) and `cycle_tools.py` (15, Nifty 50). See `docs/market_cycle_handover.md` for the evidence behind it.

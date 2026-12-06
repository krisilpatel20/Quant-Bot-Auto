# Pinehurst Institutional Quant Auto-Trader — research release 1.0

This release adds an independent fixed-version long-only swing research / **local paper simulation** engine to the exact uploaded `advanced_quant_app (Updated).py`. The original 22 research tabs and read-only IBKR bridge are retained. The supplied file did not have a Custom Portfolio tab; no older source was merged into it. The new engine is intentionally not a live broker trading application. There is no order submission function in the new engine, and no broker order is sent by the new tab. `monitor.py` is a lightweight standalone dashboard; `ai_quant.py` is the original dashboard plus a 23rd tab and an optional isolated sidebar mode.

## First run — Windows PowerShell, macOS or Linux terminal

1. Extract the ZIP into a folder. Open a terminal in that folder.
2. Create a Python 3.11/3.12 virtual environment, activate it, then install dependencies:

   ```sh
   python -m pip install -r requirements-autotrader.txt
   python -m unittest -v test_engine
   ```

   For the full original app, also install `python -m pip install -r requirements.txt` (or add the new dependencies to your existing environment).
3. Open the isolated monitor:

   ```sh
   python -m streamlit run monitor.py
   ```

   Or, to use all original research tabs and the new last tab:

   ```sh
   python -m streamlit run ai_quant.py
   ```

   Check **Institutional Auto-Trader only (skip legacy research)** in the full app sidebar if you want to bypass old calculations.
4. In another terminal in the same folder and environment, start the independent worker:

   ```sh
   python pinehurst_engine.py run
   ```

   It polls every 45 seconds, and makes decisions only on newly completed U.S. regular-session 15-minute bars. The calendar handles market holidays and early closes. The worker continues only while its host and process are running. It is not a service automatically installed by this package. Rank snapshots are automatically attempted in the three hours before the regular open; you can also run `python pinehurst_engine.py rank` before market hours. A broad scan may be slow or rate-limited. No silent smaller-universe fallback. By default a new DB is paused; the scanner can gather research data while paused, and new entries remain disabled. Once you understand the limitations, use the explicit simulation confirmation and resume button in the monitor to allow local paper entries. The dashboard does not start or supervise the worker.
5. Press **Refresh monitor** to view the latest persisted data. Use **Pause new entries** to cancel pending simulated buys and block new ones. Existing holdings retain protective-exit handling; pause is not a liquidate-all button. You can also run `python pinehurst_engine.py pause` from a terminal. Keep the worker alive to monitor exits. Always supervise data errors or missing held quotes.

## Persisted state

Default DB: `~/.pinehurst_autotrader/paper.sqlite3` (the user's home directory). Both processes must use the same durable local disk and environment variable `PINEHURST_DB` if set. The worker accepts `--db`, but the dashboard uses the environment/default, so prefer setting the shared environment variable in both terminals. Avoid ephemeral Streamlit Cloud filesystem for trading state. Never delete the DB to make a chart look better. Back up it using SQLite's backup API, or stop the worker and dashboard before copying the database and any WAL/SHM files. One worker lock per DB; strategy configuration hash and universe identity are persisted. A change to the frozen Rules requires a separate database and new validation; it cannot rewrite old trades. Local SQLite is not a multi-host distributed database. If host goes offline, the app does not pretend missed entries were executed. Missing data can prevent exits; this requires human intervention. Large price discontinuities require manual corporate-action review. There is no automatic corporate-action reconciliation in this release. Do not put credentials or database files in public Git repos.

## Model rules (research hypotheses, not optimized/approved parameters)

- Long only, no leverage. Starting simulated cash $50,000. Maximum 10 positions; hold fewer or zero if qualified opportunities are absent.
- Current Nasdaq Trader exchange symbol directories (both Nasdaq and other-listed), obvious non-common-product exclusions, $10 price floor, 20-session median traded value >= $20M, >=210 daily observations. Fail closed when <80% current daily coverage or missing SPY benchmark. Current universe only, not a historical point-in-time universe. An explicit `--universe symbols.csv` can narrow a separate research database; CSV must have a `symbol` column. Use the identical universe file on each worker launch. It does not create a historical point-in-time sample.
- Daily cross-sectional percentile score (0–100, NOT probability): relative strength vs SPY 25%, 3-month momentum 15%, 6-month momentum 15%, return persistence 15%, 50/200 EMA trend strength 15%, volume strength 5%, lower volatility 10%. Daily trend and relative-strength eligibility, SPY regime, score >=75. Show top 50 daily ranks. Evaluate up to 20 eligible candidates from the top of the filtered ranking. Ranking uses prior fully completed daily data, frozen once per date. Intraday 1h and 4h trend confirmations are constructed from session-anchored full blocks of completed 15m bars (short session-end stubs omitted). Fixed adaptive scalar trend filter + ATR trailing rail confirms five bars; no old optimizer.
- The fixed configuration uses fast/slow gains 0.34/0.055, rail distance 1.35 ATR, five-bar confirmation, 26-bar minimum ordinary hold, 13-bar post-exit cooldown, slope gate. Entry price cannot be too extended from the filter. No forced short-term exit solely because ranking changes. Protective stop breach can override the minimum hold; ordinary trend exits require 15m confirmed deterioration plus nonbullish 1h trend. 26 bars is a research minimum, not a guarantee about realized holding duration.
- Confirm security type and sector with current provider metadata; earnings date within three calendar days blocks new entries, missing earnings date or sector blocks new entry. Earnings data can be incomplete or wrong. No claim of full fundamental quality, analyst revision, sector-relative or bid/ask modeling. No real-time quote entitlement or NBBO validation. Max allocation 15%, max sector exposure 25%, pairwise historical daily return correlation <=0.80, initial stop distance max(2.5 ATR, 2% price), planned risk budget 0.5% NAV per trade, trailing distance 3 ATR. Correlation and weights are entry controls, not a promise that price drift cannot exceed them. Cash/reservations/position count and sector checked before entry; opening price checks again on modeled fill. Daily loss 2%, weekly 4%, drawdown 10% pause new buys; these are not guaranteed maximum loss amounts. Independent protective exits remain active when data is available.
- No completed signal is reprocessed. First-observed historical bars are persisted append-only; later provider revisions do not overwrite them. Gaps in recent required bars stop assessments. Simulated order intent is created at observation time, scheduled for a future 15m opening strictly after that time, then modeled at that opening only when the corresponding completed bar is available in the permitted time window. Opening price plus 10 bps slippage and 5 bps fee per side, gap >1.5% rejects new entries. Missed buy fill windows expire; missed exits are rescheduled. Stops are evaluated on completed closes, not guaranteed stop execution, and overnight gaps can cause larger losses. No actual broker fills, limit order book, partial fills, taxes, split/dividend accounting or fill guarantee. A paused strategy may miss good trades; a stale data source can block monitoring. Do not treat the local simulation as real broker performance.
- The DB stores frozen rule configuration, first-observed bars, daily ranks, decisions, proposals, modeled fills, trades, positions, cash, NAV and event log. Each cycle applies its ledger updates in a transaction. It does not use old Kalman watchlist/alert settings or mutate them. Parameters can't be altered in Streamlit. UI edits elsewhere have no effect on this engine.

## IBKR — intentionally read-only

Install `ib-insync` in the same Python environment, open TWS paper or IB Gateway paper, enable API socket access with read-only selected, and confirm the actual configured host/port. The common TWS paper port is 7497; actual settings can differ. For local Streamlit, use 127.0.0.1. The new monitor's IBKR read-only section queries managed accounts and positions only. It does not infer a paper account from a port, place orders, sync holdings into the simulated portfolio, or submit orders based on historical signals. A cloud server's localhost is not your PC. Do not expose TWS socket ports directly to the internet. Broker execution, durable order refs, partial-fill reconciliation, reconnect/recovery, broker-held protective stops, market data subscriptions, and kill/flatten behavior must be validated separately before enabling actual IBKR paper orders. IBKR paper fills are themselves simulated and are not indicative of real-world execution.

## Validation status

The offline regression tests use synthetic data and a mocked scan-to-order cycle. They cover parameter immutability, version mismatch rejection, market schedule, completed bars, causal prefix invariance, first-observed archive, missing bars, persistent restart, duplicate order protection, accounting, fill gap, expired orders, pause, loss circuit breaker, ranking coverage and determinism, correlation and minimum-hold counting. See `test_results.txt`. Python syntax compiled for all included source files. These are engineering tests, not proof of returns, accuracy, execution quality, or out-of-sample alpha.

Live Yahoo/Nasdaq scans, Streamlit rendering and IBKR connectivity were not run in the build environment. Yahoo intraday history is limited (typically 60 days); neither a full historical point-in-time portfolio backtest nor walk-forward parameter training, Monte Carlo performance validation, stress-regime validation, or paper broker execution is completed. Before actual trading, obtain licensed point-in-time historical prices (including delisted stocks), sector data and event history, run walk-forward and untouched holdout tests with realistic spread/slippage, then test the execution adapter against IBKR paper with reconciliation and broker stops. Compare to benchmarks and test adverse regimes, transaction costs, parameter sensitivity, holding periods, trade expectancy and drawdown. Use the observed forward simulation as a separate record. Do not promote to live trading merely because the tests pass.

Relevant documentation: https://ranaroussi.github.io/yfinance/reference/yfinance.functions.html ; https://www.interactivebrokers.com/docs/tws-api/doc/orders/place-order ; https://www.interactivebrokers.com/docs/tws-api/order-types/limitations

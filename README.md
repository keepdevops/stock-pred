# stock-pred

Python experiments for downloading, storing, charting, and prototyping predictions on Yahoo Finance–style market data (stocks, forex, futures).

**Part of [Cofiswarm](https://keepdevops.github.io/cofiswarm-desktop/).**  
Author: Bret Kuhne, Coficube LLC.

## What it does

This repository is a working directory of scripts and a few desktop GUIs—not a single packaged product. The most complete application lives under `data/stock_new/` (see the commit note on `main`).

Rough layout:

| Area | Role |
|------|------|
| **`data/stock_new/`** | Tkinter **Stock Market Analyzer**: DuckDB storage, yfinance/CSV/Stooq loaders, GUI for tickers / load / train / predict / paper-style trading toggle |
| **Root `*.py` scripts** | One-off Yahoo collectors, DuckDB query snippets, Tkinter chart viewers, ZeroMQ pub/sub experiments, Keras/Monte Carlo “AI agent” drafts |
| **`data/stock-analyzer/`** | Separate Tkinter + TensorFlow LSTM training GUI (plus many local monkey-patch scripts) |
| **`yahoo-stock/`**, **`yahoo_stock/`**, **`plots/`** | Copies / variants of collectors, forex DuckDB sample data, ZMQ helpers, and chart GUIs |

Typical data path: fetch OHLCV via **yfinance** (or CSV / Stooq in the seeder) → store in **DuckDB** (often with a `.db` suffix) → inspect or chart in a Tkinter/Plotly script.

There is **no Go code** here. Unlike Cofiswarm’s Go modules, this tree is Python tooling and experiments that sit alongside the larger Cofiswarm project.

## Requirements

- **Python 3.10+** (verified on 3.12)
- **tkinter** for GUI entry points (`python3-tk` on Debian/Ubuntu)
- Core packages used by the main app path:

```text
pandas numpy yfinance duckdb psutil matplotlib mplfinance
```

- Optional, for other root scripts: `plotly`, `polars`, `requests`, `feedparser`, `pyzmq`, `scikit-learn`, `scipy`, `pillow`, `seaborn`, `tensorflow` / `keras` (older AI-agent scripts)

Conda exports exist (`environment.yml`, `data/stock_new/environment.yml`) but they are macOS ARM freezes from a local machine and are not a portable install recipe for Linux.

## Install / build

There is no compiled build step. From the repo root:

```bash
python3 -m pip install pandas numpy yfinance duckdb psutil matplotlib mplfinance \
  plotly polars requests feedparser pyzmq scikit-learn scipy pillow python-dateutil seaborn

# GUI support on Debian/Ubuntu (if needed)
sudo apt-get install -y python3-tk
```

Optional TensorFlow (for `data/stock-analyzer/` and some root `Stock-ai-agent*.py` scripts) is not required for `data/stock_new/main.py`.

## Usage

Commands below were run successfully in this environment unless noted.

### 1. Seed the Stock Market Analyzer database (CSV)

```bash
cd data/stock_new
python3 download_sample_data.py --from-csv data/seed --ticker AAPL
```

Observed output: wrote **7 rows** for `AAPL` into `data/market_data.duckdb`, then suggested `python main.py`.

The same script also accepts `--source yahoo` (default) and `--source stooq`. A Stooq attempt for `AAPL` returned **HTTP 404** here; prefer CSV or Yahoo when Stooq fails.

### 2. Start the main GUI (Stock Market Analyzer)

```bash
cd data/stock_new
python3 main.py
```

This loads `config/system_config.json`, opens DuckDB at `data/market_data.duckdb`, and starts the Tkinter UI (`StockGUI`). Components initialize without TensorFlow. GUI launch needs a display (or Xvfb) and `tkinter`.

`python3 run_analyzer.py` is a thin wrapper that ends up calling the same `main.py`.

### 3. Quick live Yahoo quote (root script)

```bash
python3 yahoo-news.py
```

Observed: prints the latest yfinance closing price for AAPL (despite the “news” filename).

### 4. Inspect the sample root DuckDB file

`stocks.db` at the repo root is a **DuckDB** file (not SQLite) with table `stocks`: **500** symbols, **one** bar each (date `2025-02-07`), produced in the style of `yahoo-dataset.py`.

```bash
python3 -c "import duckdb; c=duckdb.connect('stocks.db', read_only=True); \
print(c.execute('SELECT COUNT(*), MIN(date), MAX(date) FROM stocks').fetchall()); \
print(c.execute('SELECT symbol, date, close FROM stocks ORDER BY symbol LIMIT 5').fetchdf())"
```

### 5. Inspect bundled forex DuckDB (under `yahoo-stock/`)

```bash
cd yahoo-stock
python3 -c "import duckdb; c=duckdb.connect('forex-duckdb.db', read_only=True); \
print(c.execute('SELECT COUNT(*) FROM forex_prices').fetchone()); \
print(c.execute('SELECT * FROM forex_prices LIMIT 3').fetchdf())"
```

Observed: **5040** rows in `forex_prices`. Running `forexduckdb-query.py` from the **repo root** fails unless `forex-duckdb.db` is present there (path is relative to the current working directory).

### Other entry points (not fully exercised as GUIs here)

| Command | Notes |
|---------|--------|
| `python3 data/stock-analyzer/main.py` | Separate TF/Keras training GUI; applies several monkey-patches at import |
| `python3 data/stock_new/app.py` | PyQt5 GUI path (`src.gui.stock_gui`); needs PyQt5 |
| `python3 data/stock_new/run.py` | Tkinter data-collector GUI; **drops/recreates** its DuckDB tables on init |
| Root `yahoo1.py`, `yahoo_base.py`, `yahoo_zmq.py`, `multi_publisher.py` | Chart / ZMQ experiments; many are duplicated under `yahoo-stock/` and `yahoo_stock/` |

## Configuration

**Main app** (`data/stock_new/main.py`) reads `data/stock_new/config/system_config.json`:

```json
{
  "db_path": "data/market_data.duckdb",
  "data_period": "2y",
  "data_interval": "1d",
  "log_level": "INFO"
}
```

- Paths are relative to the **current working directory** — run from `data/stock_new/` so `data/market_data.duckdb` resolves correctly.
- If the file is missing, `main.py` writes a larger nested default; the checked-in file is the flat form above.
- Other JSON/YAML files under `data/stock_new/config/` (and a large root `config.json` with thousands of tickers) are used by alternate `src/` / collector paths, not by `main.py`.

Placeholder API fields appear in unused configs/code (`YOUR_API_KEY`, `YOUR_FINNHUB_TOKEN`, `YOUR_FRED_API_KEY`). No live secrets are required for the CSV-seeded main path.

## Status / limitations

Be aware of these before treating this as production software:

- **`data/stock_new` “AI” on the `main.py` path is stubbed.** `modules/stock_ai_agent.py` returns hardcoded train metrics and **random** predictions (`numpy.random.normal`); it does not train TensorFlow models. Model-type labels in the GUI (LSTM, GRU, …) are ignored on this path.
- **Trading on the `main.py` path is in-memory only.** `modules/trading/real_trading_agent.py` records fake `EXECUTED` orders; it does not talk to a broker. A separate Alpaca-backed class exists under `src/modules/trading/` but is not wired into `main.py`.
- **Root scripts are inconsistent.** Many query `stock_prices` / column `price` while `stocks.db` has table `stocks` and column `close`. Example: `analyze_stocks.py` fails with a DuckDB binder error on `price`.
- **Duplicates and dead ends.** Large near-copies of the same collectors/GUIs; `Stock-ai-agent.py` has no `__main__` and looks concatenated; `s-db-query.py` is a pasted terminal log, not Python; several ZMQ scripts disagree on ports/message formats; `yahoo-zmq.py` calls an undefined `get_stock_data`.
- **`data/stock-analyzer/`** is a parallel TF app with numerous patch/test scripts and hardcoded local paths under `/Users/moose/...`. Several supporting modules have broken imports.
- **Destructive scripts:** root `data.py` deletes `stocks.db` on init; `data/stock_new/run.py` drops `stock_data` on every start.
- **No automated test suite** that is collected by pytest; a few ad-hoc `test_*.py` scripts under `stock_new` hit the network.
- **Not a Cofiswarm Go module.** This is Python research/tooling in the same GitHub org / project family.

## License

Apache License 2.0. See [`LICENSE`](LICENSE).

Copyright 2026 Bret Kuhne, Coficube LLC.

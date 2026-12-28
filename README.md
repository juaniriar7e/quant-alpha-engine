# Quant Alpha Engine V7 — Zero-Lookahead Research & Paper Trading

One strategy, strictly unlevered and tested only on what was known on each date:

- **60% ETF engine** (`backtest.py`, `signals.py`): Core-Satellite allocation (`50%` inverse-63d-vol Growth Core `SPY`/`QQQ`/`GLD`, `50%` **HRP + Ledoit-Wolf** momentum Satellite Sleeve), hysteresis rank buffer (`rank_buffer=2`), `±2%` no-trade band, regime-adaptive volatility targeting (`14%` in `RISK_ON`, `10%` in `CAUTIOUS`), dynamic `IEF`/`SHY` safe harbor, FRED VIX stress brake (`VIX >= 30`), and daily risk circuit breaker (`VIX >= 35`, 20d vol `>= 2.5x`, or 60d drawdown `<= -12%`, 21-day cooldown).
- **40% stock book** (`sp500_v7_pit.py`): 50 S&P 500 stocks with equal weights, chosen every month for momentum and quality among the companies that were in the index on that date, at most 10 per sector.

| 2017-2026 | CAGR | Sharpe | Max Drawdown |
| :--- | :---: | :---: | :---: |
| **V7** | 9.83% | 0.68 | -20.4% |
| V7, ETF engine alone | 7.44% | 0.58 | -16.5% |
| V7, stock book alone | 12.98% | 0.67 | -33.7% |
| V4 (replaced) | 8.74% | 0.68 | -16.0% |
| Plain 60/40 | 9.18% | 0.71 | -21.3% |
| SPY | 14.47% | 0.73 | -33.7% |
| RSP (equal weight) | 11.50% | 0.58 | -39.0% |

**V7 does not beat SPY or a plain 60/40 on Sharpe.** It is here to be followed on paper, not to move real money. The split and the rules were fixed before the joint backtest and no other split was tried: do not tune them to improve the table.

V7 absorbed V4: it keeps V4's ETF engine and replaces its six stocks. V5 (8.13% a year, Sharpe 0.51) and V6 (7.21%, 0.45) were removed because they did worse than V7 and than SPY; they remain in the git history.

- **Execution (`alpaca_paper.py`):** the target is the portfolio the V7 backtest holds after the last close, taken from the same run, so the monthly signal, rank buffer, no-trade band, VIX brake, circuit breaker and `IEF`/`SHY` choice also apply to the orders. It refuses to order on old prices, without a recent VIX, or while earlier orders are still open.
- **Execution Safety:** Hardcoded `https://paper-api.alpaca.markets` (live trading URLs raise `RuntimeError`), no-short guard (never sells unheld symbols; clamps sells to `<= current_market_value`), `SELL`-first execution order, `--dry-run` default, and DuckDB TCA slippage ledger (`paper_fills_tca`).

---

## Arquitectura (Español / English)

1. **Datos Point-in-Time (`data/quant_market.duckdb`):** Precios ajustados (`yfinance`), macro (`FRED`: `VIXCLS`, `T10Y2Y`, `DFF`) y fundamentales oficiales de la **SEC EDGAR** indexados estrictamente por `filed_date` (nunca `period_end`). Ingresos, utilidades y flujo de caja se convierten a **12 meses móviles (TTM)**, porque un 10-Q trae cifras de 3, 6 o 9 meses y un 10-K de 12.
2. **Motor de Señales (`signals.py`, `optimizer.py`, `sp500_v7_pit.py`; `v7.py` une las dos partes):** Todas las funciones hacen slice duro `[:as_of_date]` — cero look-ahead bias verificado con pruebas unitarias bit-a-bit.
3. **Ejecución Segura (`alpaca_paper.py`):** Solo cuenta **Paper** de Alpaca. Bloquea cualquier URL live y nunca permite ventas en corto accidentales.
4. **Panel Visual (`dashboard.py`):** Control Tower de solo lectura en Streamlit para auditar backtests, señales, órdenes, TCA y stress tests.

---

## Quick Start — Copy-Paste Commands

### 1. Refresh Prices, FRED & SEC EDGAR Data
```bash
uv run python -m quant_engine.bootstrap
```
The first time covers about 500 companies and takes several minutes.

### 2. Run the V7 Backtest & Reports
```bash
uv run python -m quant_engine.pipeline
uv run python -m quant_engine.v7
```
Outputs are saved in `output/`:
- `v7_tearsheet.md` and `v7_growth.csv` (results)
- `v7_portfolio.json` (what the paper orders aim for) and `v7_stocks.csv` (scores of the 50 stocks)
- `backtest_tearsheet.md` and `monthly_order_sheet.json` (ETF engine)

### 3. Run the Stress Tests
```bash
uv run python -m quant_engine.stress_suite
```
Generates `output/stress_test_report.md` (timing luck, transaction costs and 1,000-path block-bootstrap Monte Carlo).

### 4. Alpaca Paper Trading (Dry-Run / Execute / TCA Sync)
Load credentials safely (never printed):
```bash
set -a && source ~/.config/alpaca/paper.env && set +a
```
- **Preview orders (safe dry-run, default):**
  ```bash
  uv run python -m quant_engine.alpaca_paper --dry-run
  ```
- **Submit orders to Alpaca Paper (`paper-api.alpaca.markets` only):**
  ```bash
  uv run python -m quant_engine.alpaca_paper --execute
  ```
- **Sync filled paper orders into DuckDB TCA ledger (`paper_fills_tca`):**
  ```bash
  uv run python -m quant_engine.alpaca_paper --sync-tca
  ```

### 5. Paper trading automático (GitHub Actions)
`.github/workflows/paper-trading.yml` ejecuta `quant_engine.auto_paper` cada día de mercado, hacia las 10:23 de Nueva York (11:23 en verano), con un segundo intento tres horas después:
1. Descarga los datos y repite el backtest V7 hasta el último cierre.
2. Compara la cuenta paper con la cartera del backtest. Solo envía órdenes si al menos un 2% de la cuenta está fuera de sitio: la primera vez, con cada señal mensual, si salta el freno de riesgo o si una orden falló.
3. Apunta en `output/paper_v7.csv` el valor de la cuenta al último cierre, junto al del backtest y SPY. La pestaña **Paper Ledger & TCA** lo muestra.
4. Guarda en `output/v7_signals.csv` las 50 acciones de cada señal mensual. Así un precio corregido más tarde no cambia una elección ya hecha ni provoca órdenes inútiles.

**Activarlo:** en GitHub, *Settings > Secrets and variables > Actions > New repository secret*, crea `APCA_API_KEY_ID` y `APCA_API_SECRET_KEY` con las claves **paper**. Sin ellas no hace nada.
**Probarlo sin órdenes:** *Actions > Paper trading > Run workflow*, con la casilla sin marcar.
**Pararlo:** *Actions > Paper trading > ⋯ > Disable workflow*. Las posiciones se quedan como estén.

Si una ejecución falla, abre un aviso en *Issues* y lo cierra cuando vuelve a funcionar. El repositorio es público, así que también lo son el valor de la cuenta paper y sus órdenes; las claves no.

### 6. Launch Visual Dashboard (Control Tower)
```bash
uv run streamlit run src/quant_engine/dashboard.py
```
**Refresh V7** and the Alpaca buttons download any data they need, so they also work on a fresh Streamlit Cloud container. The first time covers about 500 companies and takes several minutes.

**Deployed apps:** anyone with the URL can open the dashboard. If the Alpaca keys are in the app secrets, the Alpaca actions stay locked until you also add a password there:
```toml
DASHBOARD_PASSWORD = "a-long-random-password"
```

### 7. Datos sin sesgo de supervivencia
V7 usa las empresas que estaban en el índice en cada fecha, incluidas las que luego salieron o quebraron (ver [`reference/README.md`](src/quant_engine/reference/README.md)).

**La lista del índice se actualiza sola.** Al abrir el panel (una vez al día), al pulsar Refresh V7 y en cada ejecución automática, `index_update.py` descarga los miembros de hoy, que se usan para la cartera actual, y busca en la SEC la última cartera trimestral del ETF SPY, que completa el historial. También sigue los cambios de ticker y conserva los precios y dividendos de las empresas que salieron.

Las reglas de las 50 acciones y su listón se fijaron antes de la primera corrida: superar en Sharpe a SPY, a RSP y al 95% de 200 carteras al azar con las mismas reglas. **Superan a RSP, pero no a SPY, y quedan justo por debajo del 95% (94%).** No ajustes las reglas para que pasen: eso sería sobreajustar.

### 8. Run Anti-Leakage & Safety Test Suite
```bash
uv run pytest -v
```

## Ideas a futuro

- [Plan de inversión sencillo para Panamá](docs/ideas/panama.md): documentado, sin construir.

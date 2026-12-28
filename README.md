# Quant Alpha Engine V4 — Institutional Zero-Lookahead Research & Paper Trading

An auditable, strictly unlevered, zero-lookahead multi-asset quantitative trading engine combining:

- **Phase A (`AlphaEngine V4` — Survivorship-Bias-Free ETFs):** Core-Satellite allocation (`50%` inverse-63d-vol Growth Core `SPY`/`QQQ`/`GLD`, `50%` **HRP + Ledoit-Wolf** momentum Satellite Sleeve), hysteresis rank buffer (`rank_buffer=2`), `±2%` no-trade band, regime-adaptive volatility targeting (`14%` in `RISK_ON`, `10%` in `CAUTIOUS`), dynamic `IEF`/`SHY` safe harbor, FRED VIX stress brake (`VIX >= 30`), and daily risk circuit breaker (`VIX >= 35`, 20d vol `>= 2.5x`, or 60d drawdown `<= -12%`, 21-day cooldown).
- **Phase B (`EqualWeight_4Factor` — SEC EDGAR Point-in-Time Equities):** the 20 largest S&P 500 companies on each date (from the index holdings filed with the SEC, so no stock is chosen in hindsight), ranked by 4 orthogonal factors (`momentum_z`, `quality_z` from official SEC XBRL `filed_date <= t`, `value_z`, `low_vol_z`) with HRP sizing and dynamic `IEF`/`SHY` safe harbor. Under the **Iron Rule**, `EqualWeight_4Factor` beat `Purged_Ridge_ML` (21-day embargo) on OOS Sharpe (`0.68` vs `0.67`) and is the fixed model of the **V4 Combined 60/40 Portfolio** (the two are nearly tied, so it is not switched on every run). Result 2011-2026: `8.82%` a year, Sharpe `0.74`, below a plain 60/40 (`9.16%`, `0.81`). With 20 stocks picked today it showed `9.40%` and `0.79`: that gap was survivorship bias.
- **Execution (`alpaca_paper.py`):** the target is the portfolio the V4 backtest holds after the last close, taken from the same run, so the monthly signal, rank buffer, no-trade band, VIX brake, circuit breaker and `IEF`/`SHY` choice also apply to the orders. It refuses to order on old prices, without a recent VIX, or while earlier orders are still open.
- **Execution Safety:** Hardcoded `https://paper-api.alpaca.markets` (live trading URLs raise `RuntimeError`), no-short guard (never sells unheld symbols; clamps sells to `<= current_market_value`), `SELL`-first execution order, `--dry-run` default, and DuckDB TCA slippage ledger (`paper_fills_tca`).

---

## Arquitectura (Español / English)

1. **Datos Point-in-Time (`data/quant_market.duckdb`):** Precios ajustados (`yfinance`), macro (`FRED`: `VIXCLS`, `T10Y2Y`, `DFF`) y fundamentales oficiales de la **SEC EDGAR** indexados estrictamente por `filed_date` (nunca `period_end`). Ingresos, utilidades y flujo de caja se convierten a **12 meses móviles (TTM)**, porque un 10-Q trae cifras de 3, 6 o 9 meses y un 10-K de 12.
2. **Motor de Señales (`signals.py`, `optimizer.py`, `ml_alpha.py`):** Todas las funciones hacen slice duro `[:as_of_date]` — cero look-ahead bias verificado con pruebas unitarias bit-a-bit.
3. **Ejecución Segura (`alpaca_paper.py`):** Solo cuenta **Paper** de Alpaca. Bloquea cualquier URL live y nunca permite ventas en corto accidentales.
4. **Panel Visual (`dashboard.py`):** Control Tower de solo lectura en Streamlit para auditar backtests, señales, órdenes, TCA y stress tests.

---

## Quick Start — Copy-Paste Commands

### 1. Refresh Market, FRED & SEC EDGAR Data
```bash
uv run python -m quant_engine.data
uv run python -m quant_engine.bootstrap
```
SEC ratios are stored in `sec_edgar_fundamentals_ttm` and `sec_edgar_fundamentals_sp500_ttm`. The older tables without the `_ttm` suffix mix quarterly and annual figures and are no longer read.

### 2. Run Full V4 Backtest & Final Tearsheets
```bash
uv run python -m quant_engine.pipeline
uv run python -m quant_engine.ml_alpha
```
Outputs are saved in `output/`:
- `output/v4_final_tearsheet.md` & `output/v4_final_equity_curve.png`
- `output/v4_portfolio.json` (what the paper orders aim for)
- `output/monthly_order_sheet.md` & `output/monthly_order_sheet.json` (ETF engine)

### 3. Run 4-Part Institutional Stress Tests
```bash
uv run python -m quant_engine.stress_suite
```
Generates `output/stress_test_report.md` (Timing Luck, Tx Cost Stress, Survivorship Bias, and 1,000-path Block-Bootstrap Monte Carlo).

### 4. Alpaca Paper Trading (Dry-Run / Execute / TCA Sync)
Load credentials safely (never printed):
```bash
set -a && source ~/.config/alpaca/paper.env && set +a
```
- **Preview orders (safe dry-run, default):**
  ```bash
  uv run python -m quant_engine.alpaca_paper --mode combined --dry-run
  ```
- **Submit orders to Alpaca Paper (`paper-api.alpaca.markets` only):**
  ```bash
  uv run python -m quant_engine.alpaca_paper --mode combined --execute
  ```
- **Sync filled paper orders into DuckDB TCA ledger (`paper_fills_tca`):**
  ```bash
  uv run python -m quant_engine.alpaca_paper --sync-tca
  ```

### 5. Paper trading automático (GitHub Actions)
`.github/workflows/paper-trading.yml` ejecuta `quant_engine.auto_paper` cada día de mercado, hacia las 10:23 de Nueva York (11:23 en verano), con un segundo intento tres horas después:
1. Descarga los datos y repite el backtest V4 hasta el último cierre.
2. Compara la cuenta paper con la cartera del backtest. Solo envía órdenes si al menos un 2% de la cuenta está fuera de sitio: la primera vez, con cada señal mensual, si salta el freno de riesgo o si una orden falló.
3. Apunta en `output/paper_account.csv` el valor de la cuenta al último cierre, junto al del backtest y SPY. La pestaña **Paper Ledger & TCA** lo muestra.

**Activarlo:** en GitHub, *Settings > Secrets and variables > Actions > New repository secret*, crea `APCA_API_KEY_ID` y `APCA_API_SECRET_KEY` con las claves **paper**. Sin ellas no hace nada.
**Probarlo sin órdenes:** *Actions > Paper trading > Run workflow*, con la casilla sin marcar.
**Pararlo:** *Actions > Paper trading > ⋯ > Disable workflow*. Las posiciones se quedan como estén.

Si una ejecución falla, abre un aviso en *Issues* y lo cierra cuando vuelve a funcionar. El repositorio es público, así que también lo son el valor de la cuenta paper y sus órdenes; las claves no.

### 5. Launch Visual Dashboard (Control Tower)
```bash
uv run streamlit run src/quant_engine/dashboard.py
```
The dashboard buttons download any data they need, so they also work on a fresh Streamlit Cloud container. The first **Refresh V6** or **Refresh V7** covers about 500 companies and takes several minutes.

**Deployed apps:** anyone with the URL can open the dashboard. If the Alpaca keys are in the app secrets, the Alpaca actions stay locked until you also add a password there:
```toml
DASHBOARD_PASSWORD = "a-long-random-password"
```

### 6. V7: S&P 500 sin sesgo de supervivencia / Unbiased S&P 500
```bash
uv run python -m quant_engine.sp500_v7_pit
```
V7 usa las empresas que estaban en el índice en cada fecha, incluidas las que luego salieron o quebraron (ver [`reference/README.md`](src/quant_engine/reference/README.md)). Requiere los datos de **Refresh V7**.

**La lista del índice se actualiza sola.** Al abrir el panel (una vez al día) y al pulsar Refresh V6 o V7, `index_update.py` descarga los miembros de hoy, que se usan para la cartera actual, y busca en la SEC la última cartera trimestral del ETF SPY, que completa el historial. También sigue los cambios de ticker y conserva los precios y dividendos de las empresas que salieron.

| 2017-2026 | CAGR | Sharpe | Max Drawdown |
| :--- | :---: | :---: | :---: |
| V7 | 12.98% | 0.67 | -33.7% |
| SPY | 14.47% | 0.73 | -33.7% |
| RSP (partes iguales) | 11.50% | 0.58 | -39.0% |
| V5 | 8.13% | 0.51 | -26.3% |
| V6 | 7.21% | 0.45 | -26.5% |

Todas usan las empresas que estaban en el índice en cada fecha. Con las de hoy, V6 aparentaba un 12.18%.

Las reglas y el listón de V7 se fijaron antes de la primera corrida: superar en Sharpe a SPY, a RSP y al 95% de 200 carteras al azar con las mismas reglas. **V7 supera a RSP, pero no a SPY, y queda justo por debajo del 95% (94%).** No ajustes las reglas para que pase: eso sería sobreajustar.

### 7. Run Anti-Leakage & Safety Test Suite
```bash
uv run pytest -v
```

# Long-Only Quant Baseline · 只做多量化基线

[English](#english) | [中文](#中文)

A market-agnostic, long-only (buy / sell, no shorting) research and paper-trading framework, developed on bitbank BTC/JPY and designed to be re-calibrated for US equities and China A-shares.

一个与市场无关的只做多（只买入/卖出，不做空）量化研究与模拟交易框架。以 bitbank 比特币/日元为第一个实例开发，设计上可通过配置迁移到美股与 A 股。

> Research and paper trading only. Not investment advice. No real orders are ever sent.
> 仅用于研究与模拟交易，不构成投资建议，系统不会发送任何真实订单。

---

## English

### Highlights
- **One code path for research and paper trading.** Signal → policy → market rules → broker. The backtest and the live paper runner share every layer except the broker, so "the live version behaves differently from the research" cannot happen silently.
- **Markets are configuration, not code.** Fees, lot sizes, T+1 settlement, price limits, trading calendar and bar frequency live in `baseline/markets/*.json`. Crypto, US stock and China A-share specs are included; A-share rules (T+1, limit-up/limit-down, 100-share lots, stamp duty on sells, 5 CNY minimum commission) are covered by tests.
- **Evidence-driven research, including negative results.** Two short-horizon ideas were tested on 12.3 M real trades and rejected with numbers before a strategy was accepted.
- **Reproducible.** An automated test re-runs the 2019–2026 walk-forward study through the framework and must match the research script (parameters per year, return, Sharpe, drawdown, trade count).

### Research path

| Step | Question | Data | Result |
|---|---|---|---|
| R01 | Which signals predict bitbank BTC/JPY over 1–60 min? | 1.54 M one-minute bars built from 12.3 M bitbank trades + Binance BTCUSDT | Binance lead/lag and the bitbank premium are real and stable 2024–2026 (rank IC 0.13–0.24 at 1–5 min). Candle-only features ≈ 0. |
| R02 | Is the predicted move large enough to trade as a taker? | Walk-forward LightGBM | **No.** Even the top 0.1 % of predictions move only 2–4 bps vs ≈ 21 bps taker round-trip cost. |
| R03 | Can maker (0 % fee) orders monetise it? | Trade-by-trade simulation, conservative trade-through fills, random-entry control | **No (lower bound).** All 24 settings lose 2.4–8.6 bps/trade; the signal beats random entry by 3–4 bps but adverse selection costs more. |
| R04 | What works at 4 h – days? | Hourly bars 2024–2026 | Only slow, volatility-normalised trend following looked robust. |
| R05 | Does slow trend hold up over a full cycle? | Binance BTCUSDT 1h × USD/JPY, 2017–2026 | **Yes** (below). |

### Result: slow trend, long/flat, BTC/JPY
Signal `sr = 30-day log return / (7-day hourly volatility × √L)`; buy above +0.25, sell below −0.25, hold in between. Costs 22 bps per round trip; execution one bar after the signal. Parameters for each year are chosen **only from data before that year**.

| | Strategy (walk-forward) | Buy & hold |
|---|---|---|
| Total return 2019–2026 | +2,576 % | +1,579 % |
| Sharpe (hourly, annualised) | **0.96** | 0.57 |
| Max drawdown | **−51 %** | −72 % |
| Trades in 8 years | 90 | – |

| Year | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026* |
|---|---|---|---|---|---|---|---|---|
| Strategy | +102 % | +170 % | +33 % | −29 % | +120 % | +123 % | −3 % | +9 % |
| Buy & hold | +92 % | +282 % | +78 % | −59 % | +173 % | +147 % | −7 % | −50 % |

\*to 2026-12-05. Robustness: every banded parameter combination (look-back 3–30 days, band 0.25–1.0) has Sharpe 0.41–0.88 over 2018–2026 vs 0.25 for buy & hold. The strategy gives up part of bull markets and avoids most of the large declines.

**Limitations.** Long history uses Binance BTCUSDT × USD/JPY as a proxy for BTC/JPY; ~10 trades per year means wide statistical uncertainty; drawdowns are still deep; past performance does not guarantee future results.

### Repository layout
```
baseline/                  framework (all strategy logic)
  markets/*.json           market specs: crypto_bitbank, us_stock, cn_ashare
  data.py                  unified bar format + adapters (bitbank API, Binance×FX, CSV)
  signals.py               signal registry (trend_volnorm)
  policy.py                hysteresis band, full / vol-target sizing, multi-asset allocation
  constraints.py           market rules -> executable orders (halt, limits, T+1, lots, cash)
  engine.py                account + backtest event loop
  harness.py               grid, walk-forward selection, cost x2, buy & hold
  paper.py                 hourly paper trading on bitbank public data
  tests.py                 acceptance tests (23 checks)
BTC_JPY_5min_ML/research/  research scripts R01–R05
BTC_JPY_5min_ML/fetch_*.py data download (bitbank trades, Binance Vision, FRED USD/JPY), recorder.py (order book)
trade_ops/desk.py          paper trading ledger (SQLite) used by the paper runner
docs/LONG_ONLY_BASELINE.md design document (Chinese)
```

### Run it (Windows, Python 3.13)
```
setup.cmd
.venv\Scripts\python.exe BTC_JPY_5min_ML\fetch_binance.py --interval 1h --start-month 2017-08
.venv\Scripts\python.exe BTC_JPY_5min_ML\fetch_fx.py
.venv\Scripts\python.exe -m baseline.tests          # 23 checks incl. the walk-forward reproduction
.venv\Scripts\python.exe -m baseline.paper --once   # one paper decision with a reason in the log
```
R01–R03 additionally need `fetch_trades.py` and `fetch_binance.py --interval 1m --start-month 2024-01`. Market data is not stored in the repository.

Data sources: bitbank public API, Binance Vision public data, FRED DEXJPUS.

---

## 中文

### 亮点
- **研究与模拟盘共用同一套代码**：信号 → 仓位策略 → 市场规则 → 撮合。回测和模拟盘只有"撮合"这一层不同，不会出现"实盘和研究不一致"却没人发现的情况。
- **市场差异只写在配置里**：手续费、交易单位、T+1、涨跌停、交易日历、K线频率都在 `baseline/markets/*.json`。已包含加密货币、美股、A 股三份配置；A 股规则（T+1、涨跌停、100 股整手、卖出印花税、最低佣金 5 元）有自动化测试覆盖。
- **用数据说话，包括否定的结论**：在接受最终策略之前，先用 1,230 万笔真实成交数据检验并否定了两个短线方向。
- **可复现**：自动化测试会用框架重跑 2019–2026 年前推验证，逐年参数、收益、夏普、回撤、交易次数都必须与研究脚本一致。

### 研究过程

| 步骤 | 问题 | 数据 | 结论 |
|---|---|---|---|
| R01 | 什么信号能预测 bitbank 比特币 1–60 分钟走势？ | 由 1,230 万笔逐笔成交构建的 154 万根 1 分钟K线 + Binance BTCUSDT | Binance 领先信号和 bitbank 溢价真实存在，2024–2026 三年稳定（1–5 分钟排序相关系数 0.13–0.24）；只用K线的指标几乎没有预测力。 |
| R02 | 预测幅度够不够吃单交易？ | 前推 LightGBM | **不够**：最强的 0.1% 信号也只对应 0.02–0.04% 的变动，而吃单往返成本约 0.21%。 |
| R03 | 挂单（0 手续费）能否赚到？ | 逐笔成交模拟，保守成交规则，随机入场对照 | **不能（保守下限）**：24 组参数全部亏损，每笔亏 0.024–0.086%。信号比随机入场好 0.03–0.04%，但挂单的逆向成交损失更大。 |
| R04 | 持有数小时到数天的策略呢？ | 2024–2026 小时线 | 只有慢速、按波动率标准化的趋势跟随看起来稳健。 |
| R05 | 慢速趋势在完整牛熊周期中成立吗？ | Binance BTCUSDT 小时线 × 美元兑日元，2017–2026 | **成立**（见下）。 |

### 结果：慢速趋势，满仓/空仓，比特币/日元
信号 `趋势强度 = 30 天对数收益 / (7 天小时波动率 × √L)`；高于 +0.25 买入，低于 −0.25 卖出，中间保持不动。往返成本 0.22%，信号后一根K线成交。**每一年的参数只用该年之前的数据选出。**

| | 策略（前推验证） | 一直持有 |
|---|---|---|
| 2019–2026 总收益 | +2,576% | +1,579% |
| 夏普比率 | **0.96** | 0.57 |
| 最大回撤 | **−51%** | −72% |
| 8 年交易次数 | 90 | – |

逐年结果见上方英文表格。稳健性：所有带"不动区间"的参数组合（回看 3–30 天、阈值 0.25–1.0）在 2018–2026 年的夏普都在 0.41–0.88 之间，一直持有为 0.25。策略会少赚一部分牛市涨幅，但避开了大部分大跌。

**局限性**：长历史用 Binance BTCUSDT × 美元兑日元近似比特币/日元；每年只交易约 10 次，统计不确定性大；回撤仍然很深；历史表现不代表未来。

### 运行方法
见上方英文 "Run it" 部分。行情数据不放在仓库中，可用 `BTC_JPY_5min_ML/fetch_*.py` 重新下载。设计文档：`docs/LONG_ONLY_BASELINE.md`。

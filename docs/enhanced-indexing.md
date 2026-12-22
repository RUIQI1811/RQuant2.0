# 组合优化（增强指数）

2026-12-21 从 README 移来。结构化风险模型的增强指数回测只有年化 11.6%、Sharpe 0.66，不用于实盘（见 `docs/PROJECT_STATUS.md`）。


`--strategy enhanced-indexing`（或配置 `backtest.strategy`）改用 Qlib 的增强指数组合优化代替等权 top50：

```bash
rquant report RUN_ID --strategy enhanced-indexing
```

- 风险模型（`risk_model`，命令行 `--risk-model`）：
  - `structured`（默认）：结构化风险模型（`rquant.qlib_ext.riskmodel`）。因子是申万一级行业哑变量（按时点归属，
    当日没有申万归属的股票归入 `industry_unknown`），加上用 `barra_cne6` 描述符合成的 19 个 CNE6 风格因子
    （size、beta、动量、残差波动、流动性、价值、盈利、杠杆、成长、股息等，组成见 `CNE6_STYLES`）。
    - 标准化：每个描述符按日截在 1%/99% 分位，按流通市值加权均值为 0、等权标准差为 1；风格取其描述符均值后
      再标准化，缺失记为 0。
    - 因子收益：每天把股票收益对前一日暴露做横截面回归，权重为流通市值的平方根。
    - 协方差和特质风险：因子协方差是过去 `risk_lookback_days` 天因子收益的指数加权协方差，半衰期
      `risk_half_life`（默认 90 天）；特质风险是回归残差的同口径加权均方。
    - 用法：先为回测的股票池建好 `barra_cne6` 因子库（例如 `rquant --universe sh_main factors build
      --factor-set barra_cne6`）。
    - 偏离上限：通过 Qlib 优化器的 `f_dev` 限制组合相对基准的主动暴露。每个行业的主动权重不超过
      `industry_deviation`（默认 3%），size 主动暴露不超过 `size_deviation`（默认 0.2 个标准差），
      其他风格不超过 `style_deviation`（默认不限）。
  - `statistical`：Qlib `StructuredCovEstimator`（`risk_factors` 个 PCA 统计因子）拟合当日股票池过去 240 个交易日的
    日收益，收益按股票截在 2.5%/97.5% 分位，与 Qlib `examples/portfolio/prepare_riskdata.py` 一致；停牌日价格沿用，
    复牌日计入跨停牌的涨跌。PCA 因子没有行业、市值含义，不能限制行业和市值暴露。
- 基准：当日股票池按流通市值（参考数据 `daily_basic` 的 `circ_mv`）加权，csi300、main、sh_main 都适用；
  报告里对比的基准收益仍是 `data.benchmark`。
- 优化：Qlib `EnhancedIndexingOptimizer`，最大化相对基准的预期收益减去 `risk_aversion` 倍跟踪方差；只做多、满仓，
  每只股票偏离基准不超过 `benchmark_deviation`（默认 1%），每次调仓总换手不超过 `turnover_limit`（默认 0.2）。
  投资比例 `risk_degree` 默认 0.95，其余留作现金应对费用和整手取整。前一日无成交量的股票保持原权重。
- 参数在 `backtest.enhanced_indexing`；`topk`、`n_drop` 在这种模式下不用，`rebalance_days` 照常生效。
- 需要参考数据（`rquant data build-reference`），以及 `ecos` 和 `scikit-learn`（已写入依赖，旧环境需重新
  `pip install -e ".[dev]"`）。
- 每次调仓的股票池大小、持股数、换手、主动份额和事前年化跟踪误差写在 `optimizations.parquet`，报告里有平均值。
  结构化模型还记录最大的行业主动权重和 size 主动暴露；求解失败的调仓保持原持仓（空仓时改持基准权重），次数也在报告里。

小账户注意：增强指数通常持有上百只、单只权重很低，100 万初始资金下整手取整会让实际持仓偏离优化结果，
可以把 `backtest.initial_capital` 调大再比较。

两种口径的 LGB walk-forward 对比（2013-2026，净收益，换手为年化双边成交额 / 账户市值）：

| 因子集 | 标签 | 组合 | 年化 | 夏普 | 最大回撤 | 年换手 | 年成本 | run |
|---|---|---|---:|---:|---:|---:|---:|---|
| Alpha158 | 1d | 每日最多换 5 只 | 19.5% | 0.86 | -48.5% | 51 | 3.8% | `20261023T094024Z-2c596001` |
| Alpha158 | 1d | 每 5 日全量换 top50 | 18.8% | 0.83 | -48.6% | 72 | 5.4% | `20261023T094024Z-2c596001-top50-every5` |
| Alpha158 | 5d | 每 5 日全量换 top50 | 14.8% | 0.71 | -49.3% | 59 | 4.4% | `20261024T200621Z-88ba61b4` |

`-top50-every5` 目录只复制了原 1d 运行的预测，用新组合重新回测。

`report` 自身也会创建 `runs/report/<report-run-id>/run.json`，记录所用的组合参数、预测文件哈希和 Qlib
指纹；失败时状态为 `failed`。回测产物仍写回滚动训练的运行目录，同一 `RUN_ID` 重跑会覆盖上一次的回测产物，
对应 walk-forward `run.json` 中的 `report_run_id` 指向最近一次报告运行：

```text
runs/walk-forward/<run-id>/
├── backtest.json
├── portfolio.parquet
├── positions.parquet
├── trades.parquet
├── trade_indicators.parquet
├── optimizations.parquet      # 仅 enhanced-indexing
├── signal_ic.parquet
├── signal_analysis.json
├── backtest_mlflow/           # 本次报告的 recorder：pred/label、sig_analysis/、portfolio_analysis/
├── report.json
└── report.md
```

收益指标全部由 `qlib.contrib.evaluate.risk_analysis` 计算（传 `N=252`，一年按 252 个交易日折算；Qlib 自己的默认是 238），写在 `backtest.json.metrics`：

- `net_return_compounded`（mode `product`）：报告的主口径。年化 = 期末净值 ^ (252 / 天数) − 1，最大回撤按净值算；
- `net_return`（Qlib 默认 mode `sum`）：年化 = 日均收益 × 252，回撤按日收益累加曲线算（Qlib 的默认累加方式）；
  其中 `information_ratio` = 日均 / 日标准差 × √252，就是报告里的夏普；
- `benchmark_return(_compounded)`：基准的同样两种口径；
- `excess_return_with_cost` / `excess_return_without_cost`：与 `PortAnaRecord` 同定义的超额收益（mode `sum`）。
  `PortAnaRecord` 自己按 238 天算的那份记在 `backtest_mlflow/` 里，报告不用。

和之前的报告相比，回测本身（成交、持仓、每日收益）和复利年化、夏普都不变；`report.md` 的表把复利口径和
Qlib 默认的累加口径并列。

`report` 还会用 Qlib `SigAnaRecord` 计算模型预测的 IC：每个预测日把分数与模型训练用的标签（下一开盘起的 1d/5d
收益）做截面 Pearson（IC）和 Spearman（Rank IC）相关；ICIR 为日均值除以标准差，不年化。逐日结果在
`signal_ic.parquet`，全期与分年汇总在 `signal_analysis.json` 和 `report.md`。
`report.md` 也会列出全期平均 gain 占比最高的 30 个因子，以及从未被使用的因子数。

只想比较模型、不跑回测时，用 `--signal-only`：只运行 `SigAnaRecord`（记录在 `<run>/signal_mlflow/`），
写出 `signal_ic.parquet`、`signal_analysis.json` 并重新生成 `report.md`（目录里没有回测结果时只含 IC 与因子重要性）：

```bash
rquant report RUN_ID --signal-only
```

`report.json` 与 `report.md` 会同时包含按自然年汇总的稳定性表。策略年度收益按每日净收益
`return - cost` 复利计算，并与同期沪深 300 基准比较；表中还会列出年度超额收益、最大回撤、
日均换手、年度累计换手和现金交易成本。最后一个年份若只覆盖部分年度，应结合表中的起止日期解读。

检查：

```bash
python -m json.tool runs/walk-forward/RUN_ID/backtest.json
python -m json.tool runs/walk-forward/RUN_ID/report.json
sed -n '1,240p' runs/walk-forward/RUN_ID/report.md
```

重点核对：

- `backtest.json.status` 是否为 `complete`；
- 回测日期是否覆盖预期预测期；
- `terminal_liquidation.complete` 是否为 `true`；
- 如未完成期末清仓，检查 `unliquidated_instruments`；
- 收益、基准、成本、换手和交易数量是否合理；
- 年度收益是否稳定、是否持续跑赢基准，以及回撤、换手和成本是否集中在少数年份；
- `trades.parquet` 与 `positions.parquet` 是否能解释组合变化。

# RQuant2.0 项目进度（共享记忆）

最后更新：2026-12-08（美西时间）。

这份文件是 Claude 和 GPT/Codex 等 agent 共同读取的项目进度。规则见文末「怎么维护」。
研究口径、目录职责和安全边界以 `agent.md` 为准；本文件只记录「现在做到哪了」。

## 1. 项目和机器

- 基于 qlib 的 A 股日频量化系统。流程：`doctor` → `data sync`（Tushare）→ `data build-qlib` →
  `factors build/validate` → `walk-forward` → `report`。
- **计算机器（2026-12-08 起）**：家里的 Windows 台式机，项目在 `F:\项目\RQuant2.0`（新机 D 盘是 U 盘）。
  AMD Ryzen 9 9950X3D（16 核 32 线程），64 GB 内存（2 × 32 GB DDR5，空闲时约 43 GB），NVIDIA RTX 5070 Ti 16 GB 显存，
  F 盘约 1.9 TB（剩 1.8 TB）。内存不再是瓶颈，跑 walk-forward、神经网络或多个任务并行前不必再专门查空闲内存；
  同时开多个大任务时仍看一眼。本文件和其他文档里的 `D:\自己瞎搞\RQuant2.0` 指旧机器，在新机上换成 `F:\项目\RQuant2.0`。
  搭建步骤见 `docs/new-windows-machine.md`。
- 旧机器：ROG Zephyrus G16 笔记本（24 线程，16 GB 内存，空闲常不足 1 GB，walk-forward 和 NN 要至少 6 GB 空闲），已不再使用。
- 旧机器的主 checkout（`D:\自己瞎搞\RQuant2.0`）从 2026-11-08 起在 `main` 上。2026-12-08 按用户要求清理：`git gc`（.git 从 72 GB 降到 3 MB）、
  删掉没推送的 `local/jkp153`、`codex/rquant-subagent-rules` 本地 WIP 提交、旧 stash 和未跟踪的 china_anomalies/jkp406 代码（用户说都不要了）。2026-11-17 清理了旧 worktree（`D:\自己瞎搞\RQuant2.0-*`、`rq-bppikk`、
  `.claude\worktrees` 和 `reports\*\worktree`，送进回收站）；它们独有的未提交文件保存在 `runs\_worktree-leftovers\<名字>\`。
  跑某个未合并 PR 的代码用 worktree + `PYTHONPATH=<worktree>\src` + `--root D:\自己瞎搞\RQuant2.0`。
- Mac 用来讨论和审阅，不跑重任务。
- 用户在美西时间（UTC-8）。A 股时间是北京时间，两者相差 16 小时；给用户写时间时注明时区。
- 用户用中文交流。

## 2. 默认设置（实际在用的，和 `config/default.yaml` 不完全一样）

| 项 | 实际在用 | `config/default.yaml` 当前值 |
| --- | --- | --- |
| 因子集 | `jq240`（233 列） | `jq240` |
| 股票池 | `sh_main`（沪市主板 60 开头，逐日剔除 ST 和上市不满 60 个交易日） | `csi300`，运行时加 `--universe sh_main` |
| 模型 | LightGBM，1 日标签（下一开盘到再下一开盘） | 同 |
| 组合 | 每天调仓 TopkDropout：研究用 top50 每天最多换 5 只；实盘 top30 每天最多换 3 只 | top50、每 5 天全部重置（`n_drop 50`、`rebalance_days 5`） |

非 csi300 股票池的因子库在 `data/factors-<universe>/`（如 `data/factors-sh_main/jq240`）。

## 3. 因子库

- 全部 12 个公式库都用 KunQuant 实现（PR #17/#18/#19 已合并）：`qlib_alpha158`、`qlib_alpha360`、`wq_alpha101`、`gtja191`、
  `talib`、`china_chars`、`size_value_china`、`jq240`、`oap`、`barra_cne6`、`tushare_tech`、`jkp153`；另有选择型 `oap_jq_cnc`（254 列）。
- 按收益挑选的因子集（Hquality、recent、recent_sh_main、remove_duplicates）已按用户要求删除，以后也不要再按收益挑因子。
- 接入新因子集的步骤见 `docs/adding-factor-sets.md`。
- GPT/Codex 做的、还没合并的：`jkp406`（PR #25，364 列；362 列版本在 sh_main 上 2022 年以后 Sharpe 0.93，364 列版本因内存不足没建完），
  `china469_pit`（PR #27，18 列，单独回测很弱：全期 7.0%/0.39）。

## 4. 回测结论（sh_main，jq240，LGB 1d，2013-01 至 2026-10-21）

基准 run：`runs/walk-forward/20261027T202921Z-41fb3dde`（top50 每日换 5 的报告在 `...-top50-drop5`）。
qlib 原生化后的同一结果：`20261101T210410Z-aada1bdd`（预测逐位相同，带 feature importance）。

- top50 每天最多换 5 只：年化 39.0%，Sharpe 1.26，最大回撤 -46%；2022 年以后 28.8%/1.03/-35.5%。
- 每天调仓在 13 个因子集上都好于每 5 天全部重置；用 5 日模型配每 5 天调仓是备选（2022 年以后 0.87 对 1.03）。
- top30 到 top50 差不多，top10 明显更差。
- 2022 年以后 Sharpe：jq240 1.03 最好，其次 size_value_china 0.91、oap 0.90、gtja191 0.89、oap_jq_cnc 0.89。
- DoubleEnsemble 40.9%/1.30，和 LGB 的差别在噪声内，而且慢 8 倍；GRU 29.7%/1.07、ALSTM 28.4%/1.01 都不如 LGB。保留 LGB。
- 结构化风险模型（申万一级行业 + CNE6 风格）的指数增强只有 11.6%/0.66，不用。
- **实盘口径**（20 万、top30、每天最多换 3 只、最低佣金 5 元）：2022 年以后 32.7%/1.12/-35.1%；最低佣金每年拖累约 1%。
- 风险提示：2022 年以后的收益主要来自 2025 年；Sharpe 的标准误约 ±0.45；没有计冲击成本。

## 5. 实盘（国金证券，PR #28 已于 2026-11-17 合并；2026-11-13 起用 PTrade）

- **2026-11-11 起迁到 PTrade**（策略跑在券商服务器上，不用开电脑）。说明在 `ptrade/README.md`。
  研究模块对账已通过（2026-11-12）：用 2026-11-10 数据打分，top30 与 QMT 11-11 实盘的 `live.top30` 同一组股票。
  实盘策略 `ptrade/generated/jq240_ptrade_live.py`：08:00 打分，09:21 竞价卖出和买入，下单规模与 QMT 同一份代码，
  默认 `LIVE_DRY_RUN = True`。固定资产在三季报里取 `total_fixed_asset`（`fixed_assets` 为空）。
  **2026-11-13（周五）起由 PTrade 真实下单，QMT 不再启动。** 第一天 08:00 打分时前一天日线还没到，09:10 重试才成功，
  09:21 竞价卖 3 买 4；之后加了 21:00 和 08:00–09:00 多次重试。
  2026-11-16（周一）没有下单（原因未确认）。11-17 09:21 竞价卖 3 买 3，09:25 全部成交；PTrade 前一天日线 09:10 后才到，打分 09:18 才完成。之后改成：打分存进 `g`（重启不丢）、早上先抽查日线再打分（约 4 分钟）、09:00 起每两三分钟重试、09:23 补一次竞价、开盘后补单到 09:50。用户 11-17 起换用新交易 JQ2.0。以下是 QMT 的记录。

- miniQMT/xtquant 外接在关停，大 QMT 内置 Python 从 2026-10-23 起禁止读写文件和联网，所以整个策略（因子计算 + numpy 版 LightGBM 打分）
  打包成一个文件粘贴进 QMT 内置 Python 3.6 运行。源码在 `qmt/`，说明在 `qmt/README.md`（PR #28，已合并）。
- 模型：2026 年窗口（训练 2023-01-03 至 2025-12-30）导出到 `qmt/models/lgb_jq240_sh_main.json`，只有 8 棵树，很多股票同分，同分按代码排序。
- 一致性核对已通过（2026-11-05）：2026-10-21 的 top30/top50 和回测完全相同，排序相关系数 0.997。
  QMT 没有折旧摊销数据（EBITDA 实际是 EBIT），这两个因子重要性约 0.1%，可以接受。
- 实盘脚本：Windows 上 `D:\自己瞎搞\RQuant2.0\qmt_jq240_live.py`（由 `qmt/generated/jq240_live.py` 复制）。
  `LIVE_DRY_RUN = True` 只打印，`False` 真实下单。账号只在 QMT 编辑器里填，不进仓库。
- **2026-11-06 第一次实盘**：北京时间 13:00:27 下了 28 笔买单，全部成交，成本 113,388 元，剩约 3.6 万现金；
  603124、603986 一手超过单只额度，没买。当天是临时把下单时间改成 13:00 跑的。
- **接下来**：从 2026-11-09（周一）起，每个交易日北京时间 09:00 前（美西前一天 17:00 前）以「实盘交易」模式启动，
  09:30:05 卖、09:30:25 买，10:00 以后不再下单，每天只下一次。启动前要确认下单时间已改回 `093005` / `093025` / `100000`。
  计划先跑两周，再和回测对比。
- 每天第一次运行会先补最近 10 天日线；最新一天不到约 90% 的股票有日线就报 `live.error`、不下单。
- QMT 日志：`D:\国金证券QMT交易端\userdata\log\XtClient_FormulaOutput_YYYYMMDD.log`（GBK 编码）。
- 硬规则：没有用户明确确认，任何 agent 都不能下真实订单或改 `LIVE_DRY_RUN`。
- 2026-11-17 用户要求：交给他的 PTrade 实盘文件（Windows 的 `ptrade_jq240_live.py`）直接改好 `LIVE_DRY_RUN = False`，不用他自己改；仓库里的生成文件仍保持 `True`。

## 6. 打开的 PR

| PR | 内容 | 状态 |
| --- | --- | --- |
| #32 | jq240 LightGBM 调参（IC 早停、排名标签、`--seed`、多 run 平均）和季度重训 | 草稿 |
| #25 / #27 | GPT 做的 jkp406 / china469_pit | 草稿 |
| #26 | Codex 子智能体分工规则（文档） | 草稿 |
| #15 | RD-Agent 修复 | 用户要求先不合并 |

已合并的重要 PR：#28（2026-11-17，QMT 和 PTrade 实盘：`qmt/`、`ptrade/`）、#33（2026-11-17，J Law 规则型策略回测，结果为负，不用于实盘）、#29（2026-11-08，qlib 原生化：walk-forward 用 RollingGen + TrainerR + RollingEnsemble，模型写成
`src/rquant/workflow/workflows/` 下的 qrun YAML，报告用 PortAnaRecord、年化按 252 天；另有 DoubleEnsemble、qlib PyTorch 模型、
`report --signal-only`、`report --strategy enhanced-indexing` 和结构化风险模型）、#30（本文件）、#22（oap_jq_cnc、默认因子集 jq240）、#23（`scripts/analysis/window_metrics.py`，从已保存的 run 算任意时间段指标）、
#24（`AGENTS.md` 和 `docs/adding-factor-sets.md`）。

## 7. 其他结论

- RD-Agent 自动挖因子能跑通（WSL2 + 通义千问，PR #14 已合并），三次运行只重新发现了 Alpha158 类因子，暂停。
- FinRL 不建议用；以后要试强化学习，用 qlib.rl。
- 日内数据：Tushare `stk_mins` 足够做沪深 300 分钟级研究，还没开始。
- J Law 策略（美股波段冠军，放量突破 + 紧止损 + 每笔风险 0.3%）没有公开的机械规则，PR #33（已合并）把他公开讲过的原则改写成 16 条规则
  （每条注明是原话还是近似，见 `docs/jlaw-rules.md`），用 `scripts/analysis/jlaw_backtest.py` 在 canonical 日线上回测。
  sh_main、25 万、2013-01-04 至 2026-10-21（run `runs/jlaw/20261114T132653Z`）：base 年化 -5.5%、Sharpe -0.76、最大回撤 -53%；
  2022 年以后 -5.8%/-0.78/-24.5%；6 个变体（回调买点、去掉大盘过滤、不加仓、去掉 beta、每笔风险 0.5%）全部为负。
  胜率约 13%，盈利平均 +5R、亏损平均 -1.1R，四分之三的交易被止损打掉。
  放宽止损（run `runs/jlaw/20261114T135300Z`）好一些但仍为负：3 倍 ATR（5%–15%）全期 -0.4%/-0.08/-23.6%，2022 年以后 -0.5%/-0.19；
  2 倍 ATR -1.7%/-0.32；固定 8% -1.1%/-0.17；2 倍 ATR + 50 日 EMA 出场 -1.8%/-0.33。平均仓位只有 6%–9%。不用于实盘。
- `report` 会覆盖原 run 目录；换参数重跑报告前先复制目录（如 `<run>-top30-drop3`）。

## 怎么维护

- 项目状态变化时（PR 合并或关闭、新的回测结论、实盘操作或参数改变、默认设置改变），完成任务的 agent 要在同一个 PR 里更新本文件，
  并改「最后更新」日期。
- 只写当前状态和结论，不写过程；旧内容过时就直接改掉或删掉。
- 每条结论写清楚口径（股票池、因子集、模型、组合、时间段）和 run id。
- 不写 token、账号、密码、资金账号或持仓明细。

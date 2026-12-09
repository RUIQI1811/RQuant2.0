# RQuant2.0 项目进度（共享记忆）

最后更新：2026-12-09（美西时间）。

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
| 因子集 | 研究用 `jq240`（233 列）；实盘是 jq240 和 size_value_china 两个 LightGBM 的合并分 | `jq240` |
| 股票池 | `main`（沪深主板 60/000/001/002/003，逐日剔除 ST 和上市不满 60 个交易日；2026-11-19 以前是沪市主板 `sh_main`） | `csi300`，运行时加 `--universe main` |
| 模型 | LightGBM，1 日标签（下一开盘到再下一开盘） | 同 |
| 组合 | 每天调仓 TopkDropout：研究和实盘都是 top50 每天最多换 5 只（2026-11-23 以前实盘是 top30 换 3） | top50、每 5 天全部重置（`n_drop 50`、`rebalance_days 5`） |

LightGBM 训练从 2026-11-20 起用 16 线程（`num_threads: 16`，以前是 8）：只改浮点求和顺序，结果会有零点零几的差别，不是系统性变化；之前的回测都是 8 线程。实盘模型是导出的固定树，不受影响。

用户 2026-11-19 要求：以后的回测都从 2020 年开始（`walk-forward --first-year 2020`，2020 年模型用 2017 至 2019 年训练；因子库仍全期建）。
用户 2026-11-19 要求：以后研究只考虑沪深主板（`main` 股票池，60 + 000/001/002/003），不再拿 `sh_main` 做对比；实盘从 2026-11-23 起是 `main` 上 jq240 + size_value_china 合并版。

非 csi300 股票池的因子库在 `data/factors-<universe>/`（如 `data/factors-sh_main/jq240`）。

## 3. 因子库

- 全部 12 个公式库都用 KunQuant 实现（PR #17/#18/#19 已合并）：`qlib_alpha158`、`qlib_alpha360`、`wq_alpha101`、`gtja191`、
  `talib`、`china_chars`、`size_value_china`、`jq240`、`oap`、`barra_cne6`、`tushare_tech`、`jkp153`；另有选择型 `oap_jq_cnc`（254 列）。
- 按收益挑选的因子集（Hquality、recent、recent_sh_main、remove_duplicates）已按用户要求删除。2026-11-19 用户例外要求按收益重挑一个
  `oap_jq_cnc_ic`（`main` 上 2020 以后 |Rank IC| ≥ 0.01、相关性 0.8 去重，78 列，样本内，PR #32），结果不如原版；其他因子集仍不按收益挑。
- 接入新因子集的步骤见 `docs/adding-factor-sets.md`。
- 2026-12-09 起在做分钟线因子集 `hf_min`（用户在调研 2026 年量化比赛后选择：A 股比赛普遍用分钟线算日频因子，实盘仍每天 09:21 竞价）；
  因子目录总数 1740。
- 因子库现状（2026-11-19 删过一次）：`data/factors/`（csi300）为空；`data/factors-sh_main/` 只剩 jq240（实盘模型用）；
  `data/factors-main/` 有 jq240、size_value_china、oap、gtja191、china_chars、oap_jq_cnc、barra_cne6、jkp153、wq_alpha101、oap_jq_cnc_ic、
  qlib_alpha158。GPT 的 jkp406、china469_pit 库也删了，要用得重建。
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
- 内置 LGB 参数（Qlib Alpha158 调的）在 jq240 + sh_main 上按 MSE 早停选出的树数很不稳定：2013 至 2021 年 144 到 741 棵，
  2022 年 22、2025 年 26、2026 年只有 8 棵（2026 年平均每天 31% 的股票同分）。调参方案（IC 早停、排名标签、多种子，
  只用 2013 至 2021 年挑参数）见 `docs/lgb-tuning.md`（PR #32）。第 1 步（2026-11-08，6 个配置，2013 至 2021 年，top50 每天换 5）
  没有配置比基线 Sharpe 1.38 高 0.1 以上：最好的是原参数加 IC 早停 1.48（`20261108T092004Z-ac9bfa3f`）；排名标签把 Rank IC
  从约 0.09 提到约 0.10，但 Sharpe 没有同样提升。按规则保留原参数。第 2 步（2026-11-09）`base_ic` 5 个种子 Sharpe
  1.42 至 1.50（均值 1.458，全部高于基线 1.384），5 个平均 1.458 不比单个好，最终用 1 个种子。第 3 步（全期，`20261109T055815Z-2a3c074e`）2022 年以后**没有提升**：研究口径
  Sharpe 0.96 对基线 1.03，实盘口径（20 万 top30 换 3，2022 年起步）0.92 对 1.12，差距在噪声内。2026 年模型从 8 棵树变成 90 棵、
  不再同分，但 2026 年收益两者差不多。实盘模型和内置 `lgb` 都不换；2022 年以后的数据已用过一次，不要再拿来调参。
  季度重训 + 近期加权（2026-11-18，`docs/lgb-tuning.md`）：2013 至 2021 年季度重训 1.58、加半衰期 1 年 1.55、2 年 1.61，对基线 1.38；
  胜出的 `q_hl2` 全期（`20261118T181849Z-df5a6471`）2022 年以后研究口径 0.77 对 1.03、实盘口径 0.75 对 1.12，不换，继续每年重训。
  6 年窗口、最近 3 年满权重、更早的每年减半（`y6_hl1`，每年重训，只跑 2020 年以后，`20261118T235708Z-705d5f7a`）：每年 Rank IC 都略高、
  树数不再掉到个位数，但 2022 年以后研究口径 1.01 对 1.03、实盘口径 0.98 对 1.12，不换。
- 拥挤诊断（2026-11-10，`docs/crowding-diagnostics.md`，run `aada1bdd`，只读）：模型 Rank IC 从 2013 年 0.124 逐年降到 2022 年以后 0.042，大中小盘同时减半；top50 的损失几乎全在买入当天开盘到收盘（24 bp/天降到 0.6），持有隔夜那段没变，买入前的隔夜跳空还在且分数对它的 IC 变大；jq240 单因子平均 IC 只掉 12%（量价类掉约四分之一）。和拥挤（别人更早按同样信号交易）一致，不像小盘风格崩盘。用现有预测回测了两个办法（2026-11-10，研究口径 top50 换 5）：开盘跳空超过 2% 或 3% 不买，2013 至 2021 年 Sharpe 1.42/1.43 对 1.38，没过 +0.1 门槛，2022 年以后反而 0.82/0.88 对 1.03（实盘竞价买入限价前收盘 +3% 可能有同样的拖累）；收盘价成交（上限）2013 至 2021 年 1.64，2022 年以后 1.02 对 1.03，没有提升。两个都不用。
- 打分规则（2026-11-17，`docs/score-rules.md`，`aada1bdd` 的预测，top30 每天换 3）：买入分数线（当天 z-score ≥ 2.0 才买）和
  跌出前 5% 就卖出，2013 至 2021 年 Sharpe 1.37、2.09 对基线 1.25，但 2022 年以后实盘口径（20 万）只有 0.44、0.46 对 1.12；
  跌出百分位越紧 2022 年前越好、之后越差，分数线 2022 年以后一半时间拿现金。第二轮（2026-11-18，用户看过 2022 年以后结果后提的）：
  跌出前 40% 至 70% 就卖，2022 年以后实盘口径 1.01 至 1.17（只有 70% 略高于基线，在误差内）；「所有过分数线的股票等权满仓」
  （`--strategy score-line`）平均只持 1 至 6 只，2022 年以后年化 -16% 至 -34%，不用。用户 2026-11-18 选择把跌出前 70% 就卖（`x70`）
  放进 PTrade（`LIVE_EXIT_RANK_PCT = 0.7`），预期提升很小，主要是及时卖掉排名掉到后 30% 的持仓。
- **沪深主板（`main`，60 + 000/001/002/003，2026-11-19，`docs/main-universe-jq240.md`）**：9 个因子集，实盘口径（20 万 top30 换 3，
  2022 年以后）Sharpe：size_value_china 1.22、barra_cne6 1.13、oap 1.04、jkp153 1.03、oap_jq_cnc 0.90、oap_jq_cnc_ic 0.75（样本内）、
  jq240 0.69（`20261119T182443Z-30e72d4e`）、gtja191 0.30、wq_alpha101 0.27，对现在实盘 1.12。基本面和风格类在 `main` 上 2022 年以后研究口径
  比 `sh_main` 高 0.17 到 0.25，纯量价类变差；从 2020 年算大多略差；回撤 -43% 到 -48%。差距在误差内，**实盘不换**。
  jq240 `main` 的 Rank IC 每年都更高，2013 至 2021 年 Sharpe 1.75 对 1.38，但 2022 年以后没有更好。
  jq240 和 size_value_china（都在 `main`）的预测等权平均：实盘口径 2022 年以后 0.89，落在两者之间，不用。
  20 万实盘口径加持股：`sh_main` jq240 top40 换 4 1.09、top50 换 5 1.02（对 top30 的 1.12）；`main` jq240 top50 0.92。
  两版在 top50 时接近，说明实盘 1.12 有运气成分，合理预期约 Sharpe 1.0、对 `main` 等权基准超额约 20%（基准 2022 年以后年化 5.8%）。实盘仍用 top30 换 3。
  jq240 + size_value_china（都在 `main`）合并版，20 万 top50 换 5 从 2020 年起 28.9%/1.01/-39.8%（top30 只有 0.83），
  用户 2026-11-19 选择把它做成 PTrade 实盘文件（`trading/ptrade/build_main_blend.py`，见 `trading/ptrade/README.md`），研究模块对账已通过（2026-11-20：jq240 0.9996、50/50；svc 0.9967、49/50；合并 0.9986、49/50），2026-11-23 起实盘。
- LGB jq240 sh_main walk-forward 的实测内存峰值：工作集约 3.9 GB、提交内存约 5.9 GB，空闲 5 GB 就能跑（用户 2026-11-08 选了 5 GB 门槛）。

## 5. 实盘（国金证券，2026-11-13 起用 PTrade，2026-11-23 起是沪深主板合并版）

- 代码在 `trading/`（见 `trading/README.md`）：`trading/ptrade/` 是在用的 PTrade 策略，`trading/qmt/` 是停用的 QMT 策略，但 PTrade 的构建脚本、模型和打分代码也在里面。
- 交给用户实盘的文件（`LIVE_DRY_RUN = False`）放在新机本地 `F:\项目\RQuant2.0\live\current\`，旧版本在 `liverchive\`，说明在 `live\README.md`（不进 git）。现在实盘的是 `live\current\ptrade_main_blend_live.py`（与提交 `ec38e66` 的生成文件只差 `LIVE_DRY_RUN`）。

- **2026-11-11 起迁到 PTrade**（策略跑在券商服务器上，不用开电脑）。说明在 `trading/ptrade/README.md`。
  研究模块对账已通过（2026-11-12）：用 2026-11-10 数据打分，top30 与 QMT 11-11 实盘的 `live.top30` 同一组股票。
  实盘策略 `trading/ptrade/generated/jq240_ptrade_live.py`：08:00 打分，09:21 竞价卖出和买入，下单规模与 QMT 同一份代码，
  默认 `LIVE_DRY_RUN = True`。固定资产在三季报里取 `total_fixed_asset`（`fixed_assets` 为空）。
  **2026-11-13（周五）起由 PTrade 真实下单，QMT 不再启动。** 第一天 08:00 打分时前一天日线还没到，09:10 重试才成功，
  09:21 竞价卖 3 买 4；之后加了 21:00 和 08:00–09:00 多次重试。
  2026-11-16（周一）没有下单（原因未确认）。11-17 09:21 竞价卖 3 买 3，09:25 全部成交；PTrade 前一天日线 09:10 后才到，打分 09:18 才完成。之后改成：打分存进 `g`（重启不丢）、早上先抽查日线再打分（约 4 分钟）、09:00 起每两三分钟重试、09:23 补一次竞价、开盘后补单到 09:50。用户 11-17 起换用新交易 JQ2.0。
  2026-11-18 起 PTrade 策略另加 `LIVE_EXIT_RANK_PCT = 0.7`（持仓排名跌出 sh_main 前 70% 就卖，PR #32），需要用户重新粘贴文件才生效。
  **2026-11-23 起实盘换成沪深主板合并版**（jq240 + size_value_china，top50 换 5，`trading/ptrade/generated/main_blend_ptrade_live.py`，研究模块对账已通过，用户跳过只打印直接上线，JQ2.0 停掉）。PTrade 前一天日线 09:10 才到、早上打分约 16 分钟，赶不上 09:21 竞价（11-25、11-26 都在 09:31 开盘后补单）；用户要开盘价同时买卖，2026-11-26 改成当天 15:10 用收盘快照拼当天日线、下午就打好分，第二天 09:21 竞价（`LIVE_SNAPSHOT_AT`，见 `trading/ptrade/README.md`），需要用户重新粘贴文件。以下是 QMT 的记录。

- miniQMT/xtquant 外接在关停，大 QMT 内置 Python 从 2026-10-23 起禁止读写文件和联网，所以整个策略（因子计算 + numpy 版 LightGBM 打分）
  打包成一个文件粘贴进 QMT 内置 Python 3.6 运行。源码在 `trading/qmt/`，说明在 `trading/qmt/README.md`（PR #28，已合并）。
- 模型：2026 年窗口（训练 2023-01-03 至 2025-12-30）导出到 `trading/qmt/models/lgb_jq240_sh_main.json`，只有 8 棵树，很多股票同分，同分按代码排序。
- 一致性核对已通过（2026-11-05）：2026-10-21 的 top30/top50 和回测完全相同，排序相关系数 0.997。
  QMT 没有折旧摊销数据（EBITDA 实际是 EBIT），这两个因子重要性约 0.1%，可以接受。
- 实盘脚本：Windows 上 `D:\自己瞎搞\RQuant2.0\qmt_jq240_live.py`（由 `trading/qmt/generated/jq240_live.py` 复制）。
  `LIVE_DRY_RUN = True` 只打印，`False` 真实下单。账号只在 QMT 编辑器里填，不进仓库。
- **2026-11-06 第一次实盘**：北京时间 13:00:27 下了 28 笔买单，全部成交，成本 113,388 元，剩约 3.6 万现金；
  603124、603986 一手超过单只额度，没买。当天是临时把下单时间改成 13:00 跑的。
- **接下来**：从 2026-11-09（周一）起，每个交易日北京时间 09:00 前（美西前一天 17:00 前）以「实盘交易」模式启动，
  09:30:05 卖、09:30:25 买，10:00 以后不再下单，每天只下一次。启动前要确认下单时间已改回 `093005` / `093025` / `100000`。
  计划先跑两周，再和回测对比。
- 每天第一次运行会先补最近 10 天日线；最新一天不到约 90% 的股票有日线就报 `live.error`、不下单。
- QMT 日志：`D:\国金证券QMT交易端\userdata\log\XtClient_FormulaOutput_YYYYMMDD.log`（GBK 编码）。
- 硬规则：没有用户明确确认，任何 agent 都不能下真实订单或改 `LIVE_DRY_RUN`。
- 2026-11-17 用户要求：交给他的 PTrade 实盘文件直接改好 `LIVE_DRY_RUN = False`，不用他自己改；仓库里的生成文件仍保持 `True`。

## 6. 打开的 PR

| PR | 内容 | 状态 |
| --- | --- | --- |
| （本 PR） | 分钟线因子集 `hf_min`（44 列，Tushare 1 分钟线算日内统计量）和 `jq240_hf_min` 并集；`data sync-minutes`、`data build-minute-daily` | 草稿，Windows 上下载分钟线和回测中 |
| #37 | 目录整理：`trading/`（原 `qmt/`、`ptrade/`）、`scripts/factor_selection/`、`docs/archive/`、运行记录分类目录、`.gitignore` 补漏 | 草稿 |
| #35 | 日内择时下单回测（Tushare 1 分钟线 + qlib NestedExecutor） | 草稿 |
| #36 | 规则策略回测：沪深主板微盘小市值和红利 | 草稿 |
| #25 / #27 | GPT 做的 jkp406 / china469_pit | 草稿 |
| #26 | Codex 子智能体分工规则（文档） | 草稿 |
| #15 | RD-Agent 修复 | 用户要求先不合并 |

已合并的重要 PR：#40（2026-12-09，迁到新 Windows 台式机：`docs/new-windows-machine.md` 和本文件第 1 节的新机配置）、#32（2026-12-08，LightGBM 调参、季度重训、打分规则、沪深主板因子集、主板合并版 PTrade 实盘代码）、#28（2026-11-17，QMT 和 PTrade 实盘：`trading/qmt/`、`trading/ptrade/`）、#33（2026-11-17，J Law 规则型策略回测，结果为负，不用于实盘）、#29（2026-11-08，qlib 原生化：walk-forward 用 RollingGen + TrainerR + RollingEnsemble，模型写成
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

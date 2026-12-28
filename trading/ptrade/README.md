# PTrade 实盘（国金证券，jq240 + LightGBM）

2026-11-11 起实盘从 QMT 迁到国金 PTrade。PTrade 的策略跑在券商服务器上，电脑关机也照常运行。
服务器上是 Python 3.11、numpy 1.23、pandas 1.5，没有 lightgbm，所以和 QMT 一样用 `trading/qmt/runtime/lgb_numpy.py` 打分。
本目录的文件由 `python trading/ptrade/build_main_blend.py` 生成（它调用 `trading/qmt/build_jq240.py`），不属于 `rquant` 包。

> 2026-12-21：已下线的 `generated/jq240_ptrade_live.py`、`generated/jq240_research_parity.py`（11 月的上证主板 jq240 版）和
> `generated/main_blend_ptrade_live.py`（12-09 以前的主板合并版）已从仓库删除，需要时从 git 历史 `147851d` 取回。
> 现在只提交实盘在用的 `generated/microcap_blend_ptrade_live.py` 和对账用的 `generated/main_blend_research_parity.py`。

## 规则

- 账号、密码只在 PTrade 客户端里登录，不写进本仓库的任何文件。日志里账号只显示后 4 位。
- `LIVE_DRY_RUN = True`（默认）只打印不下单。只有用户自己看过模拟输出后，才在 PTrade 里改成 `False`。
- PTrade 研究模块禁止 `os`、`sys` 等系统模块；生成的文件不含这些词，构建脚本会检查。

## 文件

| 文件 | 用途 |
| --- | --- |
| `probe_research.py` | 研究模块里跑的只读探测（库版本、取数接口和耗时） |
| `probe_mail.py` | 交易模块里跑的只读探测（没有下单函数）：策略能不能发邮件、能不能读写研究目录里的文件、当日委托有哪些字段（`docs/live-review.md`） |
| `probe_minutes.py` | 研究模块里跑的只读探测：当天全主板 1 分钟线能否取到、耗时，numpy 版 GRU 耗时（`docs/minute-gru.md` 第 4 节） |
| `runtime/ptrade_inputs.py` | 用 PTrade 自带数据拼出 jq240 的输入（与 QMT 适配器口径一致，测试对齐） |
| `runtime/research_parity.py` → `generated/jq240_research_parity.py` | 研究模块里的对账：给定日期的 top30 |
| `runtime/ptrade_live.py` → `generated/jq240_ptrade_live.py` | 实盘策略（交易模块） |

实盘策略的下单规模和 QMT 完全是同一份代码：构建时从 `trading/qmt/runtime/live_shell.py` 取出 `live_sell`、`live_buy`，
只把账户、行情快照、下单这几个接口换成 PTrade 的（`context.portfolio`、`get_snapshot`、`order`）。

## 对账结果（2026-11-12）

研究模块里用 2026-11-10 的数据打分，top30 与 QMT 11-11 实盘日志的 `live.top30` 是同一组股票（只有同分股票的先后不同）。
冷启动 1100 个交易日的输入要约 19 分钟，主要花在逐日的估值和 ST 状态查询上。
`jq_029`、`jq_051`（固定资产）曾经全空：PTrade 三季报的 `fixed_assets` 是空的，现在空时改用 `total_fixed_asset`（2026-11-12 修复）。

## 实盘策略的时间表（北京时间）

- 打分（`LIVE_PLAN_AT`）：启动时、前一天 21:00、当天 08:00/08:30，以及 09:00 到 09:42 每两三分钟一次。手里的打分已经用上最近一个交易日的数据就跳过。
  PTrade 前一交易日的日线要到 09:10 左右才有（2026-11-13、11-17 都是 09:05 还缺，09:12 前到），
  所以早上每次先抽查 40 只股票的日线（约 1 秒），到了才打分。21:00 那次给前一个交易日打分，顺便把估值、ST、
  市场收益和财报数据存进内存；第二天早上只补新的一天，约 4 分钟打完。新建交易后的第一次约 20 分钟。
- 09:21（`LIVE_AUCTION_AT`，打分晚了 09:23 再试一次）：集合竞价下单。卖单挂跌停价，买单最高挂昨收 +3%，开盘价成交。
  买单只用竞价前的现金，并留出约 `LIVE_N_DROP` 份现金给第二天的竞价买入。
- 09:31 / 09:40 / 09:50 卖，各自 1 分钟后买：只有竞价时计划还没好才用，开盘后先卖后买，挂最新价 ±1%；已经卖过就不再卖，10:00 以后不下单。
- 打分结果同时存进 `g`（PTrade 重启后会恢复）。券商重启交易后直接用存下的打分，不用再冷启动 20 分钟。
- 每天最多交易一次；账户当天已经有沪市主板委托（比如服务器重启后），当天就不再下单。
- 参数与 QMT 相同：top30、每天最多换 3 只、`LIVE_TOPUP = False`（闲钱只给当天新买的股票，每只最多 1.3 份）。
- 2026-11-18 起另加 `LIVE_EXIT_RANK_PCT = 0.7`：持仓当天排名跌出全部 sh_main 打分股票前 70% 的，不受每天 3 只的限制全部卖出并补上
  （回测 `x70`，见 `docs/score-rules.md`；QMT 版仍是 `None`）。设成 `None` 就回到原来的规则。

## 实盘记录

- 2026-11-13（周五）第一次 PTrade 实盘：08:00 打分时 11-12 日线还没到，09:10 重试成功（09:17:48 完成），
  09:21:01 竞价卖 3 只、买 4 只。
- 2026-11-16（周一）没有下单，原因未确认（用户当时查不到这天的日志）；交易列表显示 JQ240 是北京 09:57 建立的，已经过了竞价和补单时间。
- 2026-11-17（周二）：08:00–09:05 五次打分都因 11-16 日线还没到失败，09:10 那次拿到数据，09:18 打完，09:21 竞价卖 3 买 3，09:25 全部成交。之后改成早上先抽查日线、缓存财报和市场收益，打分约 4 分钟，09:00 起每两三分钟重试。

## 使用步骤

1. 停掉 QMT 里的实盘策略，避免两边同时下单。
2. PTrade → 量化 → 新建策略（股票、日线），把 `generated/jq240_ptrade_live.py` 全部粘贴进去，保存。
3. 新建交易，选这个策略启动。日志里会马上出现 `[RQ] live.top30=...` 和一组 `live.dry_sell` / `live.dry_buy`。
4. 第二天 09:21 再看一次模拟下单。确认没问题后，把 `LIVE_DRY_RUN = True` 改成 `False`，重新启动交易。

## 沪深主板合并版（jq240 + size_value_china，2026-11-23 起实盘）

用户 2026-11-19 选择把实盘换成沪深主板（`main`：沪市 60 + 深市 00）上 jq240 和 size_value_china 两个模型的合并版，
持 50 只、每天最多换 5 只，不用跌出前 70% 就卖（回测 `main-blend-jq240-size_value_china`，20 万从 2020 年起
年化 28.9%、Sharpe 1.01）。由 `python trading/ptrade/build_main_blend.py` 生成：

| 文件 | 用途 |
| --- | --- |
| `runtime/svc_inputs.py` | 用 PTrade 全 A 股日线和估值表算 CH-3/CH-4 因子收益（`CH4FactorBuilder`），拼 size_value_china 的输入、打分、合并 |
| `runtime/main_parity.py` → `generated/main_blend_research_parity.py` | 研究模块对账：AS_OF 2026-10-21 的两个模型和合并分数，和回测逐只比 |
| `runtime/main_live.py` → `generated/main_blend_ptrade_live.py` | 实盘策略：`ptrade_live.py` 设成 `LIVE_UNIVERSE = "main"`、top50、换 5，打分换成合并分数 |

- 模型：`trading/qmt/models/lgb_jq240_main.json`（32 棵树）和 `trading/qmt/models/lgb_size_value_china_main.json`（13 棵树），都是 2026 年窗口
  （训练 2023-01-03 至 2025-12-30），导出时和回测预测逐位相同。合并：两个模型的分数每天各自标准化（ddof 1）后等权平均，只用两个都打了分的股票。
- size_value_china 读 Tushare daily_basic 的单位：`total_mv` 是万元（PTrade 市值 / 1e4），`pe_ttm` 用和 jq240 一样的
  市值 / 归母净利润 TTM，`turnover_total` 是成交股数 / 总股本。CH-4 因子收益用全 A 股（60、00、30 开头，含创业板，和论文一致）
  每天的收盘/昨收、总市值、估值表的 `pe_ttm` 和换手率，按月分组，需要约 530 个交易日的全 A 股数据。
- 上线步骤：先在研究模块跑对账文件，看三个 `compare.*.rank_corr` 和 `top50_overlap`；通过后跑几天只打印的实盘文件，再由用户决定真实下单。
- **对账已通过（2026-11-20，AS_OF 2026-10-21，3044 只两边都有）**：jq240 排序相关 0.9996、top50 50/50；size_value_china 0.9967、49/50；
  合并 0.9986、49/50（差的 1 只是 size_value_china 只有 13 棵树、50 名附近同分）。研究模块冷启动全程约 30 分钟（取 1100 天、
  3195 只的数据占大头；CH-4 约 3 分钟），所以实盘靠前一晚 21:00 先取好历史、早上只补最新一天；早上打分预计 8 至 10 分钟，比沪市版的 4 分钟紧。
- 用户 2026-11-20 跳过只打印，直接真实下单（2026-11-23 起，原 JQ2.0 停掉）。现有 30 只沪市持仓由新策略接手，每天最多换 5 只。
- **收盘后打分（2026-11-26 起）**：PTrade 前一天的日线要到早上 09:10 才有，合并版早上打分约 16 分钟（11-25、11-26 都是 09:26 才完成），
  赶不上 09:21 竞价，只能开盘后补单。用户要开盘价同时买卖，所以改成当天收盘后 15:10（失败再 15:40、16:10、21:00；晚上启动时也一样）用 `get_snapshot`
  的收盘快照拼出当天日线（开高低收、成交量、成交额、昨收），当天下午就把第二天的计划打好存进 `g`，第二天 09:21 竞价直接卖出和买入
  （`LIVE_SNAPSHOT_AT`，`ptrade_inputs.SESSION_EXTRA`）。快照不到全 A 股 85% 或成交额/（成交量×收盘）不像股和元时不用快照，
  退回第二天早上等日线。第二天 09:45 抽 40 只比较快照和正式日线，日志 `live.snapshot_check` 记各字段最大相对差。
  测试里「快照拼的日线」和「正式日线」建出的输入逐位相同。CH-4 因子收益只算到打分那天；估值表当天还没有时，市盈率用前一天的。

## 微盘池 + 模型（2026-12-08 用户决定换，2026-12-09 对账通过）

用户 2026-12-08 看了规则策略回测（PR #36，`runs/rules/r1/summary.md`）后选择把实盘换成「微盘池 + 模型」：
每天先取沪深主板里能交易的最小 300 只（当天有成交、最近 20 个交易日平均成交额 ≥ 500 万元且至少 10 天有成交、
未复权收盘价 ≥ 2 元、非 ST、上市满 60 个交易日，按总市值从小到大），再用上面的合并分数在这 300 只里排，top50 每天最多换 5。
回测（`rules-r1-microcap_model-live200k`，20 万，2020 年起）年化 48.4%、Sharpe 1.46、最大回撤 -43.6%，对合并版 28.9%/1.01/-39.8%。

| 文件 | 用途 |
| --- | --- |
| `runtime/microcap_live.py` → `generated/microcap_blend_ptrade_live.py` | 实盘策略：合并版实盘文件加一层候选池，分数只留池内的股票；池外的持仓没有分数，TopkDropout 先卖它们（每天最多 5 只） |

- 和合并版只差打分最后一步，下单、收盘快照、时间表都一样。日志多两行：`live.microcap_pool`（池子大小、市值范围，亿元）和 `live.top10_microcap`。
- 对账：研究模块对账文件 `generated/main_blend_research_parity.py` 现在也比较 2026-10-21 的候选池（和回测 `rules-r1-microcap_model`
  那天打了分的 300 只比，`compare.microcap_pool.stocks`）和池内 top50（`compare.microcap.top50_overlap`）。
- 换上后池外的主板持仓没有分数、排在最后先卖，每天最多卖 5 只买 5 只（不是主板的持仓不动）。合并版的 top50 有 43 只在池里（2026-10-21），但持仓更新慢：回测里合并版 2026-12-07 的 50 只持仓只有 24 只在 12-08 的池子里，所以大约 5 到 6 个交易日换完。
- **对账已通过（2026-12-09，AS_OF 2026-10-21，研究模块约 30 分钟）**：候选池 300/300 和回测相同，池内 top50 50/50；jq240 0.9996、50/50，size_value_china 0.9967、49/50，合并 0.9986、49/50（和 11-20 相同）。
- **启动自检和日报（2026-12-25 加进生成文件，还没有上线，在 PTrade 上未验证）**：
  - `runtime/self_check.py`：第一次做出计划后，用同一套打分代码再算一个过去的日子（这个文件是 2026-10-21，微盘池 + 论文因子版是 2026-12-08），
    和文件里自带的 RQuant 分数比。候选池重合 ≥ 97%、前 50 名重合 ≥ 90%、池内排名相关 ≥ 0.95 才算通过。**没通过就只打分、不下任何单（买卖都不下）**，
    日志是 `live.self_check=FAILED ...`；下一个打分时间再试，一天最多 3 次。通过一次后记在 `g` 里，重启不再查；换了模型或参考分数的新文件会重新查。
    自检在计划做好、存好以后才跑，不拖慢计划；它和冷启动打分差不多慢，所以新文件最好在收盘后启动，当晚就能知道过没过。
  - `runtime/live_report.py`：10:02 当天没下单就报，15:02 记下成交、委托状态和账户，18:00 发日报。发到哪里、怎么读见 `docs/live-review.md`。
- 风险：回测没算冲击成本；微盘股成交额小（下限 500 万元/天），20 万的单只 4000 元左右影响不大；退市新规后的风险历史数据反映不出来。

## 微盘池 + GRU/jq240 各半（2026-12-21 用户要求，对账前不上线）

用户 2026-12-21 要求把实盘打分换成 5 分钟线 GRU 和 jq240 各一半（`docs/minute-gru.md`）：每天两个分数各取沪深主板 `main`
股票池内的截面百分位，取平均，再只留上面的微盘池（最小 300 只），top50 每天最多换 5。候选池、09:21 竞价、收盘快照、下单规模都不变。
回测（用实盘那个 jq240 模型 `lgb_jq240_main`，`rules-mc-grujqlive-microcap_model-live200k-from2020`，20 万万 1）2022 年以后 50.5%/1.44/-40.7%、2020 年以后 50.8%/1.52/-40.7%，对现在实盘 44.1%/1.30/-43.6%、43.5%/1.34；收益差 +4.3%/年（t 1.3）、+4.9%/年（t 1.8），日收益相关 0.98，池内 Rank IC 2022 年以后 0.054 对 0.037（t 6.0）。2026 年到 12-08 是 -12.7%，实盘 -11.6%。

| 文件 | 用途 |
| --- | --- |
| `export_gru.py` → `models/gru_minute_2026.json` | 2026 年窗口 GRU（训练 2023-01-03 至 2025-12-30，3 个种子）的权重，float16 + zlib + base64；同时写对账用的 `tests/data/gru_parity_20261208.parquet` 和 `microcap_pool_20261208.txt` |
| `runtime/gru_core.py` | 1 分钟线拼 48 根 5 分钟线、9 个特征、训练期均值方差标准化、截断 ±5、numpy 版 GRU、种子平均、和 jq240 按百分位各半 |
| `runtime/gru_live.py` | 实盘打分：取当天分钟线（`GRU_MINUTE_SOURCE`），打 GRU 和 jq240，合并；`microcap_live.py` 再缩到池内 |
| `runtime/gru_parity.py` | 研究模块对账：AS_OF 2026-12-08，比 jq240、GRU、合并分数（排序相关、top50）、候选池和池内 top50 |
| `build_microcap_gru.py` → `generated/microcap_gru_{research_parity,ptrade_live}.py` | 生成对账文件和实盘文件（`LIVE_DRY_RUN = True`）；文件每个种子约 3 MB；它们和 `models/gru_minute_*.json` 都不进 git，在 Windows 上用 `export_gru.py`（读 `runs/minute_gru/export/`）和这个脚本重建 |

- 分钟线来源 `GRU_MINUTE_SOURCE`：`"after_close"`（默认）在收盘后打分时用 `get_price(frequency="1m")` 一次取全主板当天分钟线；
  `"intraday"` 在盘中每 5 分钟用 `get_history` 攒一次，打分时用攒到的，不够再用 `get_price`。PTrade 文档没写当天分钟线收盘后多久能取到，
  由 `probe_minutes.py` 的结果决定默认值。不到 90% 的股票有分钟线就报 `live.error`、不出计划，下一个打分时间再试。
- 和回测的差别：市场通道（全市场平均收益和成交量占比）是当天有分钟线的股票池成员的平均，回测里是有标签行的成员，两者基本是同一批股票。
- 日志多几行：`gru.minutes`（多少只有分钟线、耗时）、`gru.scored`、`live.top10_jq240`、`live.top10_gru`、`live.blend_stocks`。
- 导出核对（2026-12-21）：重训的 3 个种子（13、14、9 个 epoch）和回测的 2026 年分数每天排序相关 1.000；numpy 版（float16 权重）对 PyTorch 在 2026-12-08 的 3,049 只上排序相关 0.9999998、top50 50/50、最大差 1.4e-4（分数标准差约 0.06）。
- 1 个还是 3 个种子（2026 年，`runs/minute_gru/seeds_2026.txt`）：单个种子和 3 个平均每天排序相关 0.93（两个种子之间 0.83），合并分 0.97；2026 年 Rank IC 单个种子略高（主板 +0.003，t 1.1；池内 +0.002，t 0.8），只一年，在噪声内。默认用回测过的 3 个种子（实盘文件 8.5 MB）；PTrade 粘贴不了这么大的文件时用 `_1seed` 版（3.0 MB）。
- 对账结果（2026-12-22 跑，AS_OF 2026-12-08）：候选池 300/300，池内 top50 48/50；jq240 排序相关 0.9994、top50 50/50，GRU 0.9830、46/50，
  合并 0.9918、47/50；共 4206 秒，其中 GRU 打分 2621 秒。GRU 的偏差怀疑是分钟线时间标记差一分钟，未验证，见下一节的处理。
- 对账方法：研究模块里粘贴 `generated/microcap_gru_research_parity.py`，看 `compare.gru.rank_corr`、`compare.blend.top50_overlap`、
  `compare.microcap_pool.stocks` 和 `compare.microcap.top50_overlap`。

## 微盘池 + GRU/(jq240 + paper_alpha) 各半（2026-12-22 用户要求，对账前不上线）

用户 2026-12-22 看过实盘口径的回测（2022 年以后 53.6%/1.49/-41.2%，只用 jq240 是 50.6%/1.44/-40.6%，日收益差 t 0.97，在噪声内）后，
决定把论文因子加入实盘。和上一节相比只把 jq240 分数换成 jq240 + paper_alpha 的 LightGBM（267 列，5 个种子的每天 z 分数平均），
GRU、百分位各半、top50 每天最多换 5、09:21 竞价、收盘快照都不变。

**候选池是最小 1000 只，不是 300 只**（用户 2026-12-23 决定，只改这一版；现在的实盘和上一节仍是 300 只）。筛选条件不变
（20 日均成交额 ≥ 500 万、股价 ≥ 2 元、非 ST）。对应回测 `poolsize-pool1-gru_paper-1000`：2022 年以后 52.2%/1.48/-40.4%，和 300 只的差别在噪声内。
只数由 `build_microcap_paper.py` 的 `POOL_SIZE` 决定，生成文件时替换，`runtime/microcap_live.py` 里共用的 300 不动。

| 文件 | 用途 |
| --- | --- |
| `export_paper.py` → `models/lgb_paper_2026.json` | 2026 年窗口 5 个种子的树和标准化参数；同时写对账用的 `tests/data/paper_parity_20261208.parquet`（34 列因子值和三个分数）和当天候选池名单 `tests/data/microcap_pool1000_20261208.txt` |
| `runtime/paper_core.py` | 34 列论文因子当天的值（numpy），分钟线统计按天缓存，5 个种子打分 |
| `runtime/paper_live.py` | 实盘打分：取分钟线，算论文因子，和 GRU 合并 |
| `runtime/paper_parity.py` | 研究模块对账：AS_OF 2026-12-08，逐列比 34 个因子，再比分数、候选池和池内 top50 |
| `build_microcap_paper.py` → `generated/microcap_paper_{research_parity,ptrade_live}.py` | 生成对账文件和实盘文件（`LIVE_DRY_RUN = True`），不进 git |

- 分钟线统计、相关股票和孤雁出群的相关系数直接从 `src/rquant/data/paper_minutes.py`、`paper_panels.py` 取函数，和回测是同一份代码；
  其余列由 `tests/test_ptrade_paper.py` 和研究用的参考实现逐列核对。
- 20 列要用最近 20 个交易日全主板的 1 分钟线。策略启动后第一次打分要补前 19 天（每天约 31 次 `get_price`），算完的天留在内存里，
  中途失败下一个打分时间接着补；之后每天只取当天。PTrade 重启后要重新补。不到 90% 的股票有到收盘为止的完整分钟线就报 `live.error`、不出计划，
  下一个打分时间再试（15:10 时分钟线可能还没到齐）。
- 收盘快照多取涨跌停价（`up_px`、`down_px`），历史涨跌停价用 `get_price` 的 `high_limit`、`low_limit`。
- 实盘文件带启动自检和日报（见上面「微盘池 + 模型」），参考日 2026-12-08、候选池 1000 只。自检要多取约 20 个交易日的全主板分钟线
  （2026-12-22 实测每天约 14 秒）。那次对账 GRU 打分用了 2621 秒；
  2026-12-28 起打分前先给几种矩阵乘法各计时一次，用最快的（日志 `gru.products`），在 PTrade 上能快多少还没验证。
- 分钟线的时间标记统一成「这一分钟的结束」（和 Tushare 一样）：如果 PTrade 标的是开始（有 13:00、没有 11:30），自动加 1 分钟。
  日志 `gru.minute_labels` 是 PTrade 的原始标记，`1300` 有数、`1130` 是 0 就说明标的是开始。
- 对账（待跑）：看 `factor.*` 每列的 `corr`、`compare.union.rank_corr`、`compare.blend.top50_overlap`、`compare.microcap_pool.stocks`（1000 只）、
  `compare.microcap.top50_overlap`，以及 `gru.minutes` 每天取分钟线的耗时。

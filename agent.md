# RQuant Agent Guide

本文件适用于当前目录及其所有子目录。若更深层目录存在更具体的 agent 指令，以更具体的指令为准。

## 1. 项目定位

RQuant 是个人、非商业用途的 A 股日频研究框架：

- Tushare 是唯一市场数据源；
- Qlib 用于数据集、模型、记录器与组合回测；
- KunQuant 用于编译和计算全部十二个公式因子集；oap_jq_cnc 从源因子集选列；
  talib 将仓库内的 TA-Lib 0.8.1 C 函数编译到 KunQuant 图中，锁定的 `TA-Lib==0.8.2` 包用于对照测试；
- 所有因子集的公式定义由本仓库维护；KunQuant 只提供公共算子、图优化、代码生成与运行时，
  不得重新依赖 `KunQuant.predefined.Alpha158/Alpha101`；
- 当前工程独立于旧版 RQuant 与 StockTradebyZ，禁止从那些工程隐式导入、复制运行产物或混用环境；
- 当前工程不内嵌 Qlib 上游源码；运行时只使用 `pyproject.toml` 锁定并安装在 `rquant` 环境中的
  `pyqlib==0.9.7`。除非任务明确要求开发 Qlib 上游，否则不要在项目根目录克隆 Qlib，也不要
  将源码以 editable 方式安装到 `rquant` 环境。

实现、测试和文档必须保持以下研究口径：

- 正式研究从 2010 年开始，并保留至少 300 个交易日的预热数据；
- 股票池按历史时点判断（默认沪深 300 成分，可选沪深主板 `main`：逐日剔除 ST 与上市不足 60 个交易日的次新股），不得使用当前成分或当前名称回填历史；
- 1 日标签为下一开盘到再下一开盘的收益；5 日标签为下一开盘到第六个开盘的收益；
- 滚动训练使用此前三个完整自然年，测试下一年；
- 组合是 A 股约束下的 long-only TopkDropout（默认持股 50、每 5 个交易日全量调仓），而不是可交易的多空组合；
- 交易约束包括次日开盘成交、100 股买入单位、T+1、停牌与涨跌停限制，以及未能在期末卖出的持仓披露。

## 2. 先确认工作区与解释器

每次任务开始先确认实际目录，不要根据旧会话或相似路径猜测：

```bash
pwd
realpath .
```

本项目只使用名为 `rquant` 的 Python 3.11 Conda 环境。不要使用系统 Python、`base`、`stocktrade` 或其他工程的环境。

执行 Python 命令前先验证：

```bash
conda activate rquant
python --version
python -c "import os, sys, rquant; print(os.environ.get('CONDA_DEFAULT_ENV')); print(sys.executable); print(rquant.__file__)"
```

`CONDA_DEFAULT_ENV` 必须为 `rquant`，`sys.executable` 必须来自该环境，`rquant.__file__` 必须指向当前工作区。若导入失败或指向另一个 checkout：

1. 先报告实际输出和相关 `.pth`/安装信息；
2. 不要用全局安装、切换环境或长期设置 `PYTHONPATH` 来掩盖问题；
3. 需要重建或更新 `rquant` 环境时，先说明影响并取得用户同意，再按 `README.md` 和 `environment.yml` 操作。

Tushare token 只能来自环境变量 `TUSHARE_TOKEN`。不得把 token 写入源码、配置、日志、测试夹具或回复。

## 3. 权威来源与目录职责

发生冲突时，按以下顺序核对事实：

1. 当前任务的用户要求；
2. 本文件及更深层 agent 指令；
3. 可执行源码和测试；
4. `config/default.yaml`、数据清单和运行清单；
5. `README.md`。

主要目录：

- `src/rquant/`：产品代码；
- `src/rquant/factors/libraries/`：因子库接口、注册表及本地公式定义；
- `src/rquant/factors/extensions/`：KunQuant 0.1.11 缺失能力的最小扩展，不是上游运行时副本；
- `src/rquant/factors/panel_operators.py`：Pandas 数值参考及其他研究流程使用的公共算子；
- `src/rquant/factors/extensions/kunquant_panel.py`：与 Pandas 面板语义一致的 KunQuant 窗口、递推及 C++ 算子；
- `tests/panel_reference/`：移植到 KunQuant 的因子集的原 Pandas 实现，只用于逐格对齐测试；
- `src/rquant/integrations/`：与外部研究工具交换数据的桥接（如 RD-Agent 导出与其模板改写脚本），不在 `rquant` 环境中安装这些工具；
- `tests/`：快速、确定性的自动化测试；
- `config/default.yaml`：默认研究和执行参数；
- `data/raw/`：不可变的 Tushare 分区、分区级清单及总同步清单；
- `data/canonical/`：标准化、可审计的日线数据；
- `data/canonical/reference/`：从原始分区构建的 point-in-time 参考序列，包括 GTJA191 使用的沪深 300 日线，以及
  `china_chars` 使用的 daily_basic 年度分区、全 A 市场/SMB/HML 日收益和首次披露财报，以及 `size_value_china`
  使用的 CH-3/CH-4 日收益 `ch4_factors.parquet`（由 `ReferenceBuilder` 生成，
  自带 `manifest.json`，不改变标准数据指纹）；
- `data/qlib/`：Qlib provider；
- `data/factors/`：按因子集和年份分区的因子结果（csi300）；其他股票池在 `data/factors-<universe>/`；
- `data/cache/`：因子执行缓存（当前主要为 KunQuant 编译缓存）；
- `trading/`：粘贴进券商客户端的实盘策略和生成脚本（`trading/ptrade/` 在用，`trading/qmt/` 含 PTrade 共用的构建脚本、
  模型和打分代码），见 `trading/README.md`；不属于 `rquant` 包；
- `scripts/analysis/`：从已保存的 run 做分析的脚本；`scripts/factor_selection/`：生成选择型因子集成员的脚本；
  `scripts/ops/`：台式机上的任务队列（`docs/job-queue.md`）；
- `live/`（本地，不进 git）：交给用户实盘的文件（`LIVE_DRY_RUN = False`）；`reports/`（本地，不进 git）：零散笔记；
- `runs/factors-evaluate/<run-id>/`：因子评估运行清单、日志和评估产物；
- `runs/walk-forward/<run-id>/`：滚动训练运行清单、日志、预测、回测与报告产物；
- `runs/report/<run-id>/`：报告命令的运行清单与日志（回测产物写回对应的 walk-forward 目录）；
- `runs/data/<run-id>/`、`runs/factors-build/<run-id>/`、`runs/factors-validate/<run-id>/`、`runs/rdagent-export/<run-id>/`：
  数据同步与构建、因子构建与验证、RD-Agent 导出的运行清单和日志；
- `THIRD_PARTY_NOTICES.md` 与 `licenses/`：迁入公式的来源、修改说明和第三方许可证；
- Qlib 上游源码不属于本工程；需要查阅时在系统临时目录里临时 checkout。

新文件放哪里（包括 git worktree、研究汇总、交给用户的实盘文件、临时文件）以 `docs/file-layout.md` 为准；
git worktree 只建在 `.claude/worktrees/<名字>/`，不得在项目根目录外另建 checkout。

不要手工编辑生成数据来“修好”结果。应修复生成逻辑，然后通过正式命令重建相应产物。

## 4. 工作方式

### 修改前

- 先阅读相关源码、测试、配置和已有清单；
- 检查工作区是否有同名文件、未完成运行或用户正在进行的修改；
- 当前项目根目录是 Git 仓库；先用 `git status --short` 和针对性 `git diff` 区分用户已有改动与本次改动，
  不得覆盖、回退或顺手整理无关变更，也不得另行初始化 Git；
- 诊断失败运行时，优先查看命令 stdout 返回的 `run_directory` 中的 `run.json` 与 `run.log`，同时核对命令参数、
  输入指纹、状态和输出文件；
- 只修改完成任务所需的最小范围，保留所有无关文件和用户产物。

### 修改时

- 保持 Python 3.11 兼容，遵循 `pyproject.toml` 中 Ruff 规则和 120 字符行宽；
- 新行为必须补充或更新测试，优先使用小型临时夹具，不依赖网络和全量本地数据；
- 路径必须经项目根目录解析，运行数据不得逃出项目根目录；
- 写入清单和关键产物应保持原子性；失败必须留下明确的 `failed` 状态与异常信息；
- 保留配置、数据、因子、编译和运行指纹，任何会改变结果的参数都必须进入可审计输入；
- 新增因子集的完整步骤、模板、测试要求与交接命令见 `docs/adding-factor-sets.md`；
- 新增因子库应实现 `FactorLibrary` 或 `PanelFactorLibrary`，并只通过
  `src/rquant/factors/libraries/registry.py` 注册；CLI 的 `--factor-set` 选项、目录和执行后端应由注册表派生，
  不要在 CLI、加载器和引擎中重复硬编码新名称；
- 一个组合因子集内的库必须使用同一执行后端：全部为 `kunquant` 或全部为 `panel`；当前通用引擎
  不支持在同一 factor set 中混合两种后端。唯一例外是用 `register_factor_selection` 注册的选择型因子集
  （如 `oap_jq_cnc`）：它不重算公式，只从已构建且指纹为当前的源因子集复制所选列，因此成员可以跨后端；
- KunQuant 因子优先组合其公共算子，只有现有算子无法表达的最小能力才可加入 `extensions/`；
  Pandas 面板算子必须明确行是交易日、列是证券，并锁定窗口、NaN、排名和回归语义；
- 从第三方迁入或改写公式时，必须保留来源、版本、修改边界和许可证文本，并同步更新
  `THIRD_PARTY_NOTICES.md`；
- 不吞掉异常，不用空结果冒充成功，不通过关闭警告来掩盖数值或数据问题。

### 修改后

- 先运行最小相关测试，再运行完整快速测试；
- 检查格式和静态规则；
- 报告实际运行过的命令、通过数量、跳过项和未验证范围；
- 不把单元测试通过表述为真实数据同步、全量因子构建、训练或回测已经验证。

## 5. 数据与研究契约

以下内容属于高风险语义，修改前必须先定位契约、调用链和回归测试：

- Tushare 单位换算：`vol` 为手、`amount` 为千元；标准化后 `raw_volume` 为股、`raw_amount` 为元；
- VWAP 必须由同口径的成交额除以成交量得到，不能用典型价格或 OHLC 均值替代；
- 复权价格、成交量和 `factor` 必须能恢复原始价格，不能混合不同复权基准；
- 停牌日要保留为不可交易缺口，不能用前值伪造正常行情；
- 指数成分、行业、涨跌停和其他横截面信息必须保持 point-in-time 语义；
- 标签、特征和股票池必须按同一交易日历对齐，并执行与预测期限相符的 purge；
- 因子列名和顺序是稳定契约：Alpha158 为 `a158_001` 至 `a158_158`，Alpha101 为 `a101_001` 至
  `a101_101`，GTJA191 当前为 `gtja_001` 至 `gtja_191` 中除 `gtja_030` 外的 190 列，Alpha360 为
  `a360_001` 至 `a360_360` 的 360 列；不得暴露上游原始名称。Alpha360 是六组归一化 OHLC、VWAP 与成交量字段
  各取 60 个滞后期，不是 360 条手工设计信号；
- 当前注册表共有 1936 个可构建因子：`qlib_alpha158=158`、`wq_alpha101=101`、`gtja191=190`、
  `qlib_alpha360=360`、`china_chars=109`、`size_value_china=21`、`talib=125`、`jq240=233`、`oap=142`、`barra_cne6=38`、`tushare_tech=75`、`jkp153=144`、`hf_min=44`、`rdagent_v1=3`、`rdagent_v2=8`、`alt_flow=18`、`event_alpha=19`、`paper_alpha=34`、`rdagent_v5=3`、`rdagent_screen=66`、`paper_alpha2=23`、`oap_extra=9`、`oap_analyst=13`。原先拼接 Alpha158 与 Alpha101 的 `combined` 因子集已按用户要求移除；若要组合多个库，
  应注册一个新的、名称稳定的因子集；
- `oap_jq_cnc` 是唯一的选择型因子集，成员锁定在 `src/rquant/factors/libraries/oap_jq_cnc.py`（当前 254 列）：oap、jq240、
  china_chars 的 484 个因子用同一个 sh_main 全期秩相关矩阵按 0.8 去重，同类里按覆盖率、再按因子库顺序留，不用收益信息；
  由 `scripts/factor_selection/select_by_coverage.py` 生成，成员只适用于 `sh_main`，构建前三个源因子集都必须已在该股票池上按当前
  代码构建；成员保留源规范列名和原值，`direction` 只是元数据，存储值不取负。Hquality、recent、recent_sh_main、
  remove_duplicates 等按单因子效果或收益挑选的因子集已按用户要求删除，需要时从 git 历史找回；
- `china_chars` 列名为 `cnc_001` 至 `cnc_109`，来源名为特征简称；它是按 Quantactix/ChinaAShareEquityCharacteristics
  公布定义独立重写的日频版本（未使用其 GPL 代码），读取参考数据中的 daily_basic、市场因子和财报。财报必须是
  首次披露值，报告期从公告日起且所有更早报告期都已公告后才可用；任何特征都不得使用当日之后的行情、市场收益或
  财报，`tests/test_china_chars.py` 用截断数据重算来回归验证；
- `size_value_china` 列名为 `svc_001` 至 `svc_021`，是按 Liu-Stambaugh-Yuan（2019）“Size and Value in China”公布定义
  独立实现的规模、EP、异常换手率与 CH-3/CH-4 载荷。因子收益在 `rquant.data.ch4_factors` 中由全 A 截面构建，
  每月初只用上月末及以前的数据分组、日收益用前一日市值加权；个股回归窗口只到当日。
  `tests/test_size_value_china.py` 用截断数据重算来回归验证；
- `talib` 列名为 `ta_001` 至 `ta_125`，每列在 KunQuant 中调用仓库内 TA-Lib C 源码的一个经典函数：每只股票只在自身有完整 OHLCV 的交易日上
  计算（停牌行先剔除再写回为空），价格单位的输出必须无量纲化（除以当日 close 或成交量），不能发布随后复权价格水平
  变化的值。`TALIB_INDICATORS` 中的 lookback 必须与锁定的 TA-Lib 对照包一致；实现指纹包含公式及仓库内 C 源码。
  `tests/test_talib_indicators.py` 用截断数据重算、价格缩放不变性和停牌缺口回归验证；
- `jq240` 列名为 `jq_001` 至 `jq_233`，来源名为聚宽因子名；它是按聚宽因子库公开定义独立重写的日频版本（未使用聚宽代码或数据），
  读取参考数据中的 daily_basic、全 A 市场收益、首次披露财报，以及引擎传入的当日研究股票池成员。价量指标只在每只股票自身的交易日上计算，
  截面标准化、排序与正交化只用当日研究股票池成员；财报口径与 `china_chars` 相同。它需要 `FUNDAMENTAL_ENDPOINT_FIELDS`
  中标注为 jq240 的字段，增删这些字段会使财报分区与 `fundamentals.parquet` 失效，须重新 `data sync-fundamentals` 与
  `data build-reference`，并重建 `china_chars`。`tests/test_jq240.py` 用截断数据重算、停牌窗口和直接公式回归验证；
- `oap` 列名为 `oap_001` 至 `oap_142`，来源名为 Open Source Asset Pricing 信号简称；它是按 Chen-Zimmermann `SignalDoc`
  公开定义独立重写的日频版本（未使用其代码或数据）。`OAP_NAMES` 与 `OAP_SKIPPED` 必须合起来恰好覆盖 212 个 Predictor，
  跳过的信号要写明原因。月度信号在以当日结尾的不重叠 21 日块上计算；财报口径与 `china_chars` 相同；截面运算只用当日
  研究股票池成员（引擎传入）。`tests/test_oap.py` 用截断数据重算回归验证无前视；
- `barra_cne6` 列名为 `cne6_001` 至 `cne6_038`，来源名为 CNE6 描述子名（小写）；按 MSCI 公开定义独立实现，读取参考数据中的
  daily_basic（换手率、dv_ttm）、全 A 市场收益、首次披露财报与标准数据的 `in_csi300`。MIDCAP、INDMOM 的截面运算只用当日沪深 300
  成分股；财报口径与 `china_chars` 相同。`tests/test_barra_cne6.py` 用截断数据重算、直接公式与加权回归验证；
- `tushare_tech` 列名为 `tst_001` 至 `tst_075`，来源名为 Tushare `stk_factor_pro` 的字段名（去掉复权后缀）；按通达信公式与
  Tushare 参数重算，规则与 `talib` 相同：只在自身交易日上计算，价格单位的输出无量纲化。`tests/test_tushare_tech.py` 用截断数据
  重算、价格与成交量缩放不变性、停牌缺口和直接公式验证；
- `jkp153` 列名为 `jkp_001` 至 `jkp_144`，来源名为 JKP 特征名；按 Jensen-Kelly-Pedersen 公开定义独立重写的日频版本，
  读取 daily_basic、全 A 市场与 SMB/HML 收益、首次披露财报、`stock_basic` 上市日与标准数据的 `in_csi300`。它需要
  `FUNDAMENTAL_ENDPOINT_FIELDS` 中标注为 jq240 与 jkp153 的字段；mispricing 与 QMJ 只在当日沪深 300 成分股内排序。
  `tests/test_jkp153.py` 用截断数据重算、直接公式和截面排序回归验证；
- `hf_min` 列名为 `hfm_001` 至 `hfm_044`，来源名如 `rskew_20`、`smart_q_1`；先由 `rquant data sync-minutes` 下载 Tushare
  `stk_mins` 1 分钟线、`rquant data build-minute-daily` 算出每只股票每天 26 个日内统计量（`rquant.data.minutes`，
  写在 `data/canonical/minute_daily/`），因子库在 KunQuant 里取 20 日/5 日均值、当日值和 20 日标准差，没有截面运算。
  `jq240_hf_min` 是 jq240 与 hf_min 全部列的并集（不按收益挑），由两个源因子库复制。`tests/test_hf_min.py` 用直接定义、
  截断数据重算和下载到建库的端到端假数据验证；
- `alt_flow` 列名为 `altf_001` 至 `altf_018`，来源名如 `main_net_5`、`fin_buy_20`；先由 `rquant data sync-alt` 下载 Tushare
  `moneyflow`、`margin_detail`、`top_list`（2015 年起），`rquant.data.alt_daily.alt_daily_panels` 读成面板：两融数据次日早上才公布，
  放在下一个交易日；不能融资融券和没上龙虎榜的股票日填 0。没有截面运算，清单在回测之前定死，不按收益挑。
  `jq240_alt_flow` 是 jq240 与 alt_flow 全部列的并集。`tests/test_alt_flow.py` 用 pandas 直接定义和截断数据重算验证；
- `event_alpha` 列名为 `evta_001` 至 `evta_019`，来源名如 `fc_pchg`、`hn_chg`、`sf_next_30`；先由 `rquant data sync-events` 下载
  Tushare 业绩预告、快报、股东户数、增减持、回购、解禁、质押、大宗交易、龙虎榜机构席位、北向持股（2015 年起），
  `rquant.data.event_panels.event_panels` 按公布日放进面板（北向次日、质押周末后 5 个交易日）。清单在回测之前定死，不按收益挑。
  `jq240_event_alpha` 是 jq240 与 event_alpha 全部列的并集。`tests/test_event_alpha.py` 用手算值、pandas 定义和截断数据重算验证；
- `oap_extra` 列名为 `oapx_001` 至 `oapx_009`，`oap_analyst` 列名为 `oapa_001` 至 `oapa_013`，来源名为 OAP 信号简称：补上 `oap` 因缺数据
  跳过的 22 个信号，清单按「数据能不能拿到」定，不看收益；`oap_extra.OAP_STILL_SKIPPED` 是仍然做不了的 48 个。先由
  `rquant data sync-oap-extra` 下载到 `data/raw/oap_extra/`（单独的清单，不影响标准日线、财报和其他因子库的指纹），面板和日期口径在
  `rquant.data.oap_extra`。`oap.py` 里的 `OAP_SKIPPED` 故意不改：改它会让已建的 `oap` 因子库指纹过期。
  `tests/test_oap_extra.py` 用直接定义、手算值和截断数据重算验证；
- `paper_alpha` 列名为 `ppr_001` 至 `ppr_034`，来源名如 `code_nb_10`、`peer_gap_5`、`tide_strong_20`；先由
  `rquant data build-paper-minutes` 把已下载的 1 分钟线算成 12 个日内统计量（`rquant.data.paper_minutes`，写在
  `data/canonical/paper_minutes/`，和 `minute_daily` 分开），相关股票和涨跌停面板在 `rquant.data.paper_panels`。清单在看任何结果之前
  定死，没做的想法和原因在 `PAPER_ALPHA_SKIPPED`。`jq240_paper_alpha` 是 jq240 与 paper_alpha 全部列的并集。
  `tests/test_paper_alpha.py`、`tests/test_paper_minutes.py` 用直接定义和截断数据重算验证；
- `paper_alpha2` 列名为 `pp2_001` 至 `pp2_023`，来源名如 `overnight_mom_240`、`turn_order_60`、`dev_bp`；只用日线、`daily_basic`、
  `stk_limit` 和 CH-3 因子收益，不需要新数据。清单在看任何结果之前定死，没做的想法和原因在 `PAPER_ALPHA2_SKIPPED`。
  `jq240_paper_alpha2` 是 jq240、paper_alpha 与 paper_alpha2 全部列的并集。`tests/test_paper_alpha2.py` 用直接定义和截断数据重算验证；
- `rdagent_v5` 列名为 `rda5_001` 至 `rda5_003`：RD-Agent 第五轮 `main_v5` 的 3 个因子（隔夜减日内收益 5 日均值、分钟上涨占比减下跌方差占比
  10 日均值、20 日龙虎榜上榜次数除以成交额），按 RD-Agent 的 pandas 代码重写，窗口不改；读标准日线、`minute_daily` 和 `top_list`。
  三个因子是看过 2019–2021 和 2022 年以后单因子 IC 后选的，没有干净的样本外。`jq240_rdagent_v5` 是 jq240 加这 3 列的 236 列并集。
  `tests/test_rdagent_v5.py` 用 pandas 原定义和截断数据重算验证；
- `rdagent_screen` 列名为 `rds_001` 至 `rds_066`：RD-Agent 五轮的 268 份因子代码按粗筛规则重筛后通过的 66 个，名单 2026-12-23 定死，按
  2015–2021 年单因子 IC 挑，只有 2022 年以后算样本外。读标准日线、`minute_daily`、资金流、融资、龙虎榜和半小时 K 线日度字段
  （先运行 `rquant data build-half-hour-daily`）。`jq240_rdagent_screen` 是 jq240 加这 66 列的 299 列并集。
  `tests/test_rdagent_screen.py` 用 pandas 原定义和截断数据重算验证；
- `gtja_030` 虽保留完整公式实现，但在获得可审计的逐日 `mkt`、`smb`、`hml` 风格收益前必须排除在
  `gtja191` 构建目录外；不得用常数、横截面均值或未来数据伪造这些输入；
- `gtja_075`、`gtja_149`、`gtja_181`、`gtja_182` 依赖 `data/canonical/reference/index_daily.parquet`
  中的沪深 300 序列；引擎优先选择 `000300.SH`，缺失时才选 `399300.SZ`，并把参考文件哈希写入
  因子清单；
- 可选风格收益文件只能使用 `--external-input style_factors=PROJECT_LOCAL_PATH` 显式提供，且路径必须位于
  项目根目录内。仅提供该文件不会自动把 `gtja_030` 加回公开构建目录；还需同时更新注册契约和回归测试；
- 目录指纹按所选 factor set 计算，执行清单还必须记录库实现指纹、后端、标准数据指纹和外部参考输入；
  不能用全目录指纹替代某一因子集的契约，也不能复用实现指纹已过期的历史产物；
- `factors build --start/--end` 会在 staging 目录完成计算后原子替换整个
  `data/factors/<factor-set>/`，不是对既有年度分区做增量追加；限定日期诊断也会缩短正式产物覆盖区间，
  未经用户明确授权不得在现有完整因子库上执行；
- 因子构建会同时保留 staging 输出与临时 memmap，并要求空闲空间至少为原始输出体积的两倍加 1 GiB；
  启动前必须核对磁盘空间，且不得并发写入同一 factor set；
- NaN、Inf、常数截面、零方差和极大有限值必须被显式处理，不能让相关系数或评估结果静默失真；
- IC、多空分组收益只用于因子诊断；最终可交易结论以受约束的 long-only 回测为准。

涉及上述语义的改动，至少需要一个能在改动前失败、改动后通过的聚焦回归测试。

### Tushare 同步契约

- `data sync` 的进度必须以真实分区完成数为准，并在 stderr 显示当前端点、分区、缓存命中数、新获取数、耗时、速率和 ETA；最终机器可读 JSON 保持只输出到 stdout；
- `--no-progress` 只能关闭终端进度显示，不得改变采集、缓存、清单或最终 JSON 的语义；
- 分区仅在 Parquet 与相邻清单同时存在、清单状态为 `complete`、查询指纹一致且文件 SHA-256 未变化时才可复用；损坏或不完整的缓存必须重新获取；
- 同步被中断或失败后，先检查已有 `run.json`、`run.log`、分区清单和 `data/raw/sync_manifest.json`。需要继续时使用相同的 `--through` 参数依靠缓存续跑，除非用户明确要求全量重抓，否则不得添加 `--force`；
- 一个 `TushareCollector` 的所有端点共用同一个 60 秒滑动窗口限流器；每次真实请求尝试都计入额度，包括提供方报错后的重试；
- `data.max_requests_per_minute` 必须是正整数。默认值 `190` 是项目级保守保护，不代表所有 Tushare 账户和端点都允许 190 次/分钟；遇到端点专有限额时应采用更严格限制；
- 修改采集阶段、缓存判定、重试、限流或进度输出时，必须同步更新 CLI、配置、README 和聚焦测试，并保持 stdout/stderr 契约可回归验证。

## 6. 命令与验证层级

安全的只读或轻量检查：

```bash
conda activate rquant
rquant doctor --skip-permission-check
rquant factors catalog
rquant factors catalog --factor-set qlib_alpha360
python -m pytest tests/test_cli.py -q
python -m pytest tests/test_catalog.py tests/test_factor_libraries.py tests/test_gtja191.py -q
python -m ruff check src tests
```

因子库或目录变更后，至少确认下列计数和顺序仍成立：

```bash
python -c "from rquant.factors.catalog import get_catalog; c=get_catalog(); print(len(c.specs)); print({s: len(c.select(s)) for s in c.factor_sets()})"
```

当前预期为唯一目录（unique catalog）`1936`，各因子集依次为 `qlib_alpha158=158`、`wq_alpha101=101`、`gtja191=190`、
`qlib_alpha360=360`、`china_chars=109`、`size_value_china=21`、`talib=125`、`jq240=233`、`oap=142`、`barra_cne6=38`、`tushare_tech=75`、`jkp153=144`、`hf_min=44`、`rdagent_v1=3`、`rdagent_v2=8`、`alt_flow=18`、`event_alpha=19`、`paper_alpha=34`、`rdagent_v5=3`、`rdagent_screen=66`、`paper_alpha2=23`、`oap_extra=9`、`oap_analyst=13`、`oap_jq_cnc=254`、`oap_jq_cnc_ic=78`、`jq240_hf_min=277`、`jq240_rdagent_v1=236`、`jq240_rdagent_v2=241`、`jq240_alt_flow=251`、`jq240_event_alpha=252`、`jq240_paper_alpha=267`、`jq240_rdagent_v5=236`、`jq240_rdagent_screen=299`、`jq240_paper_alpha2=290`、`jq240_paper_alpha2_dedup=282`、`jq240_paper_alpha2_ic=276`、`jq240_paper_alpha_hf_min=311`、`jq240_oap=375`、`jq240_paper_alpha_oap_extra=276`、`jq240_paper_alpha_oap_dedup=339`。还需运行对应后端的数值基准与执行测试，不能只验证目录名称。

复用既有因子库前，还要显式比较清单中的实现指纹与当前引擎指纹；`factors validate` 对分区、目录和
标准数据的校验不代替这一步：

```bash
python - <<'PY'
import json
from pathlib import Path

from rquant.factors.engine import FactorBuildConfig, create_factor_engine

for factor_set in ("qlib_alpha158", "wq_alpha101", "gtja191"):
    path = Path("data/factors") / factor_set / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    current = create_factor_engine(Path("data/cache"), FactorBuildConfig(factor_set=factor_set))
    print(factor_set, manifest.get("compilation_fingerprint"), current.compilation_fingerprint())
PY
```

两个指纹必须一致；缺失或不一致时，该产物只能作为历史结果保留，不得作为当前代码的可复用因子库。

完整快速测试：

```bash
conda activate rquant
python -m pytest -q
```

如果解释器或 `rquant` 导入来源检查未通过，不要把后续测试失败归因于业务代码，也不要声称完成验证。

以下命令可能访问网络、处理全量数据或长时间占用资源，除非用户明确要求启动，否则只给出准确命令、预计影响和产物位置，不要自行执行：

```bash
conda activate rquant
rquant doctor
rquant data sync --through YYYY-MM-DD
rquant data build-qlib
rquant data sync-fundamentals --through YYYY-MM-DD
rquant data build-reference
rquant factors build --factor-set qlib_alpha158
rquant factors validate --factor-set qlib_alpha158
rquant factors build --factor-set wq_alpha101
rquant factors validate --factor-set wq_alpha101
rquant factors build --factor-set gtja191
rquant factors validate --factor-set gtja191
rquant factors build --factor-set qlib_alpha360
rquant factors validate --factor-set qlib_alpha360
rquant factors build --factor-set china_chars
rquant factors validate --factor-set china_chars
rquant factors build --factor-set size_value_china
rquant factors validate --factor-set size_value_china
rquant factors build --factor-set talib
rquant factors validate --factor-set talib
rquant factors build --factor-set jq240
rquant factors validate --factor-set jq240
rquant factors build --factor-set barra_cne6
rquant factors validate --factor-set barra_cne6
rquant factors build --factor-set tushare_tech
rquant factors validate --factor-set tushare_tech
rquant factors build --factor-set jkp153
rquant factors validate --factor-set jkp153
rquant --universe main data sync-minutes --through 2026-12-08
rquant data build-minute-daily
rquant --universe main factors build --factor-set hf_min
rquant --universe main factors validate --factor-set hf_min
rquant data sync-alt --through 2026-12-08
rquant --universe main factors build --factor-set alt_flow
rquant --universe main factors validate --factor-set alt_flow
rquant data sync-events --through 2026-12-08
rquant --universe main factors build --factor-set event_alpha
rquant --universe main factors validate --factor-set event_alpha
rquant --universe main data sync-oap-extra --through 2026-12-08
rquant --universe main factors build --factor-set oap_extra
rquant --universe main factors validate --factor-set oap_extra
rquant data build-half-hour-daily
rquant --universe main factors build --factor-set rdagent_screen
rquant --universe main factors validate --factor-set rdagent_screen
rquant --universe sh_main factors build --factor-set oap_jq_cnc
rquant --universe sh_main factors validate --factor-set oap_jq_cnc
rquant walk-forward --model lgb --horizon 1d --factor-set jq240
rquant report RUN_ID
```

上述任何 `factors build` 都会替换同名 factor set 的完整现有目录；因此 Alpha360 的完整构建会替换
`data/factors/qlib_alpha360/`。`--start/--end` 只是缩小新产物的日期范围，不会创建独立诊断目录。

获得授权启动长任务后：

- 使用 CLI，而不是临时脚本直接调用内部 runner；
- 明确记录完整参数与目标日期；
- 续跑数据同步时优先复用已验证分区，并分别核对 `cached_artifacts` 与 `fetched_artifacts`，不得把进度条到达 100% 单独当作完成证据；
- 通过 stdout 返回的 `run_directory/run.json` 中的 `status`、`inputs`、`outputs` 和 `error` 判断结果；
- 同时核对 `run.log` 和约定产物，不能仅凭目录存在判断成功；
- 失败后先诊断已有运行，不要未经确认直接重新执行昂贵任务。

## 7. 安全边界

- 不删除或覆盖 `data/`、`runs/`、模型、缓存或用户文件；需要清理时先列出精确目标，并优先采用可恢复方式；
- 不执行 `git reset --hard`、批量 checkout、递归删除或其他破坏性命令；
- 不修改无关配置来让测试通过；
- 不联网查询或上传本地数据、token、持仓、日志和运行产物；
- 不新增依赖，除非现有依赖无法合理完成任务，并先说明必要性与锁定方式；
- 不删除、缩短或改写 `THIRD_PARTY_NOTICES.md` 和 `licenses/` 中适用于现有派生代码的声明；
- 不在未经授权的情况下发布、提交、推送或创建 PR。

## 8. 交付标准

最终回复应简洁且可审计，至少说明：

- 修改了什么及原因；
- 关键文件的准确路径；
- 实际执行的验证及结果；
- 未执行的长任务或真实数据验证；
- 任何已知风险、失败清单或下一步所需授权。

证据不足时明确写“未验证”，不要用推测补齐结论。

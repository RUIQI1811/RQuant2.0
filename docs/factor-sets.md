# 各因子集的说明

每个因子集的来源、所需数据、构建命令和回测结果。通用的构建、验证和评估命令见 `docs/user-guide.md` 第 6 节；
接入新因子集的步骤见 `docs/adding-factor-sets.md`。

## 目录总览

单因子目录共 **1936** 列；并集和选择型因子集只从源因子集复制列，不另外计数。列名和顺序是稳定契约，不暴露上游原始名称。
列数由 `tests/test_catalog.py` 等测试锁定；**文档里只在这张表维护**，增删因子集时改这里。核对命令：

```bash
python -c "from rquant.factors.catalog import get_catalog; c=get_catalog(); print(len(c.specs)); print({s: len(c.select(s)) for s in c.factor_sets()})"
```

| 因子集 | 列数 | 列名 | 内容 |
| --- | --- | --- | --- |
| `qlib_alpha158` | 158 | `a158_001` 至 `a158_158` | Qlib Alpha158 |
| `wq_alpha101` | 101 | `a101_001` 至 `a101_101` | WorldQuant Alpha101 |
| `gtja191` | 190 | `gtja_001` 至 `gtja_191` | 国泰君安 191，排除 `gtja_030` |
| `qlib_alpha360` | 360 | `a360_001` 至 `a360_360` | 六组归一化 OHLC、VWAP、成交量各取 60 个滞后期，不是 360 条独立信号 |
| `china_chars` | 109 | `cnc_001` 至 `cnc_109` | 中国 A 股股票特征：流动性、风险、动量、盈利、价值、投资等 |
| `size_value_china` | 21 | `svc_001` 至 `svc_021` | Liu-Stambaugh-Yuan 的规模、EP、异常换手率、CH-3/CH-4 载荷 |
| `talib` | 125 | `ta_001` 至 `ta_125` | TA-Lib 技术指标 64 列、K 线形态 61 列 |
| `jq240` | 233 | `jq_001` 至 `jq_233` | 按聚宽因子库公开定义重写，**默认因子集** |
| `oap` | 142 | `oap_001` 至 `oap_142` | Open Source Asset Pricing 的 212 个信号里能用 Tushare 构造的 |
| `barra_cne6` | 38 | `cne6_001` 至 `cne6_038` | Barra CNE6 风格描述子 |
| `tushare_tech` | 75 | `tst_001` 至 `tst_075` | Tushare `stk_factor_pro` 技术指标，本地重算 |
| `jkp153` | 144 | `jkp_001` 至 `jkp_144` | Jensen-Kelly-Pedersen 153 个特征里能构造的 |
| `hf_min` | 44 | `hfm_001` 至 `hfm_044` | 1 分钟线算出的日内统计量：已实现偏度、尾盘收益、价量相关、聪明钱等 |
| `rdagent_v1` | 3 | `rda1_001` 至 `rda1_003` | RD-Agent 第一轮 |
| `rdagent_v2` | 8 | `rda2_001` 至 `rda2_008` | RD-Agent 第二轮 |
| `alt_flow` | 18 | `altf_001` 至 `altf_018` | 资金流、融资融券、龙虎榜 |
| `event_alpha` | 19 | `evta_001` 至 `evta_019` | 业绩预告、股东户数、增减持、回购、解禁、大宗交易、北向持股、质押等事件 |
| `paper_alpha` | 34 | `ppr_001` 至 `ppr_034` | 在 A 股有实证的论文和研报因子：相邻代码和相关股票的溢出、涨跌停、显著性、分钟线量价 |
| `rdagent_v5` | 3 | `rda5_001` 至 `rda5_003` | RD-Agent 第五轮 |
| `rdagent_screen` | 66 | `rds_001` 至 `rds_066` | RD-Agent 五轮按 2015–2021 年单因子 IC 重筛的固定名单 |
| `paper_alpha2` | 23 | `pp2_001` 至 `pp2_023` | 2020 年以后中国因子论文第二批，只用日线 |
| `oap_extra` | 9 | `oapx_001` 至 `oapx_009` | `oap` 当时缺数据的 9 个信号 |
| `oap_analyst` | 13 | `oapa_001` 至 `oapa_013` | `oap` 缺的 13 个分析师预测和评级信号，还没有用真实数据构建 |

| 选择型和并集 | 列数 | 组成 |
| --- | --- | --- |
| `oap_jq_cnc` | 254 | oap、jq240、china_chars 去重（秩相关 0.8，按覆盖率留），只适用于 `sh_main` |
| `oap_jq_cnc_ic` | 78 | 同三个库按 2020 年以后 `main` 上的 Rank IC 挑，**样本内** |
| `jq240_hf_min` | 277 | jq240 + hf_min |
| `jq240_rdagent_v1` | 236 | jq240 + rdagent_v1 |
| `jq240_rdagent_v2` | 241 | jq240 + rdagent_v2 |
| `jq240_alt_flow` | 251 | jq240 + alt_flow |
| `jq240_event_alpha` | 252 | jq240 + event_alpha |
| `jq240_paper_alpha` | 267 | jq240 + paper_alpha，**现在的研究基准，也是实盘 LightGBM 用的** |
| `jq240_rdagent_v5` | 236 | jq240 + rdagent_v5 |
| `jq240_rdagent_screen` | 299 | jq240 + rdagent_screen |
| `jq240_paper_alpha2` | 290 | jq240 + paper_alpha + paper_alpha2 |
| `jq240_paper_alpha2_dedup` | 282 | 同上，去掉 8 个和旧列秩相关 ≥ 0.80 的列 |
| `jq240_paper_alpha2_ic` | 276 | 同上，paper_alpha2 只留过了 Rank IC 粗筛的 9 列 |
| `jq240_paper_alpha_hf_min` | 311 | jq240 + paper_alpha + hf_min |
| `jq240_oap` | 375 | jq240 + oap |
| `jq240_paper_alpha_oap_extra` | 276 | jq240 + paper_alpha + oap_extra |
| `jq240_paper_alpha_oap_dedup` | 339 | jq240 + paper_alpha + oap 去重后留下的 72 列（秩相关 0.7） |

回测结论见下面各节和 `docs/PROJECT_STATUS.md` 第 3 节。旧的 `combined`（Alpha158 + Alpha101）已移除，代码不再读取 `data/factors/combined`。

## 各因子集的契约

改动、重建或注册某个因子集前先读它那一条；新增因子集时在这里加一条。

- `oap_jq_cnc` 是选择型因子集，成员锁定在 `src/rquant/factors/libraries/oap_jq_cnc.py`（当前 254 列）：oap、jq240、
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
- `jq240_paper_alpha_oap_dedup` 是 jq240、paper_alpha 和去重后 oap 的 339 列并集：去掉的 70 列和各自最像的列写死在
  `jq240_paper_alpha_oap_dedup.REPEATED`，由 `scripts/factor_selection/dedup_new_columns.py` 只按相关性选出，不要改；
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

## 构建 GTJA191

GTJA191 当前构建 190 条公式：186 条只依赖标准 OHLCV、成交额和 VWAP，另外 4 条需要指数序列：

- `gtja_075`、`gtja_149`、`gtja_181`、`gtja_182` 使用标准数据中的沪深 300 日线；构建器自动从
  `data/canonical/reference/index_daily.parquet` 选择 `000300.SH`，缺失时兼容 `399300.SZ`；
- `gtja_030` 的公式只保留在 Pandas 参考实现 `tests/panel_reference/gtja191.py` 中，因当前缺少可审计的逐日
  `mkt`、`smb`、`hml` 风格收益，暂时不注册到构建目录。

构建命令：

```bash
rquant factors build --factor-set gtja191
rquant factors validate --factor-set gtja191
```

结果写到 `data/factors/gtja191/year=YYYY/factors.parquet` 和
`data/factors/gtja191/manifest.json`；清单会记录沪深 300 文件哈希。

公式以国泰君安[《数量化专题之九：基于短周期价量特征的多因子选股体系》](https://guorn.com/static/upload/file/3/134065454575605.pdf)
附录为基准。原报告中
`Alpha159` 的 `HGIH` 按 `HIGH` 修正并保留其原始加权式；`Alpha181` 的分母 `SUM` 缺少窗口参数，
实现采用与分子一致的 20 日窗口，并在源码 `GTJA191_FORMULA_NOTES` 中固定这些解释。

GTJA191 由 KunQuant 编译执行，首次构建需要本机 C++ 编译器，编译耗时取决于平台与图规模。原 Pandas
实现保留在 `tests/panel_reference/gtja191.py`，测试逐格比对全部 190 条公式。为保证跨编译器、跨 CPU 结果一致：
截面 `rank` 和时序 `ts_rank` 先把输入保留 40 位有效二进制位并把绝对值小于 1e-12 的值置 0，使理论上相等的值
严格并列；该库编译时关闭 FMA 合并（GCC/Clang 的 `-ffp-contract=off`，MSVC 默认不合并）。

## 合并去重因子集 oap_jq_cnc

`oap_jq_cnc` 是选择型因子集：不重算公式，从已构建的 `oap`、`jq240`、`china_chars` 复制所选列，因此必须先在
`sh_main` 上构建这三个库。候选是这三个 2020 年以后表现最好的基础库的全部 484 个因子（oap 142、jq240 233、
china_chars 109），只去掉重复：

- 相似度：两两因子的截面 Spearman 相关系数绝对值，在 sh_main 因子库上从 2008-05-12 到 2026-10-20 每 5 个交易日取
  一天（897 天）求平均（`scripts/factor_selection/select_remove_duplicates.py`，2026-12-21 已删除，可从 git 历史 `147851d` 取回；用
  `rquant.factors.selection.RankCorrelationAccumulator` 的矩阵乘法计算，与 pandas 的逐对 Spearman 一致）；
- 同类里留哪个：先留覆盖率高的（保留两位小数），再按因子库顺序，不用任何收益、IC 或做多端信息，所以 2020 年及
  以后对它仍是样本外；
- 阈值 0.8：与已保留因子的相关系数绝对值达到 0.8 就剔除，剩 254 个：oap 103、jq240 107、china_chars 44（0.7 时
  214 个，0.9 时 332 个）。

成员锁定在 `oap_jq_cnc.py`，由 `scripts/factor_selection/select_by_coverage.py` 生成。

```bash
rquant --universe sh_main factors build --factor-set oap_jq_cnc
rquant --universe sh_main factors validate --factor-set oap_jq_cnc
rquant --universe sh_main walk-forward --model lgb --horizon 1d --factor-set oap_jq_cnc
```

sh_main 上的 LGB 1d walk-forward（top 50 每 5 天调仓；年化 / 夏普 / 最大回撤）：

| 因子集 | run | 2013-2026 | 2020-2026 | 2022 年以后 | 2022 年以后去掉 2025 年的夏普 | 2020 年以来 / 2022 年以来累计 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| oap_jq_cnc（254） | `20261028T191159Z-0a324a7c` | 30.5% / 1.06 / -42.6% | 19.3% / 0.79 / -39.5% | 15.3% / 0.65 / -39.5% | 0.33 | +217% / +92% |
| jq240 | `20261027T202921Z-41fb3dde` | 29.1% / 1.02 / -44.1% | 22.5% / 0.88 / -33.0% | 19.1% / 0.76 / -33.0% | 0.43 | +277% / +123% |
| oap | `20261027T185453Z-39c99759` | 23.2% / 0.87 / -50.0% | 22.5% / 0.89 / -42.6% | 18.9% / 0.76 / -42.6% | 0.42 | +277% / +122% |
| china_chars | `20261027T183236Z-2e1c2526` | 23.4% / 0.88 / -45.4% | 19.0% / 0.80 / -40.3% | 12.4% / 0.57 / -40.3% | 0.29 | +212% / +71% |

全期是做过的所有因子集里最好的（2018 年 +6.0%，另外三个都亏），但提升集中在 2013-2019 年；2020 年以后不如单独的 jq240。

成员保留源规范列名与原值，`direction` 是 sh_main 2020 年以后 RankIC 的符号，只作元数据，存储值不取负；树模型不受符号影响。
此前的 Hquality、recent、recent_sh_main、remove_duplicates 等按单因子效果或收益挑选的因子集已删除，需要时可从 git 历史找回。

## 中国 A 股股票特征 china_chars

`china_chars` 按 [Quantactix/ChinaAShareEquityCharacteristics](https://github.com/Quantactix/ChinaAShareEquityCharacteristics)
公布的特征定义（月频、基于 CSMAR，源自 Hou-Xue-Zhang 异象列表）用 Tushare 数据独立重写，没有使用其代码；
每个特征都改成在可知当天的日频 point-in-time 值。它依赖上节的参考数据和财报：

```bash
rquant data sync-fundamentals --through 2026-08-04
rquant data build-reference
rquant factors build --factor-set china_chars
rquant factors validate --factor-set china_chars
rquant walk-forward --model lgb --horizon 1d --factor-set china_chars
```

口径：

- 一个月按 21 个交易日、一个季度 63 个、一年 252 个；滚动回归、波动和偏度默认 120 日窗口、至少 40 个观测；
- 市场模型和三因子模型使用参考数据中的市场收益、SMB、HML，不扣无风险利率（只影响截距）；
- Dimson beta 的领先项只用到当日已知的市场收益，即窗口截至前一日；
- 财报取首次披露值；一个报告期在公告日（非交易日顺延到下一交易日）起可用，而且必须等所有更早的已披露报告期
  都已公告，因此滞后报告期不会比锚定报告期更新；利润表和现金流量表由累计值换算为单季值，估值比率用滚动四季；
- 停牌日不输出特征。

原始 118 个特征中，Tushare 当前权限拿不到或原实现未完成的 10 个未纳入：员工数（hn、lfe）、广告费（adm、gad）、
CH-4 因子载荷（mkt_beta、vmg_beta、smb_beta、pmo_beta）、q 因子残差矩（idvq、idsq）；原项目的 tail 未完成，也未纳入。
因子清单的 `reference_inputs` 记录所读参考文件的哈希。

## Size and Value in China 因子集 size_value_china

`size_value_china` 按 Liu、Stambaugh、Yuan（2019，JFE）“Size and Value in China”公布的 CH-3/CH-4 定义用 Tushare
独立实现。`rquant data build-reference` 先从全 A 股截面构建日度因子收益 `reference/ch4_factors.parquet`
（`src/rquant/data/ch4_factors.py`）：

- 每月第一个交易日用截至上一交易日（上月最后交易日）的数据分组，持有一个月；日收益按前一日总市值加权；
- 样本为代码以 60、00、30 开头的沪深主板和创业板股票，上市满 6 个月，过去 250 个交易日至少 120 天有交易、
  上个月至少 15 天有交易（春节所在月份全市场不足 20 个交易日时，改为至少该月交易日的 75%）；按总市值剔除最小的 30%（壳价值污染），剔除在交易过滤之前排序；
- 规模为总市值（含非流通股）；EP 为 `1 / pe_ttm`。论文用最近披露的年化扣非净利润，Tushare 全市场日频只有
  滚动四季净利润，所以用它代替；`pe_ttm` 对亏损公司为空，这些股票按论文对负 EP 的处理放入成长组；
- 异常换手率为近 20 日平均日换手（成交股数 / 总股本）除以近 250 日平均；
- 规模按中位数两分，EP 与异常换手率按剩余样本的 30%/70% 分位三分；`smb`、`vmg` 来自规模 x EP，`pmo` 在规模组内
  做多低异常换手（悲观）、做空高异常换手（乐观），`smb4` 是 EP 中性与换手中性 SMB 的平均（CH-4 的规模因子）；
  `mkt` 是剩余样本的市值加权收益，不扣一年期存款利率（只影响截距）。

个股列（日频、停牌日为空）：

- `size`、`ep`、`abturn`：上述三个分组变量本身；
- `ch3_*`：对 `mkt`、`smb`、`vmg` 的 120 日滚动回归载荷与残差波动；
- `ch4_*`：对 `mkt`、`smb4`、`vmg`、`pmo` 的 120 日载荷、残差波动、R²；`*_y` 为 250 日载荷、残差波动与截距；
- `ch4_resrev`：120 日拟合中最近 21 日残差的均值 / 标准差（残差反转）；`ch4_resmom`：250 日拟合中 t-249..t-21
  日残差的均值 / 标准差（残差动量）。

沪深 300 成分股基本都不在最小 30% 中，所以剔除只影响因子收益的构建，不影响个股样本。

```bash
rquant data build-reference
rquant factors build --factor-set size_value_china
rquant factors validate --factor-set size_value_china
rquant walk-forward --model lgb --horizon 1d --factor-set size_value_china
```

## TA-Lib 因子集 talib

`talib` 将仓库内的 TA-Lib 0.8.1 C 函数编译到 KunQuant 图中，逐只股票计算；
`TA-Lib==0.8.2` Python 包用于独立对照测试。定义锁定在 `src/rquant/factors/libraries/talib_indicators.py`：

- 只用 OHLCV，不需要参考数据；每只股票先去掉停牌和上市前的空行，再按自身连续交易日计算，所以 EMA、Wilder 平滑、
  希尔伯特变换等递归指标不会被停牌缺口重置；每只股票最初 `lookback` 个交易日（TA-Lib 无值，K 线形态会给占位 0）为空；
- 范围是经典 TA-Lib 0.4 的函数表，不含数学运算与数学变换；TA-Lib 0.6 以后新增的指标未纳入；
- 后复权价格的水平对每只股票是任意的，所以价格单位的输出都做了无量纲化：均线类（SMA、EMA、KAMA、MAMA、SAR、
  线性回归等）为 `指标 / close - 1`，价差类（MACD、DM、TRANGE、STDDEV、斜率、HT_PHASOR）为 `指标 / close`，
  布林带改为 %B 与带宽，OBV、AD 为 20 日累计线变化除以这 20 日成交量，ADOSC 除以 10 日均量；
  `tests/test_talib_indicators.py` 用价格乘 7、成交量除 7 的数据验证全部输出不变；
- 去掉了与另一个已发布输出成精确仿射关系的列（ROCP/ROCR/ROCR100、CMO = 2·RSI − 100、MA、TYPPRICE、WCLPRICE、VAR、
  ATR）和近似重复的列（MACDFIX、MACDEXT、SAREXT、MAVP、MOM、APO）；LINEARREG_ANGLE 依赖价格尺度、BETA 缺少市场输入，
  也未纳入；
- 61 个 K 线形态输出为 TA-Lib 原值：形态完成当天看涨 +100 / 看跌 -100（少数形态为 ±200），否则为 0。

因子清单的实现指纹包含公式模块和仓库内的 TA-Lib C 源码，修改这些实现会使旧的 `data/factors/talib` 失效。

```bash
rquant factors build --factor-set talib
rquant factors validate --factor-set talib
rquant walk-forward --model lgb --horizon 1d --factor-set talib
```

## 聚宽因子集 jq240

`jq240` 按聚宽（JoinQuant）因子库 `jqfactor` 公开的因子名称与定义独立重写，不使用聚宽代码或数据，只用 Tushare，
定义锁定在 `src/rquant/factors/libraries/jq240.py`，来源名就是聚宽因子名（如 `roe_ttm`、`VOL20`、`BIAS10`、`size`）。
九个类别：质量 66、基础科目及衍生 36、情绪 36、动量 34、每股 15、技术 15、风险 12、风格 10、成长 9。

- 财报取 `fundamentals.parquet` 的首次披露值，沿用 `china_chars` 的季度网格：报告期在公告日之后、且更早报告期都已
  公告后才可用；`_ttm` 为最近四个单季之和，聚宽按报告期给出的非 TTM 流量项取最近单季，资产负债项取最近报告期，
  “平均”余额为本期与上年同期的均值，同比增长除以基期绝对值；
- 价量指标在每只股票自己的交易日上计算（停牌行先剔除再写回为空），窗口数的是有行情的天数；
  均线、EMA、布林带、MACD 按聚宽口径除以收盘价，ATR 与多空力道也除以收盘价，`price_no_fq` 是 daily_basic 的不复权收盘价；
  成交量是标准数据的复权成交量，成交额为元，换手率为 daily_basic 的流通股换手率（%）；
- 风格因子按聚宽文档的 Barra CNE5 描述子计算（beta 半衰期 63、RSTR 504 日滞后 21 日、DASTD/CMRA/HSIGMA 等），
  截面标准化、排序和正交化只用当日的研究股票池成员（默认沪深 300），市场收益为参考数据中的全 A 市值加权收益；缺失的描述子按权重比例分摊；
- 未实现：`non_recurring_gain_loss` 与 `adjusted_profit_to_total_profit`（需要 `fina_indicator` 的扣非净利润），
  以及风格因子中依赖分析师预期的 EPIBS、EGRLF、EGRSF（其权重按比例分给其余描述子）。

`jq240` 需要的财报字段比 `china_chars` 多，`FUNDAMENTAL_ENDPOINT_FIELDS` 增加字段后旧的财报分区查询指纹会失效，需要
重新同步（`csi300` 股票池约一万个分区，按默认限流约一小时）并重建参考数据；`fundamentals.parquet` 的哈希随之改变，
已构建的 `china_chars` 也要重建。`tests/test_jq240.py` 用截断数据重算、停牌窗口与直接公式回归验证。

```bash
rquant data sync-fundamentals --through 2026-08-04
rquant data build-reference
rquant factors build --factor-set jq240
rquant factors validate --factor-set jq240
rquant walk-forward --model lgb --horizon 1d --factor-set jq240
```

## Open Source Asset Pricing 因子集 oap

`oap` 按 Open Source Asset Pricing（Chen and Zimmermann, “Open Source Cross-Sectional Asset Pricing”，openassetpricing.com）
`SignalDoc` 中 212 个 Predictor 信号的公开定义独立重写，不使用其代码或数据，只用 Tushare，定义锁定在
`src/rquant/factors/libraries/oap.py`，来源名就是 OAP 简称（如 `Mom12m`、`AssetGrowth`、`IdioVol3F`）。114 个 Placebo
信号不在其中。142 个已实现：价格 36、交易 11、会计 84（估值、盈利、投资与应计、R&D）、其他 4、事件 7（含
AnnouncementReturn）。

- 月度定义改为日频：一个月 21 个交易日，一年 252 个；需要月收益序列的信号（Beta、Coskewness、std_turn、VolumeTrend、
  ResidualMomentum、BetaTailRisk、VarCF 等）在以当日结尾、互不重叠的 21 日块上计算，因此每天更新；
- 财报沿用 `china_chars` 的季度网格（首次披露值、公告日后且更早报告期均已公告才可用）：Compustat 年度流量改为最近四个
  单季之和，资产负债项取最近报告期，“一年前”为四个季度前；Compustat 科目与 Tushare 字段的对应见 `ITEMS`；
- 市值为日度总市值；股利为 daily_basic 的 `dv_ttm` 乘总市值，过去 12 个月股利总额变化超过 5% 的日子视为一次派息变动，
  DivSeason/DivYieldST 以 11–12 个月前是否有变动判断下月是否派息；需要剔除送转的股数（ShareIss1Y/5Y、PS）用
  总股本 × 不复权价 / 复权价；
- 截面步骤（五分位标记、行业均值/中位数、截面回归、Herfindahl）只用当日研究股票池成员（默认沪深 300），行业为申万一级；
- 美股样本过滤（股价低于 5 美元、交易所、股票代码、SIC 金融业剔除等）不再使用；定义本身的限制保留（FirmAgeMom 只取最年轻
  五分之一，MomVol 只取换手率最高三分之一）；美国特有常数换成 A 股口径（法定税率 2008 年前 33%、之后 25%；ShareVol
  用沪深 300 换手率三分位代替美股 5%/10% 阈值）。

没做进这个库的 70 个及当时的原因记录在 `OAP_SKIPPED`（其中 22 个后来做进了下面的 `oap_extra` 和 `oap_analyst`）：分析师预期与评级 20 个（IBES）、13F 机构持仓 8 个、个股期权 9 个，以及
专利、广告费、员工数、订单储备、养老金、分部数据、信用评级、融券余额、PIN、股份回购、递延收入（2018–2020 年预收款项
改为合同负债）、需要 8 年 R&D 的 RDAbility（Tushare 研发费用 2018 年起才单列）、11 年以上的季节性（行情从 2008 年开始）等。
R&D 类信号（RD、RDcap、SurpriseRD、RDIPO）在 2018 年以前为空。

`oap` 用到的现金流量表字段（吸收投资、取得借款、发行债券、偿还债务收到/支付的现金）和资产负债表字段（应交税费、递延所得税
负债）与 `jkp153` 相同，新增字段后需重新 `data sync-fundamentals` 与 `data build-reference`，已构建的
`china_chars`、`jq240` 也要重建。`tests/test_oap.py` 用截断数据重算、直接公式、派息事件与截面成分股回归验证。

```bash
rquant data sync-fundamentals --through 2026-08-04
rquant data build-reference
rquant factors build --factor-set oap
rquant factors validate --factor-set oap
rquant walk-forward --model lgb --horizon 1d --factor-set oap
```

`jq240_oap`（375 列，2026-12-27）：用户要求把 oap 和 jq240 放在一起试。并集含两个库的全部列，没有按收益挑选。以前没跑过这个组合：
`main` 上只有 oap 单独（`20261119T205324Z-dc3bc9f6`）和三个库去重后的 `oap_jq_cnc`，都只有 1 个种子。规则在跑之前写死：

- `jq240_oap` 和 `jq240` 比，`main`，LGB 1 日标签，`--first-year 2015 --through 2026-12-08`，种子 42 至 46 配对，top50 每天最多换 5。
  不加的一边用已有的 5 个 jq240 run（`blend5-jq240-seeds42-46`）。
- 按 `docs/group-test.md` 判定：2022 年以后 Rank IC 差 t ≥ 2.99（登记的第 18 组；开跑前又登记了别的组就按脚本算出的门槛）、前 10% 收益差 t ≥ 2，
  2015 至 2021 年两个差都大于 0。旧标准照旧同时报告。
- 只有通过了，才再登记一行，跑 `jq240_paper_alpha` 加 oap 对 `jq240_paper_alpha`：现在研究用的因子集已经含 paper_alpha，这一步也通过才加进去。
- oap 单独在 2022 年以后的结果以前看过（研究口径 Sharpe 1.07，jq240 0.93），所以通过了也不算干净的样本外。

```powershell
rquant --universe main factors build --factor-set jq240_oap
rquant --universe main factors validate --factor-set jq240_oap
# 种子 42 至 46 各一条，按 docs/job-queue.md 排队
rquant --universe main walk-forward --model lgb --horizon 1d --factor-set jq240_oap --first-year 2015 --through 2026-12-08 --seed 42 --resume
python scripts/analysis/group_test.py --group oap --base <jq240 的 5 个 run> --new <jq240_oap 的 5 个 run> --base-blend <run> --new-blend <run> --output runs/factor_sets/jq240_oap/group_test
```

**结果（2026-12-29）：没有通过，不加。** 5 个种子的预测平均，加 oap 减 jq240，括号里是 Newey-West t：

| | 2015 至 2021 年 | 2022 年以后 |
| --- | --- | --- |
| Rank IC 差 | -0.0012（-1.39） | -0.0001（-0.07） |
| 前 10% 每年的收益差 | -1.5%（-0.89） | -0.7%（-0.23） |

| 净年化 / Sharpe / 最大回撤 | 2015 年以后 | 2015 至 2021 年 | 2020 年以后 | 2022 年以后 |
| --- | --- | --- | --- | --- |
| jq240 | 29.5%/0.96/-43.4% | 38.7%/1.17/-43.4% | 20.5%/0.76/-37.4% | 17.4%/0.66/-37.4% |
| jq240_oap | 38.4%/1.15/-41.2% | 46.2%/1.33/-37.5% | 33.4%/1.07/-41.2% | 27.9%/0.91/-41.2% |

- 模型对股票排序的能力没有变，top50 的净收益却高了：2022 年以后合并版的日净收益差每年 +8.9%（t 2.12），旧标准仍没过，因为种子 42 加了 oap 更低（18.6% 对 21.1%），
  5 对平均是每年 +4.8%（t 1.27）。只有净收益变好，前 10% 收益和 Rank IC 都没有变好，按规则不算证明有用；多出的收益从哪来没有查。
- 按写死的规则，不再跑 `jq240_paper_alpha` 加 oap，也不从 oap 里换子集重试。
- run：`blend5-jq240_oap-seeds42-46`，种子 42 至 46 依次是 `20261229T075735Z-27df1ae4`、`20261229T083924Z-57e45465`、`20261229T091745Z-10c96656`、
  `20261229T095206Z-eec0d121`、`20261229T102406Z-c08c4bc8`；检验输出在 Windows 的 `runs\factor_sets\jq240_oap\group_test\`。

`jq240_paper_alpha_oap_dedup`（2026-12-30）：用户看到上面的结果后指出「加入之前要先去重啊」。上一次确实是直接合并，没有去重。
这次先去重再测，规则在算任何相关性和收益之前写死：

- 去重只看相关性，不看收益：`main` 成分股，2015 至 2021 年每 5 个交易日算一次截面秩相关（只用两列都有值的股票，至少 100 只），取日均。
  oap 的列按有值的比例从高到低看，和 jq240、paper_alpha 的任何一列，或者已经留下的 oap 列，相关绝对值 ≥ 0.7 就去掉。旧因子都不动，也不拿 oap 换旧的。
- 和 `jq240_paper_alpha` 比，不再和 jq240 比：现在研究和实盘用的都是这一套，过了就能直接决定加不加。
  `main`，LGB 1 日标签，`--first-year 2015 --through 2026-12-08`，种子 42 至 46 配对，top50 每天最多换 5。不加的一边用已有的 5 个 run（`blend5-jq240_paper_alpha-seeds42-46`）。
- 按 `docs/group-test.md` 判定：2022 年以后 Rank IC 差 t ≥ 3.02（登记的第 20 组；算结果之前又登记了别的组就按脚本算出的门槛）、
  前 10% 收益差 t ≥ 2，2015 至 2021 年两个差都大于 0。旧标准照旧同时报告。
- 这是看过上一次结果以后的第二次尝试，所以单独算一组。只跑这一个去重版本，不换门槛、不换清单再试。过了只加进研究用的因子集，实盘不变。

```powershell
python scripts/factor_selection/dedup_new_columns.py --new oap --old jq240 paper_alpha --output runs/factor_sets/oap_dedup/dedup
rquant --universe main factors build --factor-set jq240_paper_alpha_oap_dedup
rquant --universe main factors validate --factor-set jq240_paper_alpha_oap_dedup
# 种子 42 至 46 各一条，按 docs/job-queue.md 排队
rquant --universe main walk-forward --model lgb --horizon 1d --factor-set jq240_paper_alpha_oap_dedup --first-year 2015 --through 2026-12-08 --seed 42 --resume
python scripts/analysis/group_test.py --group oap_dedup --base <jq240_paper_alpha 的 5 个 run> --new <5 个 run> --base-blend <run> --new-blend <run> --output runs/factor_sets/oap_dedup/group_test
```

**去重结果（2026-12-30，还没看任何收益）**：142 列去掉 70 列，留 72 列，合起来 339 列。53 列和 jq240 某列重复（其中 9 列相关约 0.99 以上，
基本是同一个因子），17 列只和别的 oap 列重复；没有一列是因为 paper_alpha 去掉的。清单和最像的列在 `jq240_paper_alpha_oap_dedup.REPEATED`。
留下的列里有 5 列有值的股票不到一半（规则没有覆盖率下限，照规则留着）。

**为什么上次没用（2026-12-30，只读诊断，定好清单和规则以后才看，没有用来改清单）：** 约一半是重复，剩下的单个很弱，不是近年才失效。

| 行业 + 市值中性化后的单因子 Rank IC（1 日标签） | 列数 | 绝对值中位数，2015 至 2021 年 / 2022 年以后 | ≥ 0.01 的列数，同前 |
| --- | --- | --- | --- |
| jq240 | 233 | 0.0146 / 0.0144 | 137 / 138 |
| paper_alpha | 34 | 0.0317 / 0.0319 | 30 / 32 |
| oap 去掉的 | 70 | 0.0089 / 0.0102 | 32 / 34 |
| oap 留下的 | 72 | 0.0031 / 0.0029 | 11 / 18 |

- 2015 至 2021 年 ≥ 0.01 的 oap 列，43 列里 41 列在 2022 年以后同方向仍 ≥ 0.01。只做行业中性化时结论相同。
- 留下的 72 列对 267 个旧列的截面秩回归，调整后 R² 中位数 0.40，24 列 ≥ 0.5；去掉的 70 列中位数 0.86。
- `jq240_oap` 的模型每年有 24% 至 47% 的 gain 用在 oap 列上，用得多但没有让排序更准。
- 上次多出的净收益：12 年里 10 年为正，2020 年以后合并版日净收益差 t 3.18，不是靠更小的股票（持仓市值中位数 38.1 亿元对 36.8 亿元），也不是一两只股票。
  但时段是事后看的，5 对种子平均在 2022 年以后 t 只有 1.27，Rank IC 和前 10% 收益都没有变好，所以真假仍说不清，判定不变。
- 数据在 Windows 的 `runs\factor_sets\oap_dedup\why\`（单因子统计来自 `runs\factor_screen\m1\stats`）。

**判定结果（2026-12-30，数据到 2026-12-08）：没通过，不加，实盘不变。** 去重以后仍然没有让排序更准，所以「没去重」不是它没用的主要原因。

| 加 72 列减不加（5 个种子平均的预测） | 2015 至 2021 年 | 2022 年以后 | 标准 |
| --- | --- | --- | --- |
| Rank IC 差 | -0.0020（t -2.60） | -0.0017（t -1.00） | 2022 年以后 t ≥ 3.04，以前 > 0 |
| 前 10% 收益差，每年 | -3.5%（t -2.59） | -1.3%（t -0.52） | 2022 年以后 t ≥ 2，以前 > 0 |

| 扣费后年化 / Sharpe / 最大回撤 | 不加（267 列） | 加 72 列（339 列） |
| --- | --- | --- |
| 2015 年以后 | 37.3% / 1.11 / -44.3% | 36.8% / 1.11 / -41.7% |
| 2020 年以后 | 33.9% / 1.07 / -42.3% | 35.4% / 1.11 / -41.7% |
| 2022 年以后 | 29.1% / 0.93 / -35.8% | 32.7% / 1.02 / -41.7% |

- 5 个种子各自的 Rank IC 差在两段里都是负的。2022 年以后 5 对种子的净年化差都为正（+1.4 至 +9.2 个百分点，平均 +4.5），
  但日净收益差 t 只有 0.73（5 对平均 1.12），在噪声内。登记第 21 组以后门槛是 3.04，按 3.02 看结论也一样。
- 2015 年拖累最大（Rank IC 差 -0.0137，当年净收益 78.7% 对 120.5%），原因没查。去掉 2015、2016 年，2017 至 2021 年 Rank IC 差 +0.0004（t 0.55），也没有提升。
- run：`blend5-jq240_paper_alpha_oap_dedup-seeds42-46` 对 `blend5-jq240_paper_alpha-seeds42-46`；种子 42 至 46 是 `20261230T110239Z-7b75d3d9`、
  `20261230T114156Z-69d32384`、`20261230T121935Z-5de03397`、`20261230T125549Z-5d828b67`、`20261230T133254Z-4905e925`。

## Open Source Asset Pricing 补充因子集 oap_extra 和 oap_analyst

2026-12-27 用户要求把 `oap` 没做、但数据能拿到的信号补上。`oap` 跳过的 70 个里，用现在的 Tushare 账号能按原定义做的有 22 个，全部收进来，
**只按数据能不能拿到定，不看任何收益**。另外 48 个（19 个只能找替代品近似，29 个没有数据）在 `OAP_STILL_SKIPPED`。
做成两个新库、不改 `oap`，已建好的 142 列因子库不用重建。`oap_extra` 已在 `main` 上用真实数据构建并通过校验（2026-12-28）；`oap_analyst` 在等数据下完，还没有回测。`oap_extra` 的整组判定没通过（2026-12-29，见本节末尾）。

定义依据是 OAP 公开的信号说明和各篇论文，没有读它的代码；和原文不同的地方都写在两个模块的开头。

`oap_extra`（`src/rquant/factors/libraries/oap_extra.py`，9 列）：

| 列 | 信号 | 含义 | 要的数据 |
| --- | --- | --- | --- |
| 001–004 | MomSeason11YrPlus、MomOffSeason11YrPlus、MomSeason16YrPlus、MomOffSeason16YrPlus | 第 11–15 年、第 16–20 年里同月和其他月的平均收益 | 1993–2008 年日线和复权因子（新下载） |
| 005 | ShortInterest | 前一天的融券余额 / 总市值；不能融资融券的股票为空 | `margin_detail`（已有） |
| 006 | ShareRepurchase | 一年内有回购在实施或完成 | `repurchase`（已有） |
| 007 | BetaLiquidityPS | 对市场流动性变化的 60 个月 beta（控制三因子） | 日线（已有） |
| 008 | DelDRC | 递延收入（预收款项 + 合同负债）一年的变化 / 平均总资产 | 合同负债（新下载） |
| 009 | AgeIPO | 上市 3–36 个月的股票，公司成立到现在的年数 | 公司成立日期（新下载） |

`oap_analyst`（`src/rquant/factors/libraries/oap_analyst.py`，13 列）：盈利预测修正（AnalystRevision、REV6）、预测水平（FEPS、sfe）、预测分歧
（ForecastDispersion）、覆盖券商变化（ChNAnalyst）、评级和评级变化（ConsRecomm、ChangeInRecommendation、UpRecomm、DownRecomm）、
盈利超预期连续同向（EarningsStreak）、高应计股票的预测方向（ChForecastAccrual）、评级加融券（Recomm_ShortInterest）。

使用时要知道：

- 每家券商取最近一份预测，最多用 180 天，报告日之后的下一个交易日才用；预测年度是还没出年报的第一个年度。
- 预测用净利润，不用每股收益，避免送转股被当成预测下调。`EarningsStreak` 用年度盈利，因为国内券商很少做季度预测。
- 001–004 要很长的上市历史，2020 年以后仍有四到六成股票为空。极端值多来自 2006 至 2008 年长期停牌后复牌的那个月
  （如 000592 一个月 +1544%），是真实价格，没有截断。
- 000022、000043 两个旧代码不在 `stock_basic` 里，没有下载早年日线、合同负债和成立日期，相应的值为空。
- `AgeIPO` 只给上市 3–36 个月的股票算，2025 年以后只有 3%–4% 的股票有值。
- `ShortInterest` 在 2024 年 7 月转融券暂停之后数值很小，之后的信息量会低很多。
- `ShareRepurchase` 分不出股权激励离职员工的股份回购注销，这类也会算进去。
- `BetaLiquidityPS` 原文用全样本估计流动性冲击，会用到未来数据，这里只用过去 60 个月，所以大约 2014 年起才有值。
- 近期的报告约五分之一没有净利润预测、三分之一没有评级（2026-12-27 下载的第一页 3000 行），缺的部分不参与计算。
- 国内券商几乎不给「卖出」，`ConsRecomm` 绝大多数是 0 或空。

下载和构建（在黑武士上，长任务用 `docs/job-queue.md` 的队列排）：

```powershell
rquant --universe main data sync-oap-extra --through 2026-12-08       # 早年日线、合同负债、成立日期；断了重跑会接着下
rquant --universe main factors build --factor-set oap_extra
rquant --universe main factors validate --factor-set oap_extra

# 分析师数据：本账号 report_rc 每天只能调 10 次，每天跑一次，直到输出里 remaining_quarters 为 0。日期每次都写同一天。
rquant --universe main data sync-oap-extra --parts forecasts --through 2026-12-08
rquant --universe main factors build --factor-set oap_analyst
rquant --universe main factors validate --factor-set oap_analyst
```

分析师数据从最近的季度往回下载，最近的季度每季约 11 页，粗估还要两个多月（2026-12-28）。每天的下载用 Windows 计划任务跑，
不进训练队列（一个每天只跑几分钟的任务会占住队列）。提前构建 `oap_analyst` 也能跑，只是还没下到的年份为空；补齐以后要重建。

`jq240_paper_alpha_oap_extra`（276 列，2026-12-29）：jq240 233 列、paper_alpha 34 列和 oap_extra 9 列的并集，检验这 9 列有没有增量。
规则在跑之前写死，这时还没有看过这 9 列的任何收益或 IC：

- 和 `jq240_paper_alpha` 比（jq240 加 oap 没通过，所以基线用现在研究用的因子集），`main`，LGB 1 日标签，`--first-year 2015 --through 2026-12-08`，
  种子 42 至 46 配对，top50 每天最多换 5。不加的一边用已有的 5 个 run（`blend5-jq240_paper_alpha-seeds42-46`）。
- 按 `docs/group-test.md` 判定：2022 年以后 Rank IC 差 t ≥ 3.01（登记的第 19 组；算结果之前又登记了别的组就按脚本算出的门槛）、
  前 10% 收益差 t ≥ 2，2015 至 2021 年两个差都大于 0。旧标准照旧同时报告。
- 9 列整组进出，没过就不加，不从里面挑子集重试。过了只加进研究用的因子集，实盘不变。
- `oap_analyst` 的 13 列等数据下完后另算一组，单独登记。

```powershell
rquant --universe main factors build --factor-set jq240_paper_alpha_oap_extra
rquant --universe main factors validate --factor-set jq240_paper_alpha_oap_extra
# 种子 42 至 46 各一条，按 docs/job-queue.md 排队
rquant --universe main walk-forward --model lgb --horizon 1d --factor-set jq240_paper_alpha_oap_extra --first-year 2015 --through 2026-12-08 --seed 42 --resume
python scripts/analysis/group_test.py --group oap_extra --base <jq240_paper_alpha 的 5 个 run> --new <加了 oap_extra 的 5 个 run> --base-blend <run> --new-blend <run> --output runs/factor_sets/oap_extra/group_test
```

**结果（2026-12-29）：没有通过，不加。** 5 个种子的预测平均，加 oap_extra 减不加，括号里是 Newey-West t：

| | 2015 至 2021 年 | 2022 年以后 |
| --- | --- | --- |
| Rank IC 差 | +0.0002（1.74） | +0.00001（0.06） |
| 前 10% 每年的收益差 | -0.8%（-1.56） | +0.4%（0.71） |

| 净年化 / Sharpe / 最大回撤 | 2015 年以后 | 2020 年以后 | 2022 年以后 |
| --- | --- | --- | --- |
| jq240_paper_alpha | 37.3%/1.11/-44.3% | 33.9%/1.07/-42.3% | 29.1%/0.93/-35.8% |
| jq240_paper_alpha_oap_extra | 39.3%/1.16/-46.2% | 37.8%/1.17/-40.4% | 34.9%/1.07/-33.1% |

- 旧标准也没过：2022 年以后 5 对种子只有 3 对更高（+5.2、-5.3、+2.9、+7.0、-4.8 个百分点），5 对平均的日净收益差每年 +0.7%（t 0.54）；
  合并版是每年 +4.3%（t 1.93）。合并版净收益高了几个点，但排序能力没有变，单个种子有涨有跌，不能当证据。
- 按写死的规则，不从 9 列里挑子集重试。
- run：`blend5-jq240_paper_alpha_oap_extra-seeds42-46`，种子 42 至 46 依次是 `20261229T160957Z-a41ed5c3`、`20261229T163745Z-5a58e217`、
  `20261229T170349Z-d3dfcaab`、`20261229T173102Z-f640d045`、`20261229T175731Z-0bc3664d`；检验输出在 Windows 的 `runs\factor_sets\oap_extra\group_test\`。

## Barra CNE6 因子集 barra_cne6

`barra_cne6` 按 MSCI 公布的 Barra 中国股票模型（CNE6）描述子定义独立实现，不使用 MSCI 代码或数据，只用 Tushare，
定义锁定在 `src/rquant/factors/libraries/barra_cne6.py`。发布的是描述子本身，不合成风格因子，权重交给模型：

- 规模 LNCAP、MIDCAP；贝塔与残差波动 HBETA、HSIGMA、DASTD、CMRA；流动性 STOM、STOQ、STOA、ATVR；
  动量 STREV、SEASON、INDMOM、RSTR；长期反转 LTRSTR、LTHALPHA；估值与盈利收益率 BTOP、ETOP、CETOP、EM；
  杠杆 MLEV、BLEV、DTOA；盈利波动 VSAL、VERN、VFLO；盈利质量 ABS、ACF；盈利能力 ATO、GP、GPM、ROA；
  投资质量 AGRO、IGRO、CXGRO；成长 EGRO、SGRO；分红 DTOP；
- 收益为后复权收盘价的日收益，市场收益为参考数据中的全 A 市值加权收益，不扣无风险利率；指数加权窗口最新一行权重为 1，
  每过一个半衰期减半；带滞后的描述子（STREV 滞后 1-3、RSTR 11-21、LTRSTR/LTHALPHA 273-283）对各滞后取平均；
- 财报沿用 `china_chars` 的首次披露季度网格；比率用 TTM 流量，五年描述子用最近五个财年（Q4）值，至少需要三年；
- MIDCAP 与 INDMOM 两个截面描述子只用当日沪深 300 成分股做标准化、正交化和行业加权（行业为申万一级，权重为市值平方根）；
- 未实现：依赖分析师预期的 EPIBS、EGRLF、ETOPF_STD、DPIBS（Tushare 预期接口在当前账户只能每分钟调用一次）；
  ACF 用到 jq240 引入的投资活动现金流字段 `n_cashflow_inv_act`。

```bash
rquant factors build --factor-set barra_cne6
rquant factors validate --factor-set barra_cne6
rquant walk-forward --model lgb --horizon 1d --factor-set barra_cne6
```

## Tushare 技术因子集 tushare_tech

Tushare `stk_factor_pro` 每天给出约三十类通达信常用指标，但该接口需要更高积分，当前账户无权限。`tushare_tech` 按标准通达信
公式和 Tushare 文档里的参数在本地重算，不使用 Tushare 的结果，定义锁定在 `src/rquant/factors/libraries/tushare_tech.py`：

- 指标：ASI、ATR、BBI、BIAS、BOLL、BRAR、CCI、CR、DMA（dfma）、DMI、DPO、EMA（5 至 250 日）、EMV、EXPMA、KDJ、KTN、
  MA（5 至 250 日）、MACD、MASS、MFI、MTM、OBV、PSY、ROC、RSI、TAQ、TRIX、VR、WR、XSII，以及连涨、连跌天数和
  `topdays`、`lowdays`；
- 与 `talib` 一样逐只股票按自身交易日计算，停牌行先剔除再写回为空；`EMA(X,N)` 权重 2/(N+1)、`SMA(X,N,M)` 权重 M/N，
  都从首个有效值开始，每只股票最初 `lookback` 个交易日为空；
- 价格单位的输出无量纲化：均线、通道、布林带为 `线 / close - 1`，差值与区间（ATR、MACD、MTM、DPO、DMA、ASI）为
  `值 / close`，OBV 为 20 日变化除以这 20 日成交量；`tests/test_tushare_tech.py` 验证价格与成交量缩放不变；
- BBI 用标准的 3、6、12、24 日均线；去掉与另一输出成精确仿射关系的 `boll_mid`（即 MA20）以及 `xsii_td2`、`xsii_td4`。

```bash
rquant factors build --factor-set tushare_tech
rquant factors validate --factor-set tushare_tech
rquant walk-forward --model lgb --horizon 1d --factor-set tushare_tech
```

## JKP 因子集 jkp153

`jkp153` 按 Jensen、Kelly、Pedersen《Is There a Replication Crisis in Finance?》（Journal of Finance 2023）公开的 153 个
特征（作者 `factor_details` 表与公开代码的构造）独立重写为日频 point-in-time 版本，不使用上游代码或数据，只用 Tushare，
定义锁定在 `src/rquant/factors/libraries/jkp153.py`，来源名就是 JKP 特征名（如 `be_me`、`ret_12_1`、`ivol_ff3_21d`、`qmj`）：

- 月度窗口换成交易日：一个月 21 天、一年 252 天，`_21d`/`_126d`/`_252d`/`_1260d`、`ret_x_y`、`seas_*` 都按交易日或 21 日块计算；
  市场、SMB、HML 收益取参考数据中的全 A 市值加权序列；
- 财报沿用 `china_chars` 的首次披露季度网格；JKP 的年度 `_x` 科目用 TTM（按季度刷新），`q` 科目用最近单季，12 个月滞后为
  4 个季度；Compustat 科目与 Tushare 科目的对应见模块中的 `ITEMS`、`FLOWS`；中国现金流量表没有单列回购，按 0 处理；
  分红为 daily_basic 的 `dv_ttm` 乘总市值；
- 截面合成特征（mispricing、quality-minus-junk）只用当日沪深 300 成分股排序；
- 未实现 9 个：员工数相关的 `emp_gr1`、`sale_emp_gr1`，q 因子模型的 `ivol_hxz4_21d`、`iskew_hxz4_21d`，
  数据起点之前的 `seas_11_15*`、`seas_16_20*`，以及没有回购时与 `div12m_me` 相同的 `eqpo_me`；共 144 列 `jkp_001` 至 `jkp_144`。

`jkp153` 在 jq240 的财报字段之外还需要 `FUNDAMENTAL_ENDPOINT_FIELDS` 中标注为 jkp153 的 6 个字段（oap 也使用）（`taxes_payable`、
`defer_tax_liab`、`c_recp_cap_contrib`、`c_recp_borrow`、`proc_issue_bonds`、`c_prepay_amt_borr`），新增后资产负债表与
现金流量表分区需要重新同步（利润表分区可复用），并重建参考数据与 `china_chars`、`jq240`、`barra_cne6`。
`tests/test_jkp153.py` 用截断数据重算、直接公式与截面排序回归验证。

```bash
rquant data sync-fundamentals --through 2026-08-04
rquant data build-reference
rquant factors build --factor-set jkp153
rquant factors validate --factor-set jkp153
rquant walk-forward --model lgb --horizon 1d --factor-set jkp153
```

`barra_cne6`、`tushare_tech` 与 `jkp153` 与其他库一样在 KunQuant 中计算：财报公式在季度图中计算并按公告日发布，指数加权窗口、滚动回归、截面排名与标准化由逐股或逐日 C++ 算子完成，`tushare_tech` 的指标是逐股序列 C++ 内核；原 Pandas 实现保留在 `tests/panel_reference/` 中，测试逐列对齐。

## 分钟线因子集 hf_min

`hf_min` 把 Tushare `stk_mins` 1 分钟线先算成每只股票每天一行的日内统计量，再在 KunQuant 里做成日频因子
（「高频因子低频化」，2026 年蝶威杯、高顿 CFA 等高频因子比赛和券商分钟线研报的做法）。实盘仍是每天一次、09:21 竞价下单。

**日内统计量**（`src/rquant/data/minutes.py` 的 `MINUTE_DAILY_FIELDS`，26 个）：每天 241 根 bar，按 Tushare 的结束时间
标记：09:30 是开盘集合竞价，09:31–11:30、13:01–15:00 是连续竞价，15:00 那根含收盘集合竞价。分钟收益是 bar 收盘价的对数收益，
从竞价价开始，共 240 个。统计量包括已实现波动、偏度、峰度、下行方差占比、跳跃占比（二次幂变差）、开盘 30 分钟收益、
尾盘 30 分钟收益、午后收益、开盘/收盘竞价量占比、首尾 30 分钟量占比、分钟成交量集中度、价量相关、收益与量相关、
|收益| 与量相关、聪明钱 Q 值（按 |r|/√量 排序取前 20% 成交量的 VWAP 除以全天 VWAP）、路径效率、高量 24 分钟收益与其余分钟收益、
收盘价相对 VWAP、分钟非流动性、最大/最小分钟收益、上涨分钟占比、有成交分钟占比。成交分钟不足 20 个时分布类统计量为空。
所有统计量都只是当天分钟价格或成交量的比值，不复权也一样，当天收盘就已知。

**因子**（`src/rquant/factors/libraries/hf_min.py`，`hfm_001` 至 `hfm_044`）：26 个统计量的 20 日均值（至少 10 个有效值），
4 个快变量的 5 日均值，9 个当日值，4 个 20 日标准差，以及当日已实现波动除以 20 日均值。没有截面运算，不按收益挑选。
`jq240_hf_min` 是 jq240 233 列加 hf_min 44 列的并集，从两个已建好的因子库复制，不重算。

**数据量**：一只股票一个月一次请求（约 5,500 行，Tushare 一页上限 8,000 行）。沪深主板从 2016-07 起约 3,000 只股票、
约 33 万次请求，原始分钟线约几十 GB（`data/raw/stk_mins/`），日内统计量每月一个文件（`data/canonical/minute_daily/`）。
`sync-minutes` 可以中断后重跑，已下的分区按哈希跳过；`build-minute-daily` 只重算输入变了的月份。

```powershell
# 先试 200 次请求看速度和权限，再去掉 --limit 下全部
rquant --universe main data sync-minutes --start 2016-07-01 --through 2026-12-08 --limit 200
rquant --universe main data sync-minutes --start 2016-07-01 --through 2026-12-08
rquant data build-minute-daily --workers 8
rquant --universe main factors build --factor-set hf_min
rquant --universe main factors validate --factor-set hf_min
rquant --universe main factors build --factor-set jq240_hf_min   # 需要 main 的 jq240 已是最新
rquant --universe main walk-forward --model lgb --horizon 1d --factor-set hf_min --first-year 2020 --through 2026-12-08
rquant --universe main walk-forward --model lgb --horizon 1d --factor-set jq240_hf_min --first-year 2020 --through 2026-12-08
```

`tests/test_hf_min.py` 用逐项直接定义核对日内统计量、用截断数据重算检查无前视，并用假的 Tushare 客户端走一遍
计划、下载、建库、读取的全流程。

## 资金流、融资融券、龙虎榜因子集 alt_flow

来源是券商研报里这三类公开数据的常见构造，2026-12-16 独立写定，清单在看任何回测之前固定，不按收益挑。起因是 RD-Agent 第四轮
`main_v4` 用同样的数据没有采纳因子，但 20 轮里有 13 轮回测当时被杀，说明不了数据本身有没有用，所以直接做一次检验。

**数据**（`rquant data sync-alt`，2015-01-05 起，读取在 `src/rquant/data/alt_daily.py` 的 `alt_daily_panels`）：

- `moneyflow`：按单笔金额分小单（5 万以下）、中单、大单（20 万至 100 万）、超大单（100 万以上）。每笔买对应一笔卖，四档净买入加起来
  是 0；`net_mf_amount` 是 Tushare 按主动买卖方向另算的净流入。2018 年以前各档合计和成交额略有出入，所以分母用日线成交额；
- `margin_detail`：交易所次日早上公布，所以放在下一个交易日，分母也用它描述的那一天的成交额或市值。不能融资融券的股票填 0；
- `top_list`：没上榜的日子填 0，一天多个上榜原因时席位金额取平均、次数累加。

**因子**（`src/rquant/factors/libraries/alt_flow.py`，`altf_001` 至 `altf_018`）：

| 列 | 定义 |
| --- | --- |
| 001–003 | 超大单净买入 ÷ 成交额，1、5、20 日 |
| 004–006 | 主力（大单 + 超大单）净买入 ÷ 成交额，1、5、20 日 |
| 007 | 主力减小单净买入 ÷ 成交额，5 日 |
| 008 | 当日主力净买入占比的 20 日 z 分数 |
| 009 | 主动净流入 ÷ 成交额，5 日 |
| 010–011 | 融资余额 5、20 日变化 ÷ 20 日平均成交额 |
| 012–013 | 融资买入额 ÷ 成交额，5、20 日 |
| 014 | 融资余额 ÷ 总市值 |
| 015–016 | 融券余额 5、20 日变化 ÷ 20 日平均成交额 |
| 017 | 龙虎榜席位净买入 ÷ 成交额，20 日 |
| 018 | 20 日上榜次数 |

融资、融券余额有一端是 0 时变化记 0，所以调入调出两融名单不算资金流。017、018 对大多数股票是 0，很稀疏，单看 Rank IC 意义不大。
`jq240_alt_flow` 是 jq240 233 列加 alt_flow 18 列的并集，从两个已建好的因子库复制。

```powershell
rquant data sync-alt --through 2026-12-08
rquant --universe main factors build --factor-set alt_flow
rquant --universe main factors validate --factor-set alt_flow
rquant --universe main factors build --factor-set jq240_alt_flow   # 需要 main 的 jq240 已是最新
rquant --universe main walk-forward --model lgb --horizon 1d --factor-set jq240_alt_flow --first-year 2015 --through 2026-12-08
rquant --universe main report <RUN_ID> --topk 50 --n-drop 5 --rebalance-days 1
```

## 事件因子集 event_alpha

来源是券商研报和学术文献里业绩预告漂移、股东户数、董监高增减持、回购、限售解禁、大宗交易、龙虎榜机构席位、北向持股、股权质押的
常见构造，2026-12-17 独立写定，清单在看任何回测之前固定，不按收益挑。起因是用户要求把 Tushare 账号能读、项目还没用过的数据都试一遍；
先用手写因子检验这些数据对 jq240 有没有增量，再决定是否让 RD-Agent 去挖。

**数据**（`rquant data sync-events`，2015-01-01 起，每个公布日一次请求、按页翻；读取在 `src/rquant/data/event_panels.py`）：

- 公告类（`forecast`、`express`、`stk_holdernumber`、`stk_holdertrade`、`repurchase`、`share_float`）按 `ann_date` 放在公告当天，
  周末公告放到下一个交易日，第二天开盘才交易；
- `block_trade`、`top_inst` 当天晚上公布，放在当天；`hk_hold` 次日早上公布，放到下一个交易日（2024-08 以后港交所改成季度披露）；
- `pledge_stat` 是周五的统计，没有公布日，等 5 个交易日；
- 分析师盈利预测 `report_rc` 本账号每天只能请求 10 次（2026-12-17 实测），从 2015 年起按月下载要几周，暂未下载，不在本因子集里。

**因子**（`src/rquant/factors/libraries/event_alpha.py`，`evta_001` 至 `evta_019`）：

| 列 | 定义 |
| --- | --- |
| 001–002 | 最近一次业绩预告的净利润变动（区间中点，带符号对数）和类型（好 +1、坏 -1），保留 180 天 |
| 003 | 20 个交易日内业绩预告类型之和 |
| 004 | 最近一次业绩快报的净利润增长（带符号对数），保留 180 天 |
| 005–006 | 股东户数比上一期 / 上两期的变化，保留 200 天 |
| 007–008 | 90 天内全部股东 / 180 天内高管净增持（占总股本 %） |
| 009 | 20 个交易日内增持公告减减持公告 |
| 010–011 | 180 天内回购公告次数；180 天内最大回购金额 ÷ 市值 |
| 012–013 | 未来 30 天（按已公告）将解禁 / 过去 30 天已解禁的股份比例 |
| 014–015 | 大宗交易额 ÷ 成交额（20 日）；20 日内有大宗交易的天数 |
| 016 | 龙虎榜机构专用席位净买入 ÷ 成交额，20 日 |
| 017–018 | 北向持股比例（不在港股通填 0）及其 20 行变化 |
| 019 | 质押比例（不在统计里填 0） |

没有事件的股票在计数和求和类因子上是 0；「最近一次」类因子过期后是缺失。数据开始以前都是缺失。
`jq240_event_alpha` 是 jq240 233 列加 event_alpha 19 列的并集。

```powershell
rquant data sync-events --through 2026-12-08 --max-requests-per-minute 190
rquant --universe main factors build --factor-set event_alpha
rquant --universe main factors validate --factor-set event_alpha
rquant --universe main factors build --factor-set jq240_event_alpha   # 需要 main 的 jq240 已是最新
rquant --universe main walk-forward --model lgb --horizon 1d --factor-set jq240_event_alpha --first-year 2015 --through 2026-12-08
rquant --universe main report <RUN_ID> --topk 50 --n-drop 5 --rebalance-days 1
```

## RD-Agent 重筛因子集 rdagent_screen

RD-Agent 五轮（`main_v1` 至 `main_v5`，2026-12-11 至 12-21，DeepSeek 写的代码）一共 268 份不同的因子，2026-12-23 按用户要求全部重新过一遍
`src/rquant/integrations/rdagent_novelty.py` 的粗筛规则（主板逐日成分，2015–2021 年：|Rank IC| 够大、方向稳定、覆盖率够、和已有因子及先通过的
候选不重复、不套模型、不读未来数据），66 个通过。名单在算 2022 年以后的数之前定死，不增不减。
**名单是按 2015–2021 年的单因子 IC 挑的，挖掘本身也看过 2016–2021 年**，只有 2022 年以后算样本外，而且那段的单因子 IC 已经看过一次。

公式照 RD-Agent 的 pandas 代码在 KunQuant 里重写，窗口和单位不改（例如 `rds_060` 分子是万元、分母是元）。窗口按原代码所读文件的行前进：
日线按日历行（停牌行是空的），分钟统计、半小时 K 线、资金流只在有数据（分钟成交量不为零）的日子前进。和原代码的差别：

- 截面排名、中位数、均值、标准差只用当日有报价的 `main` 成分股，原代码用文件里的全部行；池外的股票按「假如它也在池里」排名，所以进出股票池不会让后面的窗口断掉；
- 没有报价的日子没有值；
- `rds_041`：早盘前两根半小时涨跌正好抵消时不算「早盘弱」，原代码在 float32 下由舍入误差决定；
- 原代码的价格是 float32，末几位不同。

对账（2015–2021 年主板成分股，逐日截面排名相关的均值）：66 个里 64 个 ≥ 0.999。另外两个查清了，不是实现错误：

- `rds_015` 是 0.949：它先用每天日内收益的截面标准差把最近 60 天分成高、低两组，再做截面排名。原代码的截面是文件里全部股票，这里只用当日有报价的
  成分股，分组的日子随之改变。把原公式的两处截面也限制在这些成分股，399.9 万个值最大只差 0.0010。
- `rds_041` 是 0.985：早盘先涨后跌正好回到原价时收益之和应为 0，原代码的 float32 会留下约 1e-7 的正负残差，算不算「弱」由舍入决定，这里一律不算。
  把原公式里残差范围内的早盘也算作不弱，相差超过千分之一的值从 3.74% 降到 0.009%。

半小时 K 线的日度字段（每根的收益、成交占比和午休跳空）由新的数据步骤 `rquant data build-half-hour-daily` 生成
（`src/rquant/data/half_hour.py`，写到 `data/canonical/half_hour_daily/`），没有改 `data/minutes.py`，所以 hf_min 等因子库不用重建。

| 列 | 来源名 | 来自 | 定义 |
| --- | --- | --- | --- |
| `rds_001` | `efficiency_10d_change` | v1 第 0 轮 | 日内价格效率（净涨跌除以路程）比 10 天前的变化 |
| `rds_002` | `on_minus_intraday_spread_5d_change` | v1 第 1 轮 | （隔夜收益减日内收益）比 5 天前的变化 |
| `rds_003` | `Overnight_Intraday_MA10_Diff` | v1 第 0 轮 | 10 日平均隔夜收益减 10 日平均日内收益 |
| `rds_004` | `VolOpen30_IntradayRet_Corr5` | v1 第 0 轮 | 开盘 30 分钟成交占比与日内收益的 5 日相关 |
| `rds_005` | `Efficiency_Skew10` | v1 第 0 轮 | 日内价格效率的 10 日偏度 |
| `rds_006` | `CorrRetVol_Change5` | v1 第 0 轮 | 分钟收益与成交量的相关比 5 天前的变化 |
| `rds_007` | `overnight_intraday_spread_5d` | v1 第 0 轮 | 5 日平均的（隔夜收益减日内收益） |
| `rds_008` | `volume_weighted_return_asymmetry_10d` | v1 第 0 轮 | 10 日平均的（放量分钟收益减缩量分钟收益）除以当日波动 |
| `rds_009` | `oi_spread_auction_interaction_20d` | v1 第 1 轮 | （隔夜减日内收益）的 20 日 z 分数乘开盘竞价成交占比的 20 日 z 分数 |
| `rds_010` | `intraday_volume_bar_return_asymmetry_rank_zscore_20d` | v1 第 2 轮 | 放量三根减缩量三根半小时 K 线收益，先截面排名再取 20 日 z 分数 |
| `rds_011` | `directional_volume_return_corr_diff_zscore_20d` | v1 第 2 轮 | （量与涨跌的相关减量与涨跌幅度的相关）的 20 日 z 分数 |
| `rds_012` | `confirm_weighted_intraday_volbar_asym_ewma20` | v1 第 3 轮 | 放量减缩量半小时 K 线收益乘隔夜涨跌方向，20 日指数平均 |
| `rds_013` | `mag_volume_confirmed_overnight_dispersion_rank_zscore_20d` | v1 第 5 轮 | 成交集中度乘隔夜涨跌幅度，取 10 日标准差的截面排名，再取 20 日 z 分数 |
| `rds_014` | `jump_share_zscore_20d` | v1 第 8 轮 | 跳跃波动占比的 20 日 z 分数 |
| `rds_015` | `intraday_dispersion_conditioned_reversal_rank_60d` | v1 第 10 轮 | 60 日内全市场分化大的日子与分化小的日子的平均日内收益之差 |
| `rds_016` | `auction_close_open_share_diff_zscore_20d` | v1 第 14 轮 | （收盘竞价成交占比减开盘竞价成交占比）的 20 日 z 分数 |
| `rds_017` | `pm_open30_ret_diff_zscore_20d` | v1 第 14 轮 | （下午收益减开盘 30 分钟收益）的 20 日 z 分数 |
| `rds_018` | `intraday_price_range_ratio_zscore_20d` | v1 第 14 轮 | （最大减最小分钟收益）除以当日波动，再取 20 日 z 分数 |
| `rds_019` | `20d_spearman_corr_absr_v_vol_hhi` | v2 第 6 轮 | 量与涨跌幅度的相关和成交集中度的 20 日秩相关 |
| `rds_020` | `20d_beta_overnight_lag1_jump_share_csorth` | v2 第 7 轮 | 隔夜收益对前一天跳跃占比的 20 日 beta，减当天截面中位数 |
| `rds_021` | `60d_rank_beta_overnight_lag1_jump_share_mktadj` | v2 第 8 轮 | 隔夜收益对前一天跳跃占比的 60 日秩 beta，减当天截面平均 |
| `rds_022` | `20d_spearman_rskew_vol_hhi` | v2 第 11 轮 | 分钟收益偏度与成交集中度的 20 日秩相关 |
| `rds_023` | `20d_corr_overnight_traded_share` | v2 第 12 轮 | 隔夜收益与有成交分钟占比的 20 日相关 |
| `rds_024` | `20d_corr_sq_overnight_auction_open_share` | v2 第 13 轮 | 隔夜收益平方与开盘竞价成交占比的 20 日相关 |
| `rds_025` | `5d_kurt_overnight_x_rank_illiq` | v2 第 14 轮 | 隔夜收益的 5 日峰度乘当天非流动性的截面排名 |
| `rds_026` | `MaxBarRet_VolumeShare` | v3 第 0 轮 | 当天涨幅最大的半小时 K 线占全天成交量的比例 |
| `rds_027` | `MinBarRet_VolumeShare` | v3 第 0 轮 | 当天跌幅最大的半小时 K 线占全天成交量的比例 |
| `rds_028` | `Overnight_Magnitude_ExtremeBarSpread_10d` | v3 第 2 轮 | 隔夜涨跌幅度乘（涨最多与跌最多半小时的成交占比之差），10 日平均 |
| `rds_029` | `OrderFlow_CorrDiff_10d` | v3 第 7 轮 | （量与收益的相关减量与价格的相关）的 10 日平均 |
| `rds_030` | `TailRisk_SkewKurt_10d` | v3 第 7 轮 | 分钟收益偏度乘峰度的 10 日平均 |
| `rds_031` | `OvernightVolShift_10d` | v3 第 8 轮 | 下午强于开盘时取正、否则取负，乘（开盘减收盘 30 分钟成交占比），10 日平均 |
| `rds_032` | `IntradayVolumePatternAutocorr_10d` | v3 第 9 轮 | 今天与昨天半小时成交分布的相关，10 日平均 |
| `rds_033` | `Overnight_Asym_IntradayDeviation_10d` | v3 第 10 轮 | 隔夜涨跌方向乘当天半小时走势偏离近 20 日典型走势的距离，10 日平均 |
| `rds_034` | `CrossSec_LiqVol_FlowToxicity_10d` | v3 第 15 轮 | 单位波动非流动性的截面排名乘（量与涨跌幅度的相关减量价相关），10 日平均除以 60 日标准差 |
| `rds_035` | `Overnight_Magnitude_HighLowVolReturn_LeadLag_10d` | v3 第 17 轮 | 前一天隔夜涨跌幅度乘当天放量减缩量分钟收益，10 日平均除以 60 日标准差 |
| `rds_036` | `OvernightSign_DispersionRank_IntradayRet_20d` | v3 第 19 轮 | 隔夜方向乘隔夜幅度排名乘日内收益偏离截面中位数，20 日平均 |
| `rds_037` | `elg_netbuy_ratio_5d` | v4 第 0 轮 | 5 日特大单净买入额除以 5 日成交额 |
| `rds_038` | `ovn_sign_open_close_ratio_spread_10d` | v4 第 0 轮 | 开盘与收盘 30 分钟成交占比之比，10 日内高开日平均减低开日平均 |
| `rds_039` | `elg_net_buy_amount_ratio` | v4 第 0 轮 | 当天特大单净买入额除以成交额 |
| `rds_040` | `first_last_30min_ret_gap` | v4 第 0 轮 | 头两个半小时收益之和减最后两个半小时收益之和 |
| `rds_041` | `elg_netbuy_morning_weak_5d_vol20` | v4 第 1 轮 | 早盘下跌日的特大单净买入占比，5 日累计除以 20 日波动率 |
| `rds_042` | `vol_hhi_ma10_5d_chg_std20` | v4 第 2 轮 | 成交集中度 10 日均值的 5 日变化，除以 20 日标准差 |
| `rds_043` | `smart_minus_retail_order_imbalance_5d_ma_zscore_20d` | v4 第 6 轮 | （大单加特大单净买入减中小单净买入）占成交额，5 日平均再取 20 日 z 分数 |
| `rds_044` | `vol_conditioned_return_gap_10d_ma_zscore_20d` | v4 第 6 轮 | 放量减缩量分钟收益的 10 日平均，再取 20 日 z 分数 |
| `rds_045` | `bar_vol_asym_5d_chg_zscore_20d` | v4 第 8 轮 | 放量减缩量半小时 K 线收益的 5 日变化，再取 20 日 z 分数 |
| `rds_046` | `corr_pv_ma10_ma20_diff_zscore_20d` | v4 第 8 轮 | 分钟量价相关的 10 日均值减 20 日均值，再取 20 日 z 分数 |
| `rds_047` | `intraday_residual_5d_ma_zscore_20d` | v4 第 16 轮 | 日内收益扣除市场部分后的 5 日平均，再取 20 日 z 分数 |
| `rds_048` | `rank_avg_early_late_rv_gap_jump_5d_zscore_20d` | v4 第 19 轮 | （开盘减收盘 30 分钟收益）和跳跃占比两个截面排名的平均，5 日平均再取 20 日 z 分数 |
| `rds_049` | `elg_net_ratio_10d` | v5 第 0 轮 | 10 日特大单净买入额除以 10 日成交额 |
| `rds_050` | `volume_open_close_shift_5d` | v5 第 0 轮 | 5 日平均收盘 30 分钟成交占比减开盘 30 分钟成交占比 |
| `rds_051` | `efficiency_rv_corr_10d` | v5 第 1 轮 | 日内价格效率与当日波动的 10 日相关 |
| `rds_052` | `lhb_count_intensity_20d` | v5 第 3 轮 | 20 日龙虎榜上榜条数除以 20 日成交额 |
| `rds_053` | `vol_hhi_trend_10d` | v5 第 4 轮 | 成交集中度近 5 日平均减再前 5 日平均 |
| `rds_054` | `volume_lead_return_corr_10d` | v5 第 5 轮 | 半小时成交占比与下一个半小时收益的日内相关，10 日平均 |
| `rds_055` | `large_minus_small_net_ratio_10d` | v5 第 6 轮 | 10 日（大单加特大单净买入减小单净买入）除以 10 日成交额 |
| `rds_056` | `price_volume_corr_trend_5_10` | v5 第 7 轮 | 分钟量价相关的 5 日平均减 10 日平均 |
| `rds_057` | `order_size_absnet_hhi_10d` | v5 第 9 轮 | 四类订单净买入绝对值的集中度，10 日平均 |
| `rds_058` | `bar_vol_asym_trend_5_20` | v5 第 10 轮 | 放量减缩量半小时 K 线收益的 5 日平均减 20 日平均 |
| `rds_059` | `lunch_overnight_gap_5d` | v5 第 11 轮 | 5 日平均午休跳空收益减 5 日平均隔夜收益 |
| `rds_060` | `medium_net_ratio_10d` | v5 第 12 轮 | 10 日中单净买入额除以 10 日成交额 |
| `rds_061` | `large_order_flow_skew_10d` | v5 第 14 轮 | 特大单净买入占成交额的 10 日偏度 |
| `rds_062` | `large_order_flow_imbalance_10d` | v5 第 15 轮 | 特大单买卖不平衡（净买入除以买卖合计）的 10 日平均 |
| `rds_063` | `intraday_bar_ret_dispersion_trend_5_20` | v5 第 15 轮 | 半小时收益日内离散度的 5 日平均减 20 日平均 |
| `rds_064` | `jump_share_skew_10d` | v5 第 16 轮 | 跳跃波动占比的 10 日偏度 |
| `rds_065` | `large_flow_highvol_ret_interact_10d` | v5 第 17 轮 | 特大单买卖不平衡乘放量减缩量分钟收益，10 日平均 |
| `rds_066` | `margin_flow_intraday_vol_interact_10d` | v5 第 17 轮 | 融资买入额除以融资余额，乘放量减缩量半小时 K 线收益，10 日平均（非两融股票为 0） |

`jq240_rdagent_screen` 是 jq240 233 列加这 66 列的 299 列并集。

```powershell
rquant data build-half-hour-daily          # 需要 data sync-minutes 已完成
rquant --universe main factors build --factor-set rdagent_screen   # 还需要 build-minute-daily 和 sync-alt
rquant --universe main factors validate --factor-set rdagent_screen
rquant --universe main factors build --factor-set jq240_rdagent_screen   # 需要 main 的 jq240 已是最新
```

## RD-Agent 第五轮因子集 rdagent_v5

RD-Agent 第五轮 `main_v5`（2026-12-21，按因子自身的 2019–2021 年 IC 和 Rank IC 采纳，`docs/rdagent.md` 1.6 节）里的 3 个因子，
按 RD-Agent 写的 pandas 代码在 KunQuant 里重写，窗口和定义不改（原代码在本地 `runs/rdagent/main_v5/factors/`）。
`overnight_intraday_gap_5d` 和 `up_down_share_diff_10d` 是那一轮采纳的；`lhb_count_intensity_20d` 在挖掘时被拒（挖掘按全部导出行算 IC，
含 ST 和池外的日子），只看主板成分股时过了同一门槛。三个因子都是看过 2019–2021 和 2022 年以后的单因子 IC 之后才选的，
所以**没有干净的样本外**，回测结果要按这一点打折。

| 列 | 来源名 | 定义 |
| --- | --- | --- |
| `rda5_001` | `overnight_intraday_gap_5d` | 5 日平均隔夜对数收益（开盘比前一行收盘）减 5 日平均日内对数收益（收盘比开盘） |
| `rda5_002` | `up_down_share_diff_10d` | 10 日平均的分钟上涨占比 `up_share` 减下跌方差占比 `down_share`（照原代码，两者口径不同） |
| `rda5_003` | `lhb_count_intensity_20d` | 20 行内龙虎榜上榜次数（没上榜填 0）÷ 20 行成交额之和 |

窗口：`rda5_001`、`rda5_003` 按日历行（停牌行是空的，窗口内必须全有值，和 RD-Agent 的 `daily_pv` 行相同）；
`rda5_002` 只在有分钟统计的日子上前进（RD-Agent 的 `minute_daily` 只有这些行）。龙虎榜当天晚上公布，t 日的值在 t+1 开盘前已知。
`jq240_rdagent_v5` 是 jq240 233 列加这 3 列的 236 列并集。
5 个种子和 jq240 配对的回测（2026-12-22）没有证明有提升，见 `docs/PROJECT_STATUS.md` 第 7 节。

```powershell
rquant --universe main factors build --factor-set rdagent_v5
rquant --universe main factors validate --factor-set rdagent_v5
rquant --universe main factors build --factor-set jq240_rdagent_v5   # 需要 main 的 jq240 已是最新
rquant --universe main walk-forward --model lgb --horizon 1d --factor-set jq240_rdagent_v5 --first-year 2015 --through 2026-12-08
rquant --universe main report <RUN_ID> --topk 50 --n-drop 5 --rebalance-days 1
```

## 论文因子集 paper_alpha

2026-12-22 用户要求「找找论文然后挖」。做法：只收在 A 股有公开实证、能用项目已有数据算、其他因子库没有的因子；
34 列的清单和方向在看任何结果之前定死，不按收益挑。

**数据**：不用新下载。`rquant data build-paper-minutes` 把已下载的 1 分钟线算成 12 个日内统计量（`data/canonical/paper_minutes/`，
2016-07 起）；相关股票和涨跌停面板（`src/rquant/data/paper_panels.py`）在建库时现算，涨跌停价来自 `stk_limit`。

**因子**（`src/rquant/factors/libraries/paper_alpha.py`，`ppr_001` 至 `ppr_034`）：

| 列 | 定义 | 出处 |
| --- | --- | --- |
| 001–002 | 证券代码相邻的 10 只股票（上下各 5 只）的市值加权 10 日收益；及其对自身 10 日收益的截面残差 | [Chen、An、Wang、Yu，Attention Spillover（JF）](https://www.abfer.org/media/abfer-events-2021/annual-conference/papers-investment-finance/AC21P3051_Attention-Spillover-in-Asset-Pricing.pdf) |
| 003–005 | 最相关的 50 只股票的收益 × beta 减自身收益，1、5、21 日 | [Fan、Chen 2025](https://www.sciencedirect.com/science/article/pii/S305070062500088X) |
| 006 | 股价、市值、账面市值比最接近的 50 只股票的市值加权 21 日收益 | [He、Wang、Yu 2021](https://www.acem.sjtu.edu.cn/sffs/2021s/pdf/paper6.pdf) |
| 007–010 | 20 日内收盘涨停、触板未封、收盘跌停的天数占比；120 日内触及涨停的天数占比 | [Zeng、Wang、Tang 2024](https://ideas.repec.org/a/eee/finlet/v60y2024ics1544612323011753.html)、[NBER w24014](https://www.nber.org/papers/w24014.pdf) |
| 011 | 对「当天触及涨跌停的股票占比」的 beta 绝对值，120 日 | [Lin、Qiu、Zheng 2023](https://ideas.repec.org/a/eee/jbfina/v150y2023ics0378426623000432.html) |
| 012–013 | 显著性理论收益 ST（20 日）及其 20 日变化 | [Sun、Wang、Zhu 2023](https://ideas.repec.org/a/eee/empfin/v70y2023icp38-61.html)、[Zhang 等 2024](https://ideas.repec.org/a/eee/pacfin/v85y2024ics0927538x24000702.html) |
| 014–015 | 理想振幅；APM（隔夜对下午的残差差异） | [开源证券](https://finance.sina.com.cn/roll/2026-08-30/doc-iniqacxv2954294.shtml) |
| 016 | 带方向的跳跃，20 日 | [Chao、Liu、Guo 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5542663/) |
| 017–020 | 适度冒险：放量后的波动率、放量分钟的收益，离市场均值的距离，20 日均值和标准差 | [方正证券](https://bigquant.com/wiki/doc/tAscQQgcHR) |
| 021–023 | 完整潮汐：成交量涨潮退潮的价格速度 | [方正证券](https://bigquant.com/wiki/doc/RAsVk6yDUx) |
| 024–025 | 待著而救：大成交量分钟后的跟随成交 | [方正证券](https://www.foundersc.com/u/cms/www/ZX/20230708/a9e260d6b2fc4b4fb0c7737aa2b9a098.pdf) |
| 026–027 | 孤雁出群：市场平静时分钟成交额和其他股票的相关性 | [方正证券](https://bigquant.com/wiki/doc/uJ2mq8I9A1) |
| 028–030 | 朝没晨雾、午蔽古木、夜眠霜路：分钟收益对成交量增量的回归 | [方正证券](https://bigquant.com/wiki/doc/cZla0LBFld) |
| 031–033 | 飞蛾扑火：分钟跳跃度及其修正振幅 | [方正证券](https://bigquant.com/square/paper/53c1205b-137f-4c92-b238-22cdfcba8d0d) |
| 034 | 日内振幅切割，10 日 | [开源证券](https://www.fxbaogao.com/detail/4988549) |

和原文不同的地方：003–005 原文用 60 个月的月收益找相关股票、只看一个月，这里用 250 个交易日、每月初重选，另加 1 日和 5 日；
006 原文还用盈利和投资；011 的窗口和市场收益控制是自己定的；012–013 的公式（θ=0.1，δ=0.7）按 Cosemans–Frehen 的通行写法，
没有读到原文；017–033 原文把几部分等权合成月度因子，这里分开给模型。分钟统计只用 9:31–14:57 的连续竞价。

没做的想法和原因写在 `PAPER_ALPHA_SKIPPED`，例如隔夜和日内反转在 A 股没有预测力、新闻联动需要新闻数据、
球队硬币等几个方正因子读不到原始公式。`jq240_paper_alpha` 是 jq240 233 列加 paper_alpha 34 列的并集。

```powershell
rquant data build-paper-minutes --workers 8
rquant --universe main factors build --factor-set paper_alpha
rquant --universe main factors validate --factor-set paper_alpha
rquant --universe main factors evaluate --factor-set paper_alpha --horizon 1d
rquant --universe main factors build --factor-set jq240_paper_alpha   # 需要 main 的 jq240 已是最新
rquant --universe main walk-forward --model lgb --horizon 1d --factor-set jq240_paper_alpha --first-year 2015 --through 2026-12-08
rquant --universe main report <RUN_ID> --topk 50 --n-drop 5 --rebalance-days 1
```

## 论文因子集 paper_alpha2

2026-12-22 用户要求先尽量找全 2020 年以后关于中国股票的因子论文，再从里面挖。检索约 6400 条记录，初筛 723 篇、重点看 273 篇，
从中取「A 股有实证、只用项目已有的日频数据、jq240 和 paper_alpha 里没有」的 23 列。清单在算出任何一列之前定死，不按收益挑。

**因子**（`src/rquant/factors/libraries/paper_alpha2.py`，`pp2_001` 至 `pp2_023`，不需要新数据）：

| 列 | 定义 | 出处 |
| --- | --- | --- |
| 001–002 | 20 日平均日内收益（收盘比开盘）、平均隔夜收益（开盘比前收） | [日内反转 2023](https://doi.org/10.1016/j.bir.2023.01.002)、[隔夜情绪 2021](https://doi.org/10.1016/j.iref.2021.06.003) |
| 003–004 | 过去 240 日去掉最近 20 日的日内收益、隔夜收益 | [白颢睿、吴辉航、柯岩 2020](https://doi.org/10.16538/j.cnki.jfe.2020.04.010)、[隔夜趋势 2024](https://doi.org/10.1016/j.jedc.2024.104997) |
| 005 | 20 日内低开高走（隔夜跌、日内涨）的天数占比 | 王婉菁、张兵、朱红兵，经济学报 2022 |
| 006 | 12-1 动量，剔除触及涨停的日子 | [涨停修正动量 2022](https://doi.org/10.1016/j.econmod.2022.105910) |
| 007 | 近 60 个交易日里，和下一交易日同一星期几的平均收益 | [同星期动量 2026](https://doi.org/10.1016/j.iref.2026.105819) |
| 008 | 换手率和时间先后的相关系数，60 日 | [换手顺序 2024](https://doi.org/10.1016/j.irfa.2024.103518) |
| 009 | 换手率加权的 20 日平均收益 | 源达证券 2026-09-30 |
| 010 | 20 日收益相对行业均值的显著性偏离（带方向） | [Salience and return reversals 2025](https://doi.org/10.1016/j.pacfin.2025.103037) |
| 011–012 | 后悔值：行业内、同市值组（20 组）内最高的 20 日收益减自身 | [Regret to reward 2025](https://doi.org/10.1016/j.gfj.2025.101205) |
| 013 | 前景理论值（250 个日收益，减市场均值） | [Prospect theory 2026](https://doi.org/10.1016/j.bir.2026.100845) |
| 014 | 20 日内最大的 CH-3 残差收益（60 日回归） | [IMAX 2025](https://doi.org/10.1080/00036846.2025.2584716) |
| 015 | 250 日里最差 5% 的日收益均值 | [左尾风险 2026](https://doi.org/10.1080/1540496x.2026.2777597) |
| 016 | 高于均值 1 个标准差的天数占比减低于的占比，250 日 | [收益不对称 2022](https://doi.org/10.1016/j.pacfin.2022.101757) |
| 017 | 12 种 beta 估计的标准差 | [beta 离散度 2022](https://doi.org/10.1016/j.iref.2022.02.025) |
| 018–022 | 账面市值比、销售市值比、换手、波动率、非流动性对自身 250 日均值的对数偏离 | 杨琳、戈舒怡、李少然，北京大学工作论文 C-2025-12-1 |
| 023 | 账面市值比的 20 日变化 | 风险感知因子，计量经济学报 2025 |

和原文不同的地方：论文多为月频排序，这里全部是日频滚动窗口；多数英文论文只读到摘要，窗口和细节是自己定的（007、008、010、011–012、
013、014 尤其如此）；017 原文用 27 种估计，这里 12 种（60/120/250 日 × 日和 5 日收益 × 等权和市值加权市场）；010 原文可能不带方向。

**结果**（2026-12-22）：5 个种子平均，2022 年以后和 `jq240_paper_alpha` 一样（29.1%/0.93，日收益差 NW t -0.02），没有通过事先定的标准，不加。
口径和 run id 见 `docs/PROJECT_STATUS.md` 第 3 节。

`jq240_paper_alpha2_dedup`（282 列，2026-12-23 用户要求）：并集里去掉和 jq240 或 paper_alpha 某列平均秩相关绝对值 ≥ 0.80 的 8 列
（001、002、009、010、014、018、020、023），剩 15 列。只看相关性，不看收益。
结果：2022 年以后 30.3%/0.96，同种子年化差 1/5 为正，日收益差 NW t 0.34，也没有通过，不加。

`jq240_paper_alpha2_ic`（276 列，2026-12-23 用户要求）：并集里 paper_alpha2 只留过了 RD-Agent 粗筛（`docs/rdagent.md` 1.6 节）的 9 列：
005、006、007、011、012、013、017、019、022。没过的 14 列里 11 列和旧列相关 ≥ 0.7，003、004、016 的 Rank IC 不到 0.01。
这套挑选用了 2015 至 2021 年的收益，只有 2022 年以后算样本外；而 2022 年以后的数据已经在前两个并集上看过，通过了也要打折扣。
结果：2022 年以后 29.9%/0.95，同种子年化差 2/5 为正，日收益差 NW t 0.22，也没有通过，不加。

`jq240_paper_alpha_hf_min`（311 列，2026-12-23）：jq240 233 列、paper_alpha 34 列和 hf_min 44 列的并集，用来试新的整组判定办法，并重测
hf_min（以前「没有提升」的结论只凭 1 个种子）。和 `jq240_paper_alpha` 比，`main`，LGB 1 日标签，`--first-year 2015 --through 2026-12-08`，
种子 42 至 46 配对，top50 每天最多换 5。按 `docs/group-test.md` 的新旧两套标准判定，跑之前（2026-12-23）写死。

- 只报告、不参与判定：2017 至 2021 年的同样两个差（分钟线 2016-07 才有，2015、2016 年的模型训练不到 hf_min，这两年的差只是噪声），
  和 5 对种子净收益差的平均。
- hf_min 的 2022 年以后收益以前看过，所以通过了也不算干净的样本外。

结果（2026-12-23）：**2022 年以后看不出作用，不加。** 5 个种子平均，`jq240_paper_alpha` → 加 hf_min（年化/Sharpe/最大回撤）：

| 时段 | 不加 | 加 |
| --- | --- | --- |
| 2015 年以后 | 37.3%/1.11/-44.3% | 37.4%/1.13/-44.3% |
| 2020 年以后 | 33.9%/1.07/-42.3% | 31.2%/1.02/-42.1% |
| 2022 年以后 | 29.1%/0.93/-35.8% | 24.4%/0.82/-38.0% |

- Rank IC 差 2015 至 2021 年 +0.0098（t 11.4），2022 年以后 +0.0009（t 0.57）；前 10% 收益差（每年）+11.0%（t 8.1）对 +1.6%（t 0.54）。
- Rank IC 差逐年：2017 +0.0135、2018 +0.0193、2019 +0.0220、2020 +0.0110、2021 +0.0030、2022 +0.0014、2023 +0.0018、2024 0、2025 +0.0027、2026 -0.0013。
- 按跑之前写死的标准算通过（2022 年以后只要求大于 0），旧标准没过（2022 年以后 1/5 对更好，日净收益差 t -0.86）。标准因此改成要求 2022 年以后 t ≥ 2，见 `docs/group-test.md`。
- 2018 年以后 hf_min 占模型 gain 的 15% 至 39%，近年仍有约四分之一，但没有带来可测的提升。
- 加的 run：种子 42 至 46 为 `20261224T004316Z-528828cf`、`20261224T012042Z-85a5f206`、`20261224T015954Z-2b1dd377`、`20261224T023901Z-b013cc45`、
  `20261224T031745Z-9d9ff6f4`，平均 `blend5-jq240_paper_alpha_hf_min-seeds42-46`；表格在 Windows 的 `runs\factor_sets\jq240_paper_alpha_hf_min\group_test\`。

没做的想法和原因写在 `PAPER_ALPHA2_SKIPPED`，例如合同负债要重新同步财报字段、分析师和新闻联动没有数据、模糊厌恶两篇论文方向相反。
`jq240_paper_alpha2` 是 jq240 233 列、paper_alpha 34 列和 paper_alpha2 23 列的并集，和 `jq240_paper_alpha` 比，看第二批有没有增量。

```powershell
rquant --universe main factors build --factor-set paper_alpha2
rquant --universe main factors validate --factor-set paper_alpha2
rquant --universe main factors build --factor-set jq240_paper_alpha2   # 需要 main 的 jq240 和 paper_alpha 已是最新
rquant --universe main walk-forward --model lgb --horizon 1d --factor-set jq240_paper_alpha2 --first-year 2015 --through 2026-12-08 --seed 42
rquant --universe main report <RUN_ID> --topk 50 --n-drop 5 --rebalance-days 1
```

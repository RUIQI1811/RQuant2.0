# 用 RD-Agent 自动挖因子（沪深主板 + 分钟线）

[RD-Agent](https://github.com/microsoft/RD-Agent)（微软，MIT 许可）的 `fin_factor` 循环让 LLM 提出因子假设、写成
pandas 代码、在 Qlib 上回测，再根据结果决定保留哪些因子、下一轮怎么改。RQuant 不把 RD-Agent 装进 `rquant` 环境，
只负责两件事：把数据按挖掘窗口截断后导出给它，以及把它的回测口径改成 RQuant 的口径。挖到的因子最终要回到
RQuant 的 walk-forward 上，在 RD-Agent 从未见过的年份里检验。

2026-10 在旧笔记本上用千问跑过三次（沪深 300、只有日线，共 76 轮）：前两次只重新发现了 Alpha158，第三次加了新颖度
筛选，但入选因子里有读未来数据的（`shift(-5)`）。现在的版本（2026-12）改成：沪深主板 `main`、加分钟线数据、DeepSeek，
前视检查改成实际重算（见 1.3）。

## 1. 口径与防泄漏

### 1.1 挖掘窗口

RD-Agent 只用固定的 train/valid/test 三段，并且**用 test 段的 IC 和超额收益决定保留哪些因子**，所以它的 test
段等于选因子用的数据。分钟线从 2016-07 开始，所以导出分钟线时（默认）窗口是：

| 段 | 日期 | 用途 |
| --- | --- | --- |
| train | 2016-10-01 至 2018-12-31 | LightGBM 训练（前三个月分钟线用来预热 60 日窗口） |
| valid | 2019 | 早停 |
| test | 2020 至 2021 | RD-Agent 用它挑因子 |
| 留出 | 2022 以后 | 只给 RQuant 的 walk-forward；只有 2022 年以后算样本外 |

`--mining-end`（默认 2021-12-31）、`--train-start`、`--valid-start`、`--test-start` 可以改。不导出分钟线时
（`--no-minute-daily --intraday-minutes 0`）沿用旧规则：test 取最后三年、valid 取再往前两年、train 从
`data.formal_start` 开始。

用户的标准回测从 2020 年开始（2017 至 2019 训练），和挖掘窗口的 2020 至 2021 重叠：拿挖到的因子跑标准
walk-forward 时，2020、2021 两年是样本内，要单独报告 2022 年以后。

### 1.2 数据

导出 `--universe` 股票池（用 `main`）在挖掘窗口内任意时点的成员，每只股票从 2015 年初（train 更早时从 train 开始）往前约 400 天起的全部数据，
这样滚动窗口有预热。2021-12-31 以后的数据一行都不导出。

| 文件 | 内容 |
| --- | --- |
| `daily_pv.h5` | 日线 `$open $close $high $low $volume $amount $vwap`，后复权，每只股票首日收盘价归一为 1；`$amount` 是成交额（元，不复权），`$volume * $vwap = $amount` |
| `minute_daily.h5` | 26 个分钟线日内统计量，每只股票每天一行（`rquant data build-minute-daily` 的结果，就是 `hf_min` 读的那份）；列名加 `$`，例如 `$rv`、`$smart_q` |
| `intraday_bars.h5` | 1 分钟线聚合成的 30 分钟 K 线（`--intraday-minutes` 可改），每天 8 根，时间戳是每根的结束时间（10:00 ... 11:30、13:30 ... 15:00），第一根含开盘集合竞价、最后一根含收盘集合竞价；价格乘当天的复权因子、成交量除以它，和 `daily_pv` 一致 |
| `moneyflow.h5`（`--alt-data`） | Tushare `moneyflow`：按单笔金额分小、中、大、特大单的买卖量和额、净流入；当天晚上公布，不移位 |
| `margin.h5`（`--alt-data`） | Tushare `margin_detail`：两融标的的融资余额、融资买入和偿还、融券余额和余量；交易所次日早上公布，所以**挪到下一个交易日**再用 |
| `top_list.h5`（`--alt-data`） | Tushare `top_list` 龙虎榜：只有上榜的股票日有行；一天多个上榜原因时 `$lhb_entries` 记原因数，席位买卖额取平均 |

为什么不直接给 1 分钟线：RD-Agent 每一轮都用 LLM 写的 pandas 代码把因子在全量数据上算一遍，18 亿行 1 分钟线
跑不动。30 分钟 K 线在挖掘窗口内约 3,000 万行，内存几个 GB；26 个日内统计量已经覆盖了已实现波动、偏度、
量价相关、聪明钱、集合竞价占比等常见的分钟线因子原料。

RD-Agent 自带的数据还有复权因子 `$factor`，它的数据说明把它写成 "factor value of the stock"。第一次试跑中 LLM
有一半轮次把它当成基本面数据，所以导出时去掉了它，并用 bundle 里的 `README.md` 替换 RD-Agent 的数据说明（它会原样
进入写因子的提示词）。README 里写明了每个分钟线字段的定义，并要求因子是日频的：30 分钟 K 线先按天聚合，再按
`daily_pv` 的 (datetime, instrument) 索引输出。

### 1.3 防前视

LLM 写的代码可能读到未来数据（`shift(-5)`、`bfill`、用全样本的均值和标准差标准化等）。新颖度筛选（下一节）在采纳
一个因子前会**把它的代码在调试数据上再跑一次，这次去掉最后四分之一的交易日**：只用过去和当天数据的因子，在保留的
日子上两次结果相同；只要超过 0.05% 的值变了（一个 `shift(-1)` 大约改变 0.3%），就拒绝并告诉 LLM 是从哪一天开始变的。
同一天内 30 分钟 K 线之间的 `shift(-1)` 不改变保留日的值，所以不会被误拒。代码在截短数据上跑不起来时，退回到
旧的文本检查（代码里有 `shift(-n)`、`diff(-n)`、`pct_change(-n)` 或 `center=True` 就拒绝）。`.env` 里设
`RQUANT_LEAK_CHECK=0` 可以关掉重算。

标签从下一开盘起算，因子值用当天收盘前的全部数据（含 15:00 集合竞价）是允许的。

### 1.4 回测口径

`rdagent_setup.py` 会改 RD-Agent 1.0.0 的三个 Qlib 因子模板：

| 项目 | RD-Agent 默认 | 改为 |
| --- | --- | --- |
| 股票池 | `csi300` | bundle 的股票池（`main`） |
| 标签 | `Ref($close,-2)/Ref($close,-1)-1` | `Ref($open,-2)/Ref($open,-1)-1`（下一开盘起 1 日，和 walk-forward、实盘一致；`--label-days` 可改，main_v1、main_v2 用的是 10 日） |
| LightGBM | 学习率 0.2、不早停 | 学习率 0.0421、验证集早停 50 轮、最多 1000 棵、种子 42（同 walk-forward） |
| 特征标准化 | 只有基线模板做 | 加了新因子的模板也做同样的 RobustZScoreNorm + Fillna，两边比的是同一个模型 |
| 成交价 | close | open |
| 买入成本 | 0.05% | 0.03%（佣金） |
| 卖出成本 | 0.15% | 0.13%（佣金 + 0.1% 印花税） |
| LightGBM 线程 | 20 | `--threads`，默认 16 |

模型仍是 RD-Agent 自带的 LightGBM 和 qlib 的 TopkDropout（持股 50、每天最多换 5 只），业绩基准是沪深 300。
基线因子默认换成 jq240（用户 2026-12-11 要求）：导出时 `--baseline-set jq240`（默认）把 `data/factors-main/jq240` 从训练开始到
挖掘截止日写成 `baseline_factors.parquet`（float32，列名 `("feature", "jq240.<列>")`），准备脚本把它复制到
`<workdir>/git_ignore_folder/rquant_baseline_factors.parquet`，并把 3 个模板里的 Alpha158DL 换成只读标签的 QlibDataLoader
加一个读这份文件的 StaticDataLoader（只删 feature 两行不行：Alpha158DL 没有 feature 时会退回它自带的因子）。
`--baseline-set ''` 保留 RD-Agent 原来的 20 个 Alpha158 表达式。jq240 基线一次回测 WSL 内存峰值约 26 GB，
新因子要在 jq240 之上有增量才会被采纳。它只用来给候选因子排序，不替代 RQuant 的组合回测。

**采纳规则（main_v3、main_v4 用的；2026-12-23 起默认是 1.6 的规则）**：RD-Agent 1.0.0 让 LLM 看测试段扣费年化超额决定新因子是否替换当前最优。main_v2 的 19 次回测
IC 都在 0.059 至 0.067，超额却从 18.6% 到 33.2%，超额和 IC 的相关只有 0.2，挑出来的是运气最好的一次；在 jq240 基线上加
3 列纯随机数，2020 至 2021 年超额掉 4.8 个百分点，Rank IC 只掉 0.0008。所以准备脚本改了 RD-Agent 的
`read_exp_res.py`（按年记 `Rank IC <年份>`，取自 qlib 的 `sig_analysis/ric.pkl`）、`developer/feedback.py`
（`.env` 里 `RQUANT_RANKIC_RULE=1` 时由 `rdagent_novelty.sota_decision` 决定：每个测试年的 Rank IC 都要比当前最优高，
且平均至少高 `RQUANT_MIN_RANKIC_GAIN`，默认 0.002，约为噪声的两倍；没设这个变量的运行，例如同一环境里的做T挖掘，仍由 LLM 决定）
和 `prompts.yaml`（告诉 LLM 规则、显示 Rank IC 和扣费结果）。导出的 README 也写了这条规则。

### 1.5 新颖度筛选

RD-Agent 1.0.0 只在新因子和它已采纳的因子日均相关达到 0.99 时才当作重复，从不和已知因子库比；它还会把任一因子
缺失的股票日整行删掉。`rdagent_setup.py` 因此改了它的 `factor_runner.py`（原文件备份为 `factor_runner.py.orig`），
改用 `rdagent_novelty.py` 筛选：

- 新因子和参考因子或本次已采纳的因子，日均截面秩相关的绝对值 ≥ 0.7 就拒绝。`main` 股票池的参考因子默认是
  `qlib_alpha158`、`wq_alpha101`、`gtja191`、`jq240`、`hf_min`（导出时从 `data/factors-main/` 抽约 150 个交易日），
  所以简单地把某个分钟线统计量取滚动均值（`hf_min` 已经做了）会被拒；
- 在参考样本（各抽样日的股票池成员）上有值的比例不到 70% 也拒绝；
- 读未来数据的拒绝（见 1.3）；
- 代码里训练模型的拒绝（sklearn、lightgbm、statsmodels、`.fit(`、`.predict(`、`lstsq(`、Ridge 等）：main_v1 的第 4 个因子是
  因子里套滚动岭回归，后面几轮又换成 LightGBM、ElasticNet，这样的"因子"只是另一个收益预测；
- 同一天各股票几乎取同一个值（全市场的偏度、状态权重，或恒等于 1 的比值）也拒绝；
- 一轮的因子全被拒时，拒绝原因作为报错交给 RD-Agent，作为下一轮的反馈；
- 一轮里只有部分因子过筛时，被拒的因子不再算作已采纳：之后的相关性检查和回测只带过了筛的那些。到 `main_v5` 为止的五次运行
  没有这一条，RD-Agent 会把采纳轮的全部因子都带上；
- 不再删除有缺失值的行，qlib 的数据加载把这些因子左连接到基线因子上，LightGBM 自己处理缺失。

RD-Agent 把回测结果缓存在 `<workdir>/pickle_cache`，缓存键只看因子任务、不看模板，改了标签或基线以后基线回测会
直接读到旧设置的结果。准备脚本因此在回测设置（股票池、标签、基线、线程数、模板、筛选代码、导出包）变化时，把旧缓存改名为
`pickle_cache.stale-<时间>`，确认不需要后可以删掉。

两个门槛可以在 `.env` 里用 `RQUANT_MAX_CORRELATION`、`RQUANT_MIN_COVERAGE` 覆盖。

### 1.6 按因子自身 Rank IC 粗筛（`--decision standalone`，默认）

前四轮按「加进基线后模型 Rank IC 每年都升」或回测超额采纳，几乎什么都没留下。用户 2026-12-21 要求改看因子**自身**的 IC，2026-12-23 又把
门槛放宽成下面这套。`.env` 模板里的 `RQUANT_STANDALONE_IC=1` 打开它（旧工作目录的 `.env` 要手动加上，和 `--decision` 不一致时准备脚本会报错），筛选在相关性检查之后再加一步：
对下一开盘到再下一开盘的收益（和 walk-forward 的 1 日标签相同，由 `daily_pv.h5` 的 `$open` 算），在 2015 至 2021 年
（`RQUANT_IC_YEARS`，2022 年以后仍留出）逐日算截面 Rank IC，要求

- 日均 Rank IC 绝对值 ≥ 0.01（`RQUANT_MIN_ABS_RANKIC`）。7 年均值的标准误约 0.003；
- 7 年里最多 1 年和总体方向相反（`RQUANT_MAX_FLIPPED_YEARS`）。一年不到 60 天的不算；算得出的年份不到 5 年时（分钟线 2016-07 才有），
  不允许有反向的年份。正负方向都可以，模型会自己用。

Rank IC IR 和 IC 的门槛默认关掉（`RQUANT_MIN_RANKIC_IR`、`RQUANT_MIN_ABS_IC` 可以再打开）。

**一轮跑完后再做 BH 校正（2026-12-24 起）。** 每个算过 Rank IC 的因子，不管过没过，都记进 `git_ignore_folder/rquant_ic_log.jsonl`（带 Newey-West t）。
跑完用 `scripts/analysis/multiple_testing.py bh` 把同一段年份的各轮记录合在一起算，采纳的因子里 q > 5% 的去掉，见 `docs/group-test.md`「多重检验」。
挖掘中途不能做，因为 BH 要知道一共试了多少个。

**这只是粗筛，不决定要不要用。** 过了的因子要整组加进现有因子集，跑 5 个种子的 walk-forward，按 `docs/group-test.md` 再定。原因：单因子 IC 只看单独、单调的预测力，
LightGBM 会组合很多弱因子。main_v5 的旧门槛（2019 至 2021 年、|Rank IC| ≥ 0.03、IR ≥ 0.3、|IC| ≥ 0.015、每年同号）jq240 的 233 列里
只有 3 列能过；`paper_alpha` 34 列里 28 列过不了，整组在主板回测里却有提升。反过来，也不要为了让某个因子通过再改门槛。
和旧因子相关 ≥ 0.7 被拒的，想知道是不是比旧的好，按 `docs/group-test.md`「新旧因子相关 ≥ 0.7，留哪个」比。

只算当天在股票池里的股票（准备脚本把 Qlib 的 `instruments/<股票池>.txt` 复制成 `git_ignore_folder/rquant_members.txt`）。
`main_v5` 用的旧版算了 `daily_pv.h5` 的全部行（含 ST、进池前和离池后），误拒了龙虎榜上榜强度：IC 旧口径 -0.007，主板池口径 -0.017。
为了能从 2015 年算起，导出的 `daily_pv.h5` 从 2013 年底开始（以前是 2015 年 8 月），所以换规则后要重新导出一次。

没过的因子带着它的 IC 数字被拒，作为下一轮的反馈；过了的进回测，SOTA 由 `standalone_decision` 决定：只要有因子过了筛选就采纳，
模型回测只作参考。采纳的因子之后还要单独看 2022 年以后 Rank IC 是否还在。要用 main_v3 的旧规则，加 `--decision rankic-gain`，
并在 `.env` 里用 `RQUANT_RANKIC_RULE=1` 代替 `RQUANT_STANDALONE_IC=1`。

## 2. 在 Windows 上准备 WSL2（只做一次）

RD-Agent 只支持 Linux。

1. 管理员 PowerShell：`wsl --install -d Ubuntu-22.04`，重启后按提示建立 Linux 用户。
2. 新建 `%UserProfile%\.wslconfig`（新电脑 64 GB 内存、32 线程，给 WSL 一半）：

   ```ini
   [wsl2]
   memory=32GB
   swap=16GB
   processors=16
   ```

   保存后在 PowerShell 执行 `wsl --shutdown` 生效。
3. 在 Ubuntu 里安装 C++ 编译器、Miniconda 和 RD-Agent（新装的 Ubuntu 没有 g++，RD-Agent 自动建回测环境时编译 qlib
   会失败，之后每次回测都报 `qrun: No such file or directory`，IC 和收益全空，LLM 却照样根据空结果写反馈）：

   ```bash
   sudo apt-get update && sudo apt-get install -y build-essential
   wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
   bash Miniconda3-latest-Linux-x86_64.sh -b -p ~/miniconda3
   ~/miniconda3/bin/conda init bash && exec bash
   conda create -y -n rdagent python=3.10
   conda activate rdagent
   pip install rdagent==1.0.0
   pip install -U litellm
   ```

   第一次回测时 RD-Agent 会自动再建一个 `rdagent4qlib` 环境（从 GitHub 安装固定版本的 qlib，并装 torch，约 2–3 GB），
   需要能访问 GitHub 和 PyPI。

## 3. 导出数据（Windows，rquant 环境）

需要先有：`data/qlib`（`rquant data build-qlib`）、分钟线日统计量（`rquant data sync-minutes` 和
`rquant data build-minute-daily`）、`data/raw/stk_mins_index.parquet`（`sync-minutes` 写的），以及 `main` 上建好的
参考因子集（`data/factors-main/` 下的 `qlib_alpha158`、`wq_alpha101`、`gtja191`、`jq240`、`hf_min`）。

```powershell
conda activate rquant
cd F:\项目\RQuant2.0
rquant --universe main rdagent export      # 写入 data\rdagent\，约 10 分钟
```

加新数据（资金流、融资融券、龙虎榜）要先下载，再在导出时加 `--alt-data`：

```powershell
rquant data sync-alt     # 2015 年起到 data.through，每个交易日每个接口一次请求，约 1 万次，190 次/分钟约 1 小时；以后做成因子库也用这份
rquant --universe main rdagent export --alt-data moneyflow,margin,top_list
```

`--reference-sets` 换参考因子集（传空字符串 `--reference-sets ""` 则只和本次已采纳的因子比），
`--intraday-minutes 0` 不导出 K 线，`--no-minute-daily` 不导出日统计量，`--workers` 是聚合分钟线的进程数。

`data/rdagent/` 包括：

```text
factor_source_data/{daily_pv,minute_daily,intraday_bars}.parquet         全量
factor_source_data_debug/{daily_pv,minute_daily,intraday_bars}.parquet   调试：最后两年、均匀抽 100 只
README.md                 给 LLM 的数据说明（替换 RD-Agent 自带的）
reference_factors.parquet 参考因子在约 150 个抽样交易日上的值，供新颖度筛选
rdagent_novelty.py        新颖度和前视筛选，准备脚本把它装进 RD-Agent
rdagent.env               .env 模板（DeepSeek + 百炼 embedding，API key 留空）
rdagent_setup.py          在 WSL 里运行的准备脚本
manifest.json             窗口、行数、哈希和 Qlib provider 指纹
```

## 4. 准备 RD-Agent 工作目录（WSL，rdagent 环境）

RD-Agent 的回测模板写死读 `~/.qlib/qlib_data/cn_data`。把 RQuant 的 Qlib provider 复制过去（不要直接读
`/mnt/f`，跨文件系统读取很慢）：

```bash
conda activate rdagent
mkdir -p ~/.qlib/qlib_data
rsync -a --delete "/mnt/f/项目/RQuant2.0/data/qlib/" ~/.qlib/qlib_data/cn_data/
python "/mnt/f/项目/RQuant2.0/data/rdagent/rdagent_setup.py" \
  --bundle "/mnt/f/项目/RQuant2.0/data/rdagent" \
  --workdir ~/rdagent-work
```

脚本会把 Parquet 转成 RD-Agent 读取的 `git_ignore_folder/factor_implementation_source_data*/<名字>.h5`，改好上面的
模板（原文件备份为 `*.yaml.orig`，重复运行总是从备份重新改）、给 RD-Agent 的 embedding 接口打分批补丁、装上新颖度
筛选，并在工作目录写入 `.env`（已存在则不覆盖，换了导出包后对照 bundle 里的 `rdagent.env` 手动合并）。

编辑 `~/rdagent-work/.env`，填 key（不要提交，也不要发给别人）：

- `DEEPSEEK_API_KEY`：platform.deepseek.com 充值后创建。`CHAT_MODEL=deepseek/deepseek-v4-pro`；想更便宜改成
  `deepseek/deepseek-flash`（价格约四分之一）。两个模型都默认先思考再回答，思考内容单独返回，RD-Agent 不读它，
  所以不用设 `REASONING_THINK_RM`。LiteLLM 不认识这两个新模型名时，RD-Agent 日志会提示算不了花费，不影响运行，
  花费到 DeepSeek 控制台看；
- embedding（DeepSeek 没有）：默认用阿里云百炼的 `text-embedding-v4`，填 `DASHSCOPE_API_KEY`（中国内地地域）。
  百炼每次最多 10 条，`EMBEDDING_MAX_STR_NUM=10`，准备脚本给 RD-Agent 的 `rdagent/oai/backend/litellm.py` 打了按这个值
  分批的补丁（原文件备份为 `litellm.py.orig`）。不用百炼的话，注释掉那三行，改用硅基流动的 `BAAI/bge-m3`
  （`.env` 里有注释好的配置）。

## 5. 运行

先确认 key 和模型能用（发一次 JSON 模式的 chat 和一次 embedding，走的是 RD-Agent 自己的 LLM 接口）：

```bash
python "/mnt/f/项目/RQuant2.0/data/rdagent/rdagent_setup.py" --workdir ~/rdagent-work --check-llm
```

不要用 `rdagent health_check` 检查：RD-Agent 1.0.0 的这个命令不认百炼的 embedding 配置，会报
`UnboundLocalError: local variable 'embedding_model' referenced before assignment`，并不代表配置有错。

两行都显示 OK 后开始挖：

```bash
cd ~/rdagent-work
rdagent fin_factor --loop-n 20 2>&1 | tee fin_factor_main_v1.log
```

每一轮会提出一组因子、写代码、算因子值，再跑一次基线（jq240）+ 新因子的 LightGBM 回测。旧笔记本上沪深 300 约 12 分钟
一轮；主板股票多十倍，新电脑快得多，第一轮跑完再估计。可以另开一个终端 `rdagent ui --port 19899 --log-dir log/`
在浏览器里看进度。中断后用 `rdagent fin_factor --path log/<目录>` 从断点继续（`--loop-n` 是总轮数，不是剩余轮数）。

产出在 `~/rdagent-work/git_ignore_folder/RD-Agent_workspace/`（每个因子的 `factor.py`）和 `log/`。把整个工作目录
留着，下一步由 RQuant 把被保留的因子用 KunQuant 重写成独立因子集，在 2022 年以后的年份上用 walk-forward 检验。

# 用 RD-Agent 挖底仓做 T 的日内因子

用户 2026-12-14 要求：用 RD-Agent 在分钟 K 上挖「能用来底仓做 T 的因子」。日频挖掘（`docs/rdagent.md`）挖的是预测下一天收益的
日频因子；这里挖的是预测**盘中未来 30 分钟收益**的因子，直接接到做 T 分钟模型（`src/rquant/workflow/t0_model.py`）上。

## 1. 口径

| 项 | 设置 |
| --- | --- |
| 样本 | 每天最小 300 只沪深主板（实盘微盘池规则：非 ST、价格 ≥ 2 元、20 日平均成交额 ≥ 500 万），每只每天 40 个决策点（09:45 至 14:30，每 5 分钟） |
| 标签 | 下一分钟 VWAP 到 30 分钟后 VWAP 的对数收益（最晚 14:55），和做 T 分钟模型 `m1` 完全相同 |
| 模型 | LightGBM（参数同 `scripts/analysis/t0_model.py`），特征 = 分钟模型原有 32 个 + RD-Agent 的新因子 |
| 切分 | 训练 2017 至 2018，验证（早停）2019，测试 2020 至 2021（RD-Agent 用它挑因子，是样本内）；2022 年以后不导出，留给样本外检验 |
| 给 LLM 的数据 | 5 分钟 K 线（后复权，每只股票在池内的日子和进池前 60 个交易日）、日线、分钟线日统计量 |

RD-Agent 看到的指标（`src/rquant/integrations/rdagent_t0_eval.py`）：

- `annual_net_pct_20k`：主指标（用户 2026-12-14 要求按每只股票 2 万元回测）。每只股票每天第一次 |预测| 超过 25/40/60 bp 时
  按预测方向做一笔，持有 30 分钟；按每只 2 万元、万 1 最低 5 元、卖出印花税 0.05% 算每笔来回成本 10 bp，
  年化净收益 = Σ(每笔收益 − 成本) / 股票日数 × 242，取三个门槛里最好的，最低为 0（不做）；
- `annual_net_pct_4k`：同上，每只 4,000 元（20 万账户分 50 只，最低 5 元下每笔成本 30 bp）；
- `IC`：每个决策分钟截面秩相关的均值；`edge_bp_c40`：|预测| > 40 bp 时每笔的平均毛收益。

这个指标假设每个池内股票日都能双向做（有隔夜底仓可先卖、有现金可先买），比真实底仓宽松；真正能不能用，最后仍用
`scripts/analysis/t0_overlay.py` 在实盘底仓上回测。

## 2. 怎么接进 RD-Agent（不改 RD-Agent 包）

- 打分：`.env` 里 `QLIB_FACTOR_RUNNER=rquant_t0_rdagent.T0FactorRunner`，用 RQuant 的 runner 代替 Qlib 日频回测；
  `run_t0.sh` 把 `<workdir>/lib` 加进 `PYTHONPATH`。
- 提示词：`.env` 里 `APP_TPL=<workdir>/tpl`（RD-Agent 自带的模板覆盖机制），把场景说明换成「预测 30 分钟收益用于做 T」、
  把反馈和历史里显示的指标换成上面四个、把「年化收益提高就替换最优」换成「`annual_net_pct_20k` 提高就替换」。
- 因子的时间戳：因子值的 `datetime` 是它可知的时刻（所用最后一根 5 分钟 K 线的结束时间）；只用前几天数据的值可以标在当天 0 点
  （视为开盘前已知）。模型在每个决策分钟取当天该时刻及以前最新的值，不跨天。
- 新颖度筛选（`rdagent_novelty.py`）：和分钟模型 32 个特征在抽样的约 150 天决策分钟上算截面秩相关，|相关| ≥ 0.7 拒绝，覆盖不到 70% 拒绝；
  做 T 允许全池同值的因子（`RQUANT_ALLOW_FLAT=1`），因为分钟模型最有用的就是全池走势特征。
  被拒的因子记在那一轮的实验上，这一轮成为最优后也不会进入已接受的因子集（3833443 及以前的版本会把它们带进去）。
- 前视检查：在调试数据上重算一次，去掉某天 11:00 以后的 K 线和以后所有天，并把那天的日线、分钟日统计量置空；
  那天 11:00 及以前或更早日子的因子值变了就拒绝（`RQUANT_LEAK_INTRADAY_CUT=11:00`）。同一天读下一根 K 线、读当天收盘价都会被抓到。

日频挖掘和 T0 挖掘用同一个 WSL `rdagent` 环境，工作目录分开（`~/rdagent-work` 和 `~/rdagent-t0`），互不影响。

## 3. 运行

前提：做 T 分钟模型的特征已经建好（`runs/t0/m1/features`，见 `scripts/analysis/t0_model.py features`）。

Windows（rquant 环境，在本分支的 worktree 里）：

```powershell
conda activate rquant
cd F:\项目\RQuant2.0
$env:PYTHONPATH = "F:\项目\RQuant2.0-t0rda\src"
python -m rquant.integrations.rdagent_t0 --root . --features-tag m1 --workers 16   # 写 data\rdagent-t0\
```

WSL（rdagent 环境）：

```bash
conda activate rdagent
python "/mnt/f/项目/RQuant2.0/data/rdagent-t0/rdagent_t0_setup.py" \
  --bundle "/mnt/f/项目/RQuant2.0/data/rdagent-t0" --workdir ~/rdagent-t0   # API key 从 ~/rdagent-work/.env 复制
tmux new -s t0 'bash ~/rdagent-t0/run_t0.sh 20'
```

挖到的因子在 `~/rdagent-t0/log/` 的 trace 里。下一步：把通过的因子（分钟级，不走 KunQuant）加进 `t0_model.py` 的特征，
走 `t0_model.py train`（每年重训、前三年训练）看 2022 年以后的样本外 IC，再用 `t0_overlay.py` 按用户实际费率（万 1、最低 5 元）
在实盘底仓上回测。

## 4. 结果（2026-12-14 至 15，20 轮）

16 轮有打分，2 轮（第 6、8 轮）因子全被新颖度筛选拒掉，2 轮（第 13、19 轮）没写出能用的代码。运行中的最优是第 9 轮：
`annual_net_pct_20k` 6.54% 对基线 6.00%。接受的合格因子：`illiq_30m`、`eff_30m`、`vol_weighted_ret_premium_30m`、`vol_hhi_30m`、
`prev_rkurt`、`prev_jump_share`、`autocorr_5m_60`；另有两个被拒因子（`vol_surprise_5m_10d`、`rskew_5m_60`）因旧版 runner 的 bug 混在里面。

换 8 个 LightGBM 种子重算（测试期 2020 至 2021 年，样本内；WSL `~/rdagent-t0/seed_check_20261216.csv`），均值 ± 标准差：

| 特征 | annual_net_pct_20k | annual_net_pct_4k | IC | edge_bp_c40 |
| --- | --- | --- | --- | --- |
| 基线 32 个 | 5.48 ± 0.42 | 2.13 ± 0.36 | 0.1100 | 22.7 |
| 加 7 个合格因子 | 5.67 ± 0.37 | 2.49 ± 0.32 | 0.1089 | 24.2 |
| 第 9 轮原样（加 9 个） | 5.57 ± 0.28 | 2.31 ± 0.30 | 0.1091 | 23.8 |

只换种子，基线就在 4.99% 到 6.12% 之间，第 9 轮的 6.54% 是从 16 次打分里挑出来的最大值。主指标没有可靠提升，IC 8 次都下降，
所以不把这些因子加进 `t0_model.py`，也没有做 2022 年以后的样本外检验。

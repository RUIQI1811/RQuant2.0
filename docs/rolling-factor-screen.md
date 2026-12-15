# 滚动版因子汇总：把所有因子库筛成一个因子集（沪深 `main`）

用户 2026-12-15 要求按「单因子体检 → 相关性去重 + 噪声探针 → 合成」的流程，把所有因子库汇总成一个最优因子集，
和 jq240 比较。代码：`src/rquant/factors/rolling_screen.py`（统计和筛选函数）、
`scripts/factor_selection/rolling_screen.py`（流程）。

## 关键原则：每一步都只用训练期

预测第 Y 年时，所有门槛、去重和噪声探针都只用 Y-3 至 Y-1 年的数据，最后 2 个交易日留作隔离带（1 日标签用到后两天的开盘价，
和 `rquant walk-forward` 的 `trunc_days` 一样）。每年重新筛一遍，所以每个窗口的因子集不同。不用全样本挑因子，避免重蹈
Hquality、recent 那种「2022 年以前好看、之后失效」。

## 候选因子

`data/factors-main` 下的 10 个公式库，约 1180 列：jq240、qlib_alpha158、wq_alpha101、gtja191、oap、jkp153、china_chars、
size_value_china、barra_cne6、hf_min（分钟线，2016-07 以后才有）。不用：从这些库挑出来的 oap_jq_cnc / oap_jq_cnc_ic /
jq240_hf_min（重复）、RD-Agent 挖的 rdagent_v1 / v2（用 2020–2021 年数据挖的，对 2020、2021 年的窗口是前视）。
talib、tushare_tech、qlib_alpha360 在 `main` 上没建库，暂不纳入。

## 第 1 步：每天的单因子统计（`stats`）

每个交易日、每一列：

- 截面百分位排名，覆盖不到当天一半股票的列当天记为缺失；
- 中性化两种：`ind` 对申万一级行业哑变量回归取残差；`ind_size` 再加 log 总市值的排名。微盘池靠小市值吃饭，所以市值中性
  只作为变体，主方案只做行业中性；
- 残差和标签（下一开盘到再下一开盘，排名）的相关 = 当天 Rank IC；
- 按残差分 5 组，每组标签均值（当天去均值，收益截在 ±20%）；
- 和前一天排名的相关（自相关，衡量换手）；
- 每 5 个交易日累计一次行业中性残差的相关矩阵，按年存。

## 第 2 步：窗口内筛选（`select`），门槛在看任何 2022 年以后结果之前定死

| 规则 | 门槛 | 说明 |
| --- | --- | --- |
| 覆盖 | 训练期 ≥ 80% 的交易日有 IC | |
| IC 均值 | \|IC\| ≥ 0.005 | 沪深上 0.02 太严（以前只剩 4 个），只做底线 |
| ICIR | \|日 IC 均值 / 日 IC 标准差\| ≥ 0.10 | 约等于 3 年 t 值 ≥ 2.7，主要靠它 |
| 方向稳定 | 3 个训练年里至少 2 年的 IC 方向和整体一致 | |
| 换手 | 日排名自相关 ≥ 0.2 | 低于它说明信号几乎每天翻新，1 日持有扣费后难赚钱，直接剔除 |
| 单调性 | 5 组均值和组号的 Spearman（按 IC 方向）≥ 0.8，且多空差为正 | 剔除只有中间组异常的伪因子 |
| 去重 | 按 \|ICIR\| 从高到低，和已保留因子的平均截面相关 > 0.7 就淘汰 | 相关矩阵用训练期 3 年的均值 |

## 第 3 步：噪声探针（`train` 里）

在筛剩的因子里加 10 列标准正态噪声，用强正则 LightGBM 在训练期训练（早停选树数后在全窗口重训），
split gain 不高于最大一列噪声的因子剔除，再用剩下的因子训练最终模型。

## 合成方案（都在同一窗口、同一标签上）

| 方案 | 说明 |
| --- | --- |
| `jq240_base` | jq240 全部列，内置 lgb 参数，本脚本训练（对照，应接近官方 run） |
| `jq240_reg` | jq240，强正则参数（区分「参数」和「因子」的作用） |
| `screen_ind` | **主方案**：行业中性筛选 + 噪声探针 + 强正则 LGB |
| `screen_ind_noprobe` | 同上不用噪声探针（看探针本身的作用） |
| `screen_ind_size` | 行业 + 市值中性筛选 + 噪声探针 |
| `screen_ind_linear` | `screen_ind` 的因子，按过去 120 个交易日的 ICIR 线性加权行业中性排名（权重只用到 t-2 的 IC） |
| `screen_ind_stack` | 分域子模型（量价 / 基本面 / 分钟，各自探针 + LGB）的日 z 分数等权平均 |

强正则参数：`num_leaves 31`、`min_data_in_leaf 1000`、`colsample_bytree 0.6`、`subsample 0.8` + `bagging_freq 1`，
其余同内置 lgb。多种子平均以前测过帮助不大，不做。资金流因子库还没有（RD-Agent main_v4 在挖），分域里暂缺。

## 怎么跑（新 Windows，项目根目录）

```
python scripts/factor_selection/rolling_screen.py stats    --root . --tag s1 --first-year 2012 --workers 3
python scripts/factor_selection/rolling_screen.py select   --root . --tag s1 --first-year 2015
python scripts/factor_selection/rolling_screen.py train    --root . --tag s1 --variant all
python scripts/factor_selection/rolling_screen.py linear   --root . --tag s1
python scripts/factor_selection/rolling_screen.py stack    --root . --tag s1
python scripts/factor_selection/rolling_screen.py backtest --root . --tag s1
python scripts/factor_selection/rolling_screen.py compare  --root . --tag s1 --baseline 20261211T224640Z-f1f25484
```

结果在 `runs/factor_screen/s1/`（`selection/<年>.json` 和每个因子的 CSV、`counts.csv`、`summary.md`），
预测在 `runs/walk-forward/screen-s1-<方案>/`。研究口径：100 万、top50、每天最多换 5 只。看 2015–2021 和 2020+，
2022 年以后只看一次。

## 结果

（跑完后填）

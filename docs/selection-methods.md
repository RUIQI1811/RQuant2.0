# 用什么方法选因子：四种选法对比

用户 2026-12-24 问「到底应该怎么选择因子」，要求找更好的选法。以前比的都是「加不加这一组」，这里比的是**选法本身**：每种选法每年只用过去的数据，
从同一批因子里自己选，再训练同样的模型。规则在看到任何结果之前写死（2026-12-24）。脚本：`scripts/factor_selection/compare_methods.py`。

## 选法

候选是 14 个因子库的全部列（约 1300 列）：jq240、qlib_alpha158、wq_alpha101、gtja191、oap、jkp153、china_chars、size_value_china、barra_cne6、hf_min、
alt_flow、event_alpha、paper_alpha、paper_alpha2。清单都是看结果之前定的；RD-Agent 挖的因子看过 2016 至 2021 年，不放。
预测第 Y 年只用 Y-3 至 Y-1 年，最后 2 个交易日不用。

| 选法 | 怎么选 | 想回答什么 |
| --- | --- | --- |
| `fixed`（基准） | 不变，一直用现在的 jq240 + paper_alpha（267 列） | |
| `all` | 不筛，全部给模型 | 到底需不需要筛 |
| `gate` | 3 年的单因子体检：Rank IC、ICIR、方向、换手、单调性，相关 > 0.7 留 ICIR 高的（门槛同 `docs/rolling-factor-screen.md`） | 按单因子 IC 筛有没有用 |
| `recent` | 同样的体检，只看最近 1 年 | 因子衰减快，是不是该更看重近期（用户 2026-12-23 提出） |
| `contribution` | 用 Y-3、Y-2 年训练一个放进全部列的模型，拿到它没见过的 Y-1 年；把相关 > 0.7 的列并成一簇，整簇在当天股票之间打乱，模型 Rank IC 会掉（均值大于 0 且 t ≥ 1）才留 | 直接看因子对模型有没有贡献 |

五种都用内置 `lgb` 的参数、同样的训练窗口和早停，种子 42 至 46，只有选进来的列不同。数据放在临时文件里分批读，训练约占 8 GB 内存（估计），
和一次读进内存训练出的模型预测完全一样（有测试）；另加 `force_col_wise` 省内存，五种都一样。

## 怎么判定

口径：`main`，1 日标签，2015 年起，5 个种子的预测平均，指标和 `docs/group-test.md` 一样。

1. **比现在的好吗**：四种选法各和 `fixed` 比，用整组判定的三条标准。四种都登记进 `docs/group-trials.csv`，连同以前的 13 组共 17 次；2026-12-27 又登记了 `oap`，所以按 18 次算，2022 年以后 Rank IC 差要 t ≥ 2.99。
   净收益（top50 每天换 5）另外用 White's Reality Check 看四种里最好的一个。
2. **要不要筛**：`gate`、`recent`、`contribution` 各和 `all` 比。2022 年以后 Rank IC 差和前 10% 收益差 t 都 ≥ 2，才说筛比不筛好；都 ≤ -2 说明筛反而差；其他写「看不出来」。
3. **该不该更看重近期**：`recent` 减 `gate`，标准同第 2 条。

- 通过第 1 条的选法，用作以后研究的默认选法，不直接换实盘。都没过就保留现在的固定清单。看到结果后不改参数、不加新选法重试。
- `fixed` 占了便宜：jq240 和 paper_alpha 是看过 2022 年以后的结果才留下的，别的选法没有。所以第 1 条偏严，第 2、3 条才是选法之间公平的比较。

## 怎么跑

三条长命令（`stats`、`select`、`train`）都按 `docs/job-queue.md` 排进任务队列，中断后重跑同一条命令会跳过做完的部分；同一个 tag 一次只跑一条。

```powershell
python scripts/factor_selection/rolling_screen.py stats --root . --tag m1 --first-year 2012 --workers 3 --stores jq240 qlib_alpha158 wq_alpha101 gtja191 oap jkp153 china_chars size_value_china barra_cne6 hf_min alt_flow event_alpha paper_alpha paper_alpha2
python scripts/factor_selection/compare_methods.py select --root . --tag m1
python scripts/factor_selection/compare_methods.py train --root . --tag m1
# 每种选法：python scripts/analysis/blend_runs.py runs blend5-screen-m1-<选法> screen-m1-<选法>-s42 … -s46，再 rquant --universe main report <名字> --topk 50 --n-drop 5 --rebalance-days 1
python scripts/analysis/group_test.py --group select_<选法> --base <fixed 的 5 个 run> --new <选法的 5 个 run> --output runs/factor_screen/m1/group_test/<选法>
python scripts/analysis/multiple_testing.py reality-check --base blend5-screen-m1-fixed --candidates blend5-screen-m1-all blend5-screen-m1-gate blend5-screen-m1-recent blend5-screen-m1-contribution
```

## 结果

未跑完。

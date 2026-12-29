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

## 结果（2026-12-29）

**2022 年以后，四种选法没有一种比现在的固定清单好。保留 jq240 + paper_alpha（267 列），实盘不变。**
口径：`main`，LGB 1 日标签，2015-01-05 至 2026-12-08，5 个种子的预测平均，top50 每天最多换 5。run：`blend5-screen-m1-<选法>`，汇总在 Windows 的 `runs\factor_screen\m1\summary.md`。

净年化 / Sharpe / 最大回撤：

| 选法 | 每年列数 | 2015 至 2021 年 | 2020 年以后 | 2022 年以后 | 2022 年以后 Rank IC |
| --- | --- | --- | --- | --- | --- |
| `fixed` | 267 | 41.4%/1.22/-44.0% | 30.4%/1.00/-41.6% | 27.5%/0.90/-34.4% | 0.0552 |
| `all` | 1274 | 57.2%/1.56/-45.2% | 29.2%/0.96/-43.2% | 22.9%/0.78/-43.2% | 0.0565 |
| `gate` | 136–225 | 41.3%/1.22/-49.8% | 31.1%/1.04/-42.2% | 29.1%/0.97/-42.2% | 0.0544 |
| `recent` | 129–236 | 39.9%/1.20/-43.3% | 29.8%/1.00/-44.1% | 26.4%/0.89/-44.1% | 0.0501 |
| `contribution` | 266–471 | 56.1%/1.52/-43.4% | 28.6%/0.96/-45.1% | 17.6%/0.66/-45.1% | 0.0542 |

2022 年以后的差（Rank IC 差、前 10% 每年的收益差，括号里是 Newey-West t）：

| 比较 | Rank IC 差 | 前 10% 收益差 | 判定 |
| --- | --- | --- | --- |
| `all` 减 `fixed` | +0.0013（0.54） | +0.6%（0.14） | 没过 |
| `gate` 减 `fixed` | -0.0008（-0.46） | -2.5%（-0.64） | 没过 |
| `recent` 减 `fixed` | -0.0051（-2.66） | -5.4%（-1.27） | 没过 |
| `contribution` 减 `fixed` | -0.0010（-0.40） | -1.5%（-0.31） | 没过 |
| `gate` 减 `all` | -0.0021（-0.86） | -3.0%（-0.78） | 看不出来 |
| `recent` 减 `all` | -0.0063（-2.69） | -6.0%（-1.44） | 看不出来 |
| `contribution` 减 `all` | -0.0023（-1.44） | -2.1%（-0.81） | 看不出来 |
| `recent` 减 `gate` | -0.0042（-2.96） | -2.9%（-1.34） | 看不出来 |

净收益的 Reality Check（对 `fixed`，四种里最好的一个）：2022 年以后是 `gate`，每年 +0.7%，p 0.72；2015 至 2021 年是 `all`，每年 +10.5%，p 0.014。

怎么看：

- **筛不筛，2022 年以后看不出差别。** 1274 列全放和每年筛到一百多列，Rank IC 差在误差内。LightGBM 自己会少用没用的列。
- **没有证据支持只看最近 1 年。** 按规则是「看不出来」（前 10% 收益差的 t 没到 -2），但 Rank IC 比另外三种参照（`fixed`、`all`、`gate`）都低，t 在 -2.7 到 -3.0。
  它每年平均只有约四成的列和上一年相同（`gate` 约三分之二），一年的 IC 噪声太大，选进来的列换得太勤。
- **2015 至 2021 年 `all` 和 `contribution` 好得多（Rank IC +0.030、+0.023，t 23、17），2022 年以后没有了。** 所以不能拿早年的结果当选法的证据。
  多出来的列主要是短线量价类（粗看 `contribution` 每年贡献最大的簇），最像的解释是这类信号后来失效；候选库里的公式又多半是看过早年数据才发表的，早年的数字会偏高。
  也查了是不是公式读到了未来数据：qlib_alpha158、wq_alpha101、gtja191 共 449 列，删掉后面的日子重算，前面的值都不变（`tests/test_price_volume_no_future.py`，合成数据）；
  jq240、jkp153、china_chars、barra_cne6、oap、hf_min、event_alpha、paper_alpha、paper_alpha2 以前就有同样的测试。这只查了公式，没有查原始数据本身有没有事后修订。
- `fixed` 和正式流程的 `blend5-jq240_paper_alpha-seeds42-46` 对得上（日收益相关 0.991，Rank IC 0.0814 对 0.0815），但同样的列、同样的种子，
  2020 年以后年化还是差了 3.5 个百分点（30.4% 对 33.9%）。这么大的净收益差仍然是噪声。

以后怎么选因子：

1. 用固定清单，不每年重选，也不按单因子 IC 或近一年表现增删。模型每年重训，权重会跟着数据变。
2. 单因子检查只用来挡明显有问题的：读未来数据、覆盖率太低、和已有列重复。自动挖出来的因子另外照旧过 `docs/rdagent.md` 的宽松粗筛。
3. 找新因子优先找新的信息来源（新数据，或已有数据里没用过的关系，如 `paper_alpha` 的相关股票溢出），不再从同样的日线量价里多挖几列。
4. 整组加入，按 `docs/group-test.md` 判定，只看 2022 年以后；不对同一批因子换组合反复试。

# 月度模型：预测一个月，每月调一次仓

用户 2026-12-30：「我们也可以再搞一个按照月度调仓的模型」。起因是 Open Source Asset Pricing 因子大多按月度收益设计，
加进预测一天的模型里没有用（`docs/factor-sets.md`）。本文件的规则在训练任何 20 日标签的模型之前写死。

以前只试过 5 日模型每 5 天全换（`sh_main`，jq240，2022 年以后 Sharpe 0.87，每天换 5 只是 1.03），没有试过一个月的。

## 做什么

口径：`main`，LightGBM 内置参数，16 线程，`--first-year 2015 --through 2026-12-08`，种子 42 至 46，top50，100 万，研究口径的费用，没算冲击成本。

- **标签**：下一开盘到 20 个交易日后的开盘（`--horizon 20d`）。训练段和验证段的末尾都多去掉 21 个交易日，标签碰不到后面的数据。
  第一版代码在选树数那一步漏了验证段的末尾，会看到预测年 1 月的开盘价；开跑之前发现并改了。
  5 日标签也一起改了：以前的 5 日 run（例如 `docs/auto-research-week.md` 的「1 日和 5 日标签各半」）选树数时多看了约 5 天，
  那次本来就没通过，结论不变，但不能再和新的 5 日 run 混用。1 日标签保持原样，免得和已有的 run 不可比，两边口径相同。
- **月度模型**：每 20 个交易日把持仓整个换成当天的前 50 名，5 个种子的预测先平均。两个因子集：
  `month` 用 `jq240_paper_alpha`（267 列），`month_oap` 用 `jq240_paper_alpha_oap_dedup`（339 列）。
- **起始日**：每月只换一次，从哪天开始换全凭运气。所以每个版本从 5 个起始日各跑一遍（相隔 4 个交易日），
  日收益取平均，等于把钱分成 5 份错开调仓。5 个起始日各自的结果也报告。
- **基准**：现在的日频模型 `blend5-jq240_paper_alpha-seeds42-46`，每天最多换 5 只。
- **对照（只看，不判定）**：`day_slow` 用日频模型的分数、每月换一次，用来分开「换得少」和「标签变长」各起多少作用。

## 判定

1. **月度模型能不能替换日频**：`month` 和 `month_oap` 各自减日频的日净收益差，2022 年以后 Newey-West t ≥ 2.24（两个版本，Bonferroni），
   并且 2015 至 2021 年大于 0。
2. **两个一起用有没有好处**：一半钱放日频、一半钱放 `month`，和全放日频比 Sharpe。2022 年以后的差 95% 区间（20 天一段成对重抽）不含 0，
   并且 2015 至 2021 年的差大于 0。
3. **Open Asset Pricing 在月度模型里有没有用**：`month_oap` 对 `month`，按 `docs/group-test.md` 的整组规则，但用 20 日标签算 Rank IC 和前 10% 收益，
   Newey-West 滞后 40 天（标签重叠）。登记的第 21 组 `oap_dedup_20d`，2022 年以后 Rank IC 差 t ≥ 3.04、前 10% 收益差 t ≥ 2，2015 至 2021 年两个差都大于 0。

只跑这一套，不换天数、不换调仓间隔、不换因子集再试。通过了也只说明研究口径，实盘不变，换实盘要另外按实盘口径检验并由用户确认。
2022 年以后的数据已经看过多次，不是干净的样本外。

## 怎么跑

```powershell
# 两个因子集各 5 个种子，按 docs/job-queue.md 排队
rquant --universe main walk-forward --model lgb --horizon 20d --factor-set jq240_paper_alpha --first-year 2015 --through 2026-12-08 --seed 42 --resume
rquant --universe main walk-forward --model lgb --horizon 20d --factor-set jq240_paper_alpha_oap_dedup --first-year 2015 --through 2026-12-08 --seed 42 --resume
python scripts/analysis/monthly_model.py --root . --tag m1 --daily <日频 5 种子平均、出过报告的 run> --month <5 个 run> --month-oap <5 个 run>
python scripts/analysis/group_test.py --group oap_dedup_20d --label-days 20 --base <month 的 5 个 run> --new <month_oap 的 5 个 run> --output runs/factor_sets/oap_dedup/group_test_20d
```

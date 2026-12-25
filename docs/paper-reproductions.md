# 六篇论文的方法放到沪深主板上（2026-12-24）

用户 2026-12-24 看完 `docs/day-transformer.md` 里的论文清单后，要求「这几个都可以尝试复现一下」。这里的理解是：把每篇的方法搬到我们自己的数据
（沪深主板、1 日标签、逐年滚动），看它的结论在这里成不成立、对现在的模型有没有用。不是重算论文里的原始数字：各篇的股票池、
年份、标签都不同，TransAlpha 的 400 个因子也没有公开。只做研究，不动实盘。

## 每篇怎么做，和原文差在哪

共同口径：股票池 `main`，1 日标签（下一开盘到再下一开盘），股票日和逐年窗口照抄基线 run `20261211T224640Z-f1f25484`，2020 年开始测，
数据到 2026-12-08。前三类模型读 jq240 的 233 个因子（和 LightGBM 完全一样的输入：训练段 z 分数、缺失填 0，再截到 ±3），
内层验证段定训练长度，再用整个训练段重训。参数用论文或公开代码给的，不调参。

| 论文 | 这里的 run | 照搬的 | 和原文不同的 |
| --- | --- | --- | --- |
| [MASTER](https://arxiv.org/pdf/2312.15235)（AAAI 2024） | `paper-master` | 按[公开代码](https://github.com/SJTU-DMTai/MASTER)重写网络：大盘信息门控、8 天、宽 256、4 头和 2 头、dropout 0.5、beta 2、Adam 1e-5、每天去掉标签最高和最低的 2.5% | 233 个 jq240 因子代替 Alpha158；大盘信息用沪深 300 和主板等权（本地没有中证 500、800 指数）；1 日标签代替 5 日；轮数按验证段 Rank IC 早停（最多 40 轮，耐心 5），不用训练损失阈值；3 个种子平均 |
| [Guo 2026](https://arxiv.org/pdf/2609.08106)（复现 MASTER） | `paper-master-solo` 对 `paper-master` | 去掉股票间注意力，其他全同；多种子 | 用完整注意力，不用 Nyström 近似；没有 LSTM 对照 |
| [TransAlpha](https://www.ijcai.org/proceedings/2026/580)（IJCAI 2026） | `paper-transalpha` | 算法 1：截面去噪、时间门控、末步加最大池化；16 步、宽 64、五项损失和权重 | 日线因子代替 15 分钟私有因子；学习率（1e-3，按 1/√轮数下降）、dropout 0.1、输出层宽 64 原文没写，是这里定的；历史不足 16 天用最早一天补，不丢样本；3 个种子平均 |
| [Li 2026，DEE](https://arxiv.org/pdf/2611.12389)（ICAIF 2026） | `paper-dee` | 50 个模型：20 个线性（无惩罚 10、L2 2、L1 5、弹性网 3）、15 个 MLP（宽 32）、15 棵软决策树（深 12）；自助抽样 0.8789、每个只看一半因子、Adam 1e-3、batch 8192、最多 8000 步、耐心 50 次（每 20 步看一次）、按验证 IC 剔除差的、等权平均 | jq240 因子代替 Alpha158；早停的验证损失在固定抽的 32768 行上算；只跑 1 个种子（本身就是 50 个模型的平均） |
| [Rahimikia 等 2025](https://arxiv.org/abs/2511.18578) | `paper-chronos-fin`，对照 `paper-chronos-generic` | 直接用作者公开的「只用全球股票收益训练」的 Chronos small，每年一个版本，Y 年用训练到 Y-1 年底的（2024 年以后都用 2023 年版），没有未来数据；输入最近 512 个日收益 | 不微调；用收盘到收盘收益，没减无风险利率；直接算预测分布（top-50）的均值，不抽样 |
| [Kronos](https://arxiv.org/abs/2508.02739) | `paper-kronos` | 公开的 Kronos-small，90 天日 K 线、预测 10 天、T=0.6、top-p 0.9、10 次抽样，分数是预测的 10 天平均收盘相对今天 | 原文组合实验用最大的模型（没公开）；不微调；上市不到 90 个交易日的股票没有分数；没有最少持有 5 天的规则 |

Kronos 的预训练数据到 2024 年 6 月，含上交所股票，所以只算 2024-07-01 以后，时间短，只描述。`paper-chronos-generic`（亚马逊原版，2024 年发布）
的训练数据截止时间不清楚，也只用来对照。

代码：`scripts/analysis/paper_models.py`（前四个）、`scripts/analysis/pretrained_scores.py`（公开模型，在单独的环境
`runs/paper_models/env` 里跑，不动 `rquant` 环境）。Kronos 的抽样循环改写成保留前面算过的注意力，逐步核对过：和公开代码的输出最大差 4e-5。公开模型的版本号在 `runs/paper_models/hf/revisions.json`。

## 判定标准（看结果前写死）

LightGBM（LGB5）用 5 个种子平均 `blend5-jq240-seeds42-46`，GRU 用 `20261211T224640Z-f1f25484-gru-gru_static`。组合 top50、每天最多换 5、研究口径。

**一、对我们有没有用**（5 组）：GRU + LGB5 再加 X，对 GRU + LGB5，X 是 `paper-master`、`paper-master-solo`、`paper-transalpha`、`paper-dee`、
`paper-chronos-fin`。`bootstrap_metrics.py` 算的 2020 年以后年化差 `p_above_0` ≥ 99%（5 组，比单组的 95% 严），而且 2022 年以后年化差为正，
才算提升；不满足就写「在噪声内」。

**二、论文的说法在这里成不成立**：看 2020 年以后每天 Rank IC 之差，Newey-West（5 阶）t ≥ 2 算成立，≤ -2 算相反，中间算看不出来。共 9 个比较，
没有做多重检验修正，所以刚过 2 的不当成定论。

1. MASTER 比树模型好：`paper-master` 减 LGB5。
2. 股票间注意力有用（MASTER）还是在大股票池上没用（Guo）：`paper-master` 减 `paper-master-solo`。
3. 简单结构胜过复杂 Transformer（TransAlpha）：`paper-transalpha` 减 `paper-master`。
4. 混合不同类模型胜过任一类（DEE）：全部平均分别减线性、MLP、树三类各自的平均，三个都要成立；另看减 LGB5。
5. 金融数据训练的胜过通用的：`paper-chronos-fin` 减 `paper-chronos-generic`；仍不如树模型：`paper-chronos-fin` 减 LGB5 为负。
6. Kronos 有预测力：2024-07 以后的 Rank IC 本身。

单独的收益、逐年 Rank IC、相关性只描述。2022 年以后的数据已经看过很多次，这里不用它挑任何设置。

## 结果

等训练。

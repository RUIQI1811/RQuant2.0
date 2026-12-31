# RQuant

中文 | [English](README.en.md)

RQuant 是一个个人、非商业用途的 A 股日频量化研究框架。它从 Tushare 取数据，计算因子，按年滚动训练模型，
再用带 A 股交易约束的多头回测检验结果。

| 部分 | 用什么 |
| --- | --- |
| 市场数据 | Tushare，唯一的数据源 |
| 数据集、模型、实验记录、回测 | [Qlib](https://github.com/microsoft/qlib) 0.9.7 |
| 因子计算 | [KunQuant](https://github.com/Menooker/KunQuant) 0.1.11，把公式编译成 C++ |
| 默认模型 | LightGBM；另有 DoubleEnsemble 和 Qlib 的 PyTorch 模型 |

项目现在做到哪里、有哪些回测结论，见 [项目进度](docs/PROJECT_STATUS.md)。

## 流程

```text
rquant doctor                       检查环境和 Tushare 权限
  → rquant data sync                同步原始数据
  → rquant data build-qlib          构建标准日线、参考数据和 Qlib provider
  → rquant factors build / validate 构建并验证因子
  → rquant walk-forward             逐年滚动训练，生成样本外预测
  → rquant report                   组合回测和报告
```

主流程命令都把参数、配置、输入指纹和状态写进 `runs/<命令>/<run-id>/run.json`。`status` 为 `complete` 才算成功。

## 安装

需要 Python 3.11、Conda、C++ 编译器和 Tushare token。编译器在 macOS 和 Linux 上是 `clang++`，在 Windows 上是
Visual Studio Build Tools 的 `cl.exe`。

```bash
conda env create --name rquant --file environment.yml
conda activate rquant
export TUSHARE_TOKEN='你的 token'
rquant doctor
```

`export` 是 bash 的写法。在 PowerShell 里用 `$env:TUSHARE_TOKEN = '你的 token'`。
token 只放在环境变量里，不要写进源码、配置或日志。

## 跑一遍默认流程

下面用默认股票池（沪深主板）和默认因子集 `jq240`。全量同步、构建和训练都要很久，每步完成后先确认 `run.json` 再往下走。

```bash
rquant data sync --through 2026-12-08
rquant data build-qlib
rquant data sync-fundamentals --through 2026-12-08
rquant data build-reference
rquant factors build --factor-set jq240
rquant factors validate --factor-set jq240
rquant walk-forward --model lgb --horizon 1d --factor-set jq240 --first-year 2015 --through 2026-12-08
rquant report RUN_ID --topk 50 --n-drop 5 --rebalance-days 1
```

`RUN_ID` 是 `walk-forward` 输出的 `run_id`。`factors build` 会替换整个同名因子库，`report` 会覆盖该 run 已有的回测结果。
参数、其他因子集要多跑的数据命令和排错见 [使用手册](docs/user-guide.md)。

## 默认研究口径

| 项 | 默认值 |
| --- | --- |
| 股票池 | 沪深主板（60、000、001、002、003 开头），逐日剔除 ST 和上市不满 60 个交易日的股票 |
| 标签 | 下一开盘到再下一开盘的收益 |
| 滚动训练 | 用前 3 个完整自然年训练，预测下一年，从 2015 年开始；结论主要看 2020 年以后 |
| 组合 | 等权持有 50 只，每天最多换 5 只 |
| 成交 | 下一开盘成交，买入按 100 股整数，T+1，处理停牌和涨跌停 |
| 费用 | 佣金、最低佣金和印花税；冲击成本默认为 0 |

默认值在 [`config/default.yaml`](config/default.yaml)。股票池、行业、ST 和财报都只用当时已知的信息。

## 因子集

所有公式因子都用 KunQuant 实现，包括 Alpha158、Alpha101、国泰君安 191、Barra CNE6 风格描述子、Open Source Asset Pricing、
分钟线统计和论文因子。名单、列数、来源和回测结果见 [因子集说明](docs/factor-sets.md)。
要加一组新因子，先读 [接入说明](docs/adding-factor-sets.md)；要判断它有没有用，按 [整组判定](docs/group-test.md)做。

## 目录

| 目录 | 内容 |
| --- | --- |
| `src/rquant/` | 产品代码：数据、因子、模型、回测和命令行 |
| `tests/` | 用小型夹具的测试，不联网 |
| `config/` | 默认配置 |
| `scripts/` | 分析已有 run、筛选因子、任务队列 |
| `trading/` | 粘贴进券商客户端的实盘策略和构建脚本，不属于 `rquant` 包 |
| `docs/` | 使用手册、因子说明和研究记录 |
| `data/`、`runs/`、`live/`、`reports/` | 本地数据、运行记录、实盘文件和笔记，不进 git |

## 文档

| 想做什么 | 看哪里 |
| --- | --- |
| 按步骤使用命令行 | [使用手册](docs/user-guide.md) |
| 了解当前状态和结论 | [项目进度](docs/PROJECT_STATUS.md) |
| 查因子集 | [因子集说明](docs/factor-sets.md) |
| 用神经网络模型 | [神经网络模型](docs/nn-models.md) |
| 用 RD-Agent 自动挖因子 | [RD-Agent](docs/rdagent.md) |
| 排队跑长任务 | [任务队列](docs/job-queue.md) |
| 决定文件放哪里 | [文件存放规范](docs/file-layout.md) |
| 了解实盘代码 | [实盘交易代码](trading/README.md) |
| 用 Claude Code、Codex 等 agent 改这个仓库 | [AGENTS.md](AGENTS.md)，唯一的规则文件 |

除英文版 README 外，文档都是中文。

## 开发

```bash
python -m pip install -e ".[dev]"
python -m ruff check src tests scripts .claude
python -m pytest -q
```

测试通过只说明代码在小型夹具上正确，不代表真实数据、训练和回测已经验证。

## 限制

- 回测是研究模拟，不是实盘收益，也不构成投资建议。
- 回测默认不计冲击成本，没有订单簿排队和成交容量模型。
- 日线回测无法刻画开盘集合竞价里的成交先后。

## 许可和来源

本项目没有开源许可证，只供个人、非商业用途。第三方公式和代码的来源、修改范围和许可证见
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 和 [`licenses/`](licenses)。

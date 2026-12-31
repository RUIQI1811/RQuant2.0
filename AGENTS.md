# RQuant 规则（所有 agent 只看这一份）

**本文件是唯一的规则文件。** Codex 等工具会自动读它；Claude Code 通过 `CLAUDE.md` 里的一行引用读它。
原来的 `agent.md` 和 `.claude/rules/` 2026-12-30 已并进来并删除。改规则只改这里，不要在 `CLAUDE.md` 或别处另写一份。

本文件要保持在 32 KiB 以内（Codex 默认只读这么多）。细节放进 `docs/`，这里留要点和链接：

| 要做什么 | 先看 |
| --- | --- |
| 任何任务 | `docs/PROJECT_STATUS.md`：现在做到哪了（默认设置、回测结论、实盘状态、打开的 PR） |
| 用命令行跑数据、因子、训练、报告 | `docs/user-guide.md` |
| 改动、重建或新增因子集 | `docs/factor-sets.md` 里的契约，`docs/adding-factor-sets.md` |
| 判断一组因子有没有用 | `docs/group-test.md` |
| 跑长任务 | `docs/job-queue.md` |
| 决定新文件放哪里 | `docs/file-layout.md` |
| 实盘文件、对账、日报 | `trading/ptrade/README.md`、`docs/live-review.md` |

发生冲突时依次以这些为准：用户在当前任务里的要求、本文件、源码和测试、`config/default.yaml` 和运行清单、其他文档。
文档和代码对不上时，顺手把文档改对。

## 1. 实盘安全（硬规则）

实盘在国金证券 PTrade 上，用真钱。

- 没有用户在当前任务里明确确认，任何 agent 都不能下真实订单，也不能改任何文件里的 `LIVE_DRY_RUN`。
- 改 `live/` 或 `trading/` 下的文件前先问用户。Claude Code 有 `.claude/hooks/protect_live.py` 会停下来问；其他 agent 没有这个 hook，要自己问。
- 换实盘策略或模型要用户确认，而且先做研究模块对账（候选池和 top50 与回测逐只核对），通过后才交给用户。
- 仓库里的生成文件（`trading/ptrade/generated/`）保持 `LIVE_DRY_RUN = True`。交给用户粘贴进 PTrade 的文件放在台式机的
  `F:\项目\RQuant2.0\live\current\`，按用户 2026-11-17 的要求直接改成 `False`；`live/` 不进 git。
- 账号、资金账号、持仓明细、密码、token 不写进仓库、日志或回复。**这个 GitHub 仓库是公开的。**

## 2. 和用户沟通

- 用中文。先给结论，再给口径和 run id；没验证的写「未验证」。
- 费用一律用人民币（元），不用美元。
- 用户的常用时区是美西（UTC-8）。A 股相关时间是北京时间（比美西快 16 小时），写时间时注明时区。

## 3. 机器和环境

- **重任务只在用户的 Windows 台式机（黑武士）上跑**：项目在 `F:\项目\RQuant2.0`，9950X3D、64 GB 内存、RTX 5070 Ti。
  旧笔记本已停用，Mac 只用来讨论和审阅。旧文档里的 `D:\自己瞎搞\RQuant2.0` 指旧机器。
- 没有 Tushare token 和本地数据的地方（云端容器、Mac）不运行 `rquant data ...`、`rquant factors build/validate`、`rquant walk-forward`、
  `rquant report`，只在 PR 里写清楚命令。
- 跑得久或占内存的任务用 `scripts/ops/job_queue.py` 排队，不从 agent 会话里直接起进程：会话一断进程就没了，几个大任务同时跑也会用光内存。
- 两个 RD-Agent 任务不要同时在一个 WSL 里跑（单个回测就接近 32 GB）。
- 台式机上只用名为 `rquant` 的 Python 3.11 Conda 环境，不用系统 Python、`base` 或其他工程的环境。开始前确认解释器和导入来源：

  ```bash
  conda activate rquant
  python -c "import os, sys, rquant; print(os.environ.get('CONDA_DEFAULT_ENV')); print(sys.executable); print(rquant.__file__)"
  ```

  `rquant.__file__` 要指向当前 checkout。不对就先报告实际输出，不要用全局安装或长期设置 `PYTHONPATH` 掩盖；唯一的例外是跑 worktree
  里未合并的代码（`docs/file-layout.md` 第 3 节）。重建环境前先问用户。
- 云端容器没有 conda，用 Python 3.11 的虚拟环境加 `pip install -e ".[dev]"`，只跑测试和代码检查。
- `TUSHARE_TOKEN` 只来自环境变量，不写进源码、配置、日志、测试夹具或回复。

## 4. git 和 PR

- 只在新分支上改，开 draft PR；不直接推送 `main`，不改写已有分支历史。
- **PR 由 Claude 审阅，做完且检查通过后由 Claude 合并**，不用用户审阅（用户 2026-12-25）。用户说过先不合并的不合并；
  换实盘策略仍要用户确认。Codex 等其他 agent 不合并，留给 Claude 审。
- 提交前在 Python 3.11 下通过 `python -m ruff check src tests scripts .claude` 和 `python -m pytest -q`（CI 一样；Claude Code 里用 `/pr-check`）。
  没有代码改动、只改文档时，跑和文档有关的检查即可，其余交给 CI。
- 任务改变了 `docs/PROJECT_STATUS.md` 里的任何一项时，在同一个 PR 里更新它。
- git worktree 只建在 `.claude/worktrees/<名字>/`，不在 `F:\项目` 下另建 `RQuant2.0-*`；`.claude/hooks/worktree_location.py` 会拦。
- 先用 `git status --short` 和 `git diff` 分清用户已有的改动，不覆盖、不回退、不顺手整理无关内容。

## 5. 研究口径

每个新回测、因子集或模型对比都按下面做；用户在当前任务里另有要求时以用户为准，并在结果里写明哪项不同。
`config/default.yaml` 已是这套口径，命令里仍写明 `--universe main` 等参数，方便看 run 记录。Claude Code 里用 `/backtest-main <因子集>`，
其他 agent 照 `.claude/commands/backtest-main.md` 里的命令执行。

- **股票池**：只用沪深主板 `main`（60 + 000/001/002/003，逐日剔除 ST 和上市不满 60 个交易日）。不再拿 `sh_main`、`csi300` 做对比。
  因子库在 `data/factors-main/`。
- **先主板，后微盘**：新测试先在 `main` 上做；微盘池的对比用户要求才加。
- **时间**：walk-forward 从 2015 年起（`--first-year 2015`，每年用前 3 个完整自然年训练），主要看 2020 年以后，2022 年以后是样本外。
  因子库仍全期构建（2010 年起，加 300 个交易日预热）。
- **模型**：LightGBM，1 日标签（下一开盘到再下一开盘），16 线程。同一批对比不能混 8 线程和 16 线程的 run。
- **组合**：top50，每天最多换 5 只：`rquant --universe main report <RUN_ID> --topk 50 --n-drop 5 --rebalance-days 1`。
  换参数再跑 `report` 要加 `--copy-to <新 run 名>`。
- **基线**：单次对比用 jq240 的 `20261211T224640Z-f1f25484`（数据到 2026-12-08）；整组判定现在的研究基准是 jq240 + paper_alpha
  （`blend5-jq240_paper_alpha-seeds42-46`，5 个种子平均）。数据日期不同就先重跑基线。
- **不按收益挑因子**：因子集成员不能按单因子 IC 或回测收益挑。例外只有两个：自动挖出来的因子先过 2015 至 2021 年的 IC 粗筛
  （`docs/rdagent.md` 1.6 节），和用户指定的样本内 `oap_jq_cnc_ic`。2022 年以后的数据已经看过多次，不要再用它调参或挑选。
- **先去重，再加**（用户 2026-12-30）：新因子和已有因子、和组里别的新因子日均截面秩相关 ≥ 0.7 的先去掉，只看相关性不看收益，
  脚本 `scripts/factor_selection/dedup_new_columns.py`。
- **一组新因子要不要**：按 `docs/group-test.md` 整组判定（5 对种子，2022 年以后模型 Rank IC 差和前 10% 收益差 t 都 ≥ 2，
  2015 至 2021 年都为正，Rank IC 差还要过 Bonferroni）。开跑前先登记 `docs/group-trials.csv`，试过没采用的也算次数。
- **多重检验**：单因子粗筛加 BH（q ≤ 5%），从多个方案里挑最好的用 White's Reality Check。
- **怎么下结论**：Sharpe 标准误约 ±0.45，回测默认没算冲击成本。差距在这个量级内就写「在噪声内」，不写成提升。
  每条结论写清楚股票池、因子集、模型、组合、时间段和 run id。
- **仓位控制**：不再测固定配比，只研究会随时间变化的方法（用户 2026-12-24）。
- 最终可交易结论以 A 股约束下的 long-only 回测为准：次日开盘成交、100 股单位、T+1、停牌和涨跌停限制、期末卖不掉的持仓要披露。
  IC、多空分组收益只用于诊断。

## 6. 代码和目录

RQuant 是个人、非商业用途的 A 股日频研究框架：Tushare 是唯一市场数据源；Qlib 0.9.7（安装包，不内嵌源码）管数据集、模型、记录和回测；
KunQuant 编译并计算所有公式因子。

| 目录 | 内容 |
| --- | --- |
| `src/rquant/` | 产品代码。因子公式在 `factors/libraries/`，KunQuant 缺的算子在 `factors/extensions/`，和外部工具交换数据在 `integrations/` |
| `tests/` | 快速、确定性的测试；`tests/panel_reference/` 是迁到 KunQuant 前的 Pandas 实现，只用来逐格对照 |
| `config/default.yaml` | 默认研究和执行参数 |
| `scripts/` | `analysis/` 从已保存的 run 做分析，`factor_selection/` 生成选择型因子集，`ops/` 任务队列 |
| `trading/` | 粘贴进券商客户端的实盘策略和构建脚本，不属于 `rquant` 包 |
| `data/`、`runs/`、`live/`、`reports/` | 本地数据、运行记录、实盘文件、零散笔记，不进 git |

- 本项目独立于旧版 RQuant 和 StockTradebyZ，不从那些工程导入代码、复制产物或混用环境。
- 不要手工编辑生成的数据来「修好」结果：修生成逻辑，再用正式命令重建。

### 改代码时

- 先读相关源码、测试、配置和清单，只改完成任务所需的最小范围。
- 保持 Python 3.11 兼容，遵循 `pyproject.toml` 的 Ruff 规则和 120 字符行宽。
- 新行为要有测试，用小型临时夹具，不依赖网络和全量数据。改第 7 节的语义时，至少有一个改动前失败、改动后通过的回归测试。
- 不吞掉异常，不用空结果冒充成功，不靠关警告掩盖问题；失败要留下明确的 `failed` 状态和异常信息。
- 路径经项目根目录解析，运行数据不逃出根目录；清单和关键产物原子写入；会改变结果的参数都要进入可审计输入。
- 不新增依赖，除非现有依赖做不到，并先说明必要性和锁定方式。
- 因子只用 KunQuant 实现，只通过 `factors/libraries/registry.py` 注册，不在 CLI、加载器、引擎里硬编码名字；
  不依赖 `KunQuant.predefined`。优先组合公共算子，表达不了的最小能力才放进 `extensions/`。
- 从第三方迁入或改写公式时保留来源、版本、修改边界和许可证，同步更新 `THIRD_PARTY_NOTICES.md`；不删改其中和 `licenses/` 里适用的声明。

## 7. 数据和研究契约

这些语义改错会让结果悄悄出错，改之前先找到契约、调用链和回归测试：

- **单位**：Tushare `vol` 是手、`amount` 是千元；标准化后 `raw_volume` 是股、`raw_amount` 是元。VWAP 必须是同口径的成交额除以成交量。
- **复权**：复权价格、成交量和 `factor` 必须能还原原始价格，不混用复权基准。
- **停牌**：保留为不可交易的缺口，不用前值伪造行情。
- **历史时点**：股票池、指数成分、行业、ST、涨跌停都用当时可知的信息，不用现在的成分或名称回填。
- **无前视**：第 t 天的特征只用 t 日收盘及以前已知的信息；财报用首次披露值，从公告日起、且所有更早报告期都已公告后才可用；
  次日才公布的数据放到下一个交易日。每个因子集都要有「截断数据重算」的回归测试。
- **对齐**：标签、特征和股票池用同一交易日历，训练边界按预测期限清除（purge）。
- **因子目录**：列名和顺序是稳定契约，不暴露上游原始名称；总数和各因子集列数只在 `docs/factor-sets.md`「目录总览」维护。
- **指纹**：清单记录目录、实现、后端、标准数据和外部参考输入的指纹；实现指纹过期的因子库不能当作当前代码的产物复用
  （核对方法见 `docs/user-guide.md`「验证因子」）。
- **`factors build` 会原子替换整个同名目录**，加 `--start/--end` 也一样，不是追加；没有用户授权不要在现有完整因子库上做限定日期构建。
  需要的空闲磁盘至少是输出体积的两倍加 1 GiB，不得并发写同一个因子集。
- **异常值**：NaN、Inf、常数截面、零方差要显式处理。

Tushare 同步：

- 分区只在 Parquet 和清单都在、状态 `complete`、查询指纹一致、SHA-256 没变时复用；不完整的重新获取。
- 中断后先看 `run.json`、`run.log` 和分区清单，再用相同的 `--through` 续跑；用户没有明确要求就不加 `--force`。
- 一个 `TushareCollector` 的所有端点共用一个 60 秒滑动窗口限流器，重试也计入额度；默认 190 次/分钟是保守值，端点有更严的限制时按更严的来。
- 进度写 stderr，最终 JSON 只写 stdout；`--no-progress` 只关显示。改采集、缓存、重试、限流或进度时，同步更新配置、`docs/user-guide.md` 和测试。

## 8. 跑长任务

`rquant doctor`（联网）、`rquant data ...`、`factors build/validate`、`walk-forward`、`report` 会联网、处理全量数据或跑很久。
用户没要求跑时，只给出命令、预计影响和产物位置。用户要求跑时：

- 用正式 CLI，写明完整参数和日期，不用临时脚本直接调内部 runner；
- 成功与否看 stdout 返回的 `run_directory/run.json` 的 `status`、`inputs`、`outputs`、`error`，再核对 `run.log` 和约定产物，不能只看目录在不在；
- 失败先诊断，不要没找到原因就重跑昂贵任务。

## 9. 安全边界

- 不删除或覆盖 `data/`、`runs/`、模型、缓存或用户文件；要清理先列出精确目标。用户明确要求删的直接删。
- 不执行 `git reset --hard`、批量 checkout、递归删除等破坏性命令。
- 不把本地数据、token、持仓、日志和运行产物上传到外部服务。
- 不改无关配置来让测试通过，不跳过测试来变绿。

## 10. 交付

回复简洁、可核对：改了什么和为什么、关键文件、实际跑过的检查和结果、没跑的长任务或真实数据验证、已知风险。
测试通过不等于真实数据同步、因子构建、训练或回测已经验证；证据不足就写「未验证」。

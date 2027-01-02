# 文件存放规范

所有 agent（Claude、Codex 等）和用户自己都按这份规范放文件。**本项目的一切东西都放在项目根目录
（笔记本 `D:\自己瞎搞\RQuant2.0`，黑武士 `F:\项目\RQuant2.0`）里面，不在项目外另建 `RQuant2.0-*` 之类的文件夹。**
例外只有三种：WSL 里的工具工作目录、系统临时目录、券商客户端，见最后一节。

拿不准放哪里时，按下面的表找最接近的一行；还找不到就放 `runs/<主题>/`，并在交接里写清楚路径。

## 1. 进 git 的

| 放什么 | 放哪里 |
| --- | --- |
| 产品代码 | `src/rquant/` |
| 测试 | `tests/` |
| 默认配置、qrun workflow | `config/` |
| 从已保存 run 做分析的脚本 | `scripts/analysis/` |
| 生成选择型因子集成员的脚本 | `scripts/factor_selection/` |
| Windows 任务队列和安装脚本 | `scripts/ops/` |
| 实盘策略源码、构建脚本、模型、生成文件（`LIVE_DRY_RUN = True`） | `trading/ptrade/`、`trading/qmt/` |
| 研究说明、结论、操作步骤 | `docs/<主题>.md`；过时的移到 `docs/archive/` |
| 项目进度 | `docs/PROJECT_STATUS.md` |
| 给 agent 的规则 | 只有根目录 `AGENTS.md`；`CLAUDE.md` 只引用它 |
| 项目介绍 | `README.md`（中文）和 `README.en.md`（英文），两份一起改 |

## 2. 不进 git 的（已在 `.gitignore`）

| 放什么 | 放哪里 |
| --- | --- |
| Tushare 原始数据、标准化数据、Qlib provider、分钟线 | `data/raw/`、`data/canonical/`、`data/qlib/`、`data/minutes/` |
| 因子库 | `data/factors/<因子集>/`（csi300），其他股票池 `data/factors-<universe>/<因子集>/` |
| 缓存 | `data/cache/` |
| RD-Agent 导出的数据、密钥文件 | `data/rdagent/` |
| CLI 的运行记录（`run.json`、`run.log`、预测、回测） | CLI 自己写的 `runs/<命令>/<run-id>/`，不要挪 |
| 任务队列的任务、日志 | `runs/_queue/`（`scripts/ops/job_queue.py` 自己写） |
| 一项研究的汇总、比较表、额外脚本的输出 | `runs/<主题>/`，如 `runs/rules/r1/`、`runs/rdagent/main_v4/`，里面放 `summary.md` |
| 交给用户实盘的文件（`LIVE_DRY_RUN = False`） | `live/current/`，旧版移到 `live/archive/`，说明在 `live/README.md` |
| 实盘日报、每周和回测的比较（含持仓，不能进 git） | `runs/live/reports/`、`runs/live/weekly/<日期>/`（`docs/live-review.md`） |
| 每周比较用的实盘模型（GRU 太大，不进 git） | `runs/live/models/`（`docs/live-review.md`） |
| 零散笔记、审计 | `reports/` |
| 删 worktree 前留下的未提交文件 | `runs/_worktree-leftovers/<worktree 名>/` |
| 不再用但暂时不删的旧结果 | `runs/_archive/` |
| 回测自动产生的临时文件（Qlib 每次读预测都会留一份副本） | `runs/_tmp/`，程序自己写，任务队列每天删掉放了 3 天以上的；要留的东西不要放这里 |
| 一次性的临时文件 | 系统临时目录；必须放项目里时用根目录 `tmp_*`，任务结束删掉 |

## 3. Git worktree

以下命令以黑武士为例，在笔记本上把项目根目录换成 `D:\自己瞎搞\RQuant2.0`。

- **所有 worktree 都建在 `.claude/worktrees/<名字>/`**（已在 `.gitignore`，Claude 桌面版也自动建在这里）。
  不要建在 `..\RQuant2.0-<名字>` 这样的同级目录，也不要建在 `reports/`、`runs/` 下面。

  ```powershell
  cd F:\项目\RQuant2.0
  git fetch origin <分支>
  git worktree add .claude\worktrees\<名字> origin/<分支>
  ```

- 跑某个未合并 PR 的代码：数据和运行记录仍写主 checkout，代码从 worktree 取。

  ```powershell
  conda activate rquant
  $env:PYTHONPATH = "F:\项目\RQuant2.0\.claude\worktrees\<名字>\src"
  python -m rquant --root F:\项目\RQuant2.0 --universe main walk-forward ...
  ```

- worktree 里只放代码。运行产出一律写主 checkout 的 `data/`、`runs/`、`live/`，否则删 worktree 时会一起丢。
- 用完（PR 合并或关闭、对账做完）就删。只用 Windows 的 git 删（`git worktree remove`，或送进回收站后
  `git worktree prune`），不要从 WSL 里对 Windows 仓库跑 git。删之前先把未提交的文件复制到
  `runs/_worktree-leftovers/<名字>/`。

## 4. 项目根目录外的例外

- **WSL 里的 RD-Agent 工作目录**：`~/rdagent-<轮次>`（如 `~/rdagent-v5`），RD-Agent 要求在 Linux 文件系统里跑。
  跑完把汇总和采纳的因子复制到 `runs/rdagent/<轮次>/`。WSL 读本项目的代码时用
  `/mnt/f/项目/RQuant2.0/.claude/worktrees/<名字>`，不要另建同级 checkout。
- **系统临时目录**（C 盘）：只放随时可以删的东西。测试的临时文件在它的 `rquant-tests/` 里，任务队列每天
  删掉放了 3 天以上的；KunQuant 和 joblib 不认带中文的路径，所以这些不能放进项目。查阅 Qlib 上游源码的临时 checkout 也放这里。
- **券商客户端**：PTrade/QMT 里粘贴的策略只是 `live/current/` 里文件的副本。

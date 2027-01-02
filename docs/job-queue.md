# 训练任务队列和自动恢复

笔记本和黑武士分别用本机的 `scripts/ops/job_queue.py` 排队跑长任务。先在本机项目根目录运行 `python scripts\ops\job_queue.py status`，
确认队列正在运行并检查可用内存。安装后由 Windows 任务计划程序启动队列，关闭 Claude 应用不会中断任务。

## 加任务、看状态、取消

在 `rquant` 环境里运行。下面是黑武士上的训练示例，预计峰值 20 GB，超过 16 GB 笔记本的容量。

```powershell
python scripts\ops\job_queue.py add --name jq240-seed43 --mem-gb 20 -- `
  python -m rquant --root F:\项目\RQuant2.0 --universe main walk-forward --model lgb --horizon 1d `
  --factor-set jq240 --first-year 2015 --through 2026-12-08 --seed 43 --resume
python scripts\ops\job_queue.py status
python scripts\ops\job_queue.py cancel <任务 id>
python scripts\ops\job_queue.py pause    # 停掉正在跑的任务，不再开始新的；排队顺序和已有结果都保留
python scripts\ops\job_queue.py resume   # 接着跑
```

- `add` 会打印任务 id，并记下当前目录、`PATH`、`PYTHONPATH` 和 conda 环境，跑 worktree 里的代码照常先设 `PYTHONPATH`。
  其他环境变量不保存（可能有密钥），任务运行时从用户的系统环境变量里取。
- `--mem-gb` 填这个任务的峰值内存。没跑过就估高一点；跑过一次后按 `status` 里的 `peak` 填。
- 用显卡的任务加 `--gpu`。
- 命令要写成可执行文件加参数；要跑几条命令就写成脚本再排进来。
- 输出在 `runs/_queue/<任务 id>/log.txt`，队列自己的记录在 `runs/_queue/runner.log`。

## 什么时候开始，断了怎么办

- 显卡任务同时最多一个，其他任务同时最多一个，各自按加入的先后跑。
- 队列不管任务之间的依赖：前一个任务失败满次数后，后一个照样开始。要用前一个任务输出的任务，开头自己检查输入齐不齐。
- 剩余内存（物理内存和 Windows 可提交内存里较小的）减去正在跑的任务还会用的部分，要够这个任务再加 8 GB 才开始。
- 剩余内存低于 4 GB 时，停掉最晚开始的那个队列任务，重新排队。队列只会停自己启动的任务。
- 重启或崩溃时断掉的任务会自动重跑，最多 10 次；因为内存不够或暂停被队列停掉的不算次数。自己报错退出的任务隔 5 分钟重试，一共最多 3 次。

**任务要能从头再跑一遍而不出错**：重跑用的是同一条命令，已经做完的部分由任务自己跳过。

- `rquant walk-forward` 加 `--resume`：接着同一条命令、同样配置、数据、因子和代码的最近一次没跑完的 run，做完的年份不重训，
  run id 不变。没有这样的 run 就新开一个。同一条命令已经在跑时不要用。
- 自己写的脚本：每做完一年或一个种子就写一个文件（先写临时文件再改名），开头检查，有了就跳过。

## 清理临时文件

队列每天看一次 `runs/_tmp/`（回测的临时文件）和 `%TEMP%\rquant-tests\`（测试的临时文件），删掉放了 3 天以上的东西，
删了几个记在 `runs/_queue/runner.log`。

## 安装

在主 checkout 里运行一次，不需要管理员权限，重复运行也没关系：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\ops\install_windows.ps1
```

它做三件事：

1. 登记计划任务 `RQuant job runner`：用户登录后 5 分钟内启动队列，队列退出了也在 5 分钟内拉起来。
2. 队列每 5 分钟看一次 Claude 桌面应用，没开就打开。想让它一直关着，就建一个空文件 `runs\_queue\claude-app-off`，
   删掉这个文件就恢复。
3. 插电时不自动睡眠、不休眠。

加 `-Uninstall` 移除计划任务，正在跑的任务会跑完。

限制：电脑重启后要有人登录 Windows，队列和 Claude 应用才会启动。

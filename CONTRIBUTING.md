# 开发、比较与回退

主线 `main` 保留可复现版本。开发新算法前从主线创建短期分支。历史标签采用 `v主版本.次版本.修订号`，已经推送的标签保留原指向。提交只包含一项可说明变化和验证方式的修改。

## 日常操作

在工程根目录运行下列命令。开始前查看工作区，若有本地修改，请先分组提交或备份。

```powershell
git status --short --branch
git pull --ff-only
git switch -c feature/your-change
git add -- '05-方案B四麦轮赛车/04-算法参考/planner.py'
git diff --cached --stat
git diff --cached
python -B tools/check_public.py
python -B tools/check_build.py
git commit -m "planner: 概括这次修改"
python -B tools/check_public.py --history
git push -u origin feature/your-change
```

在 GitHub 上比较分支，检查差异和测试后再合并。单人本地验证完也可以用 `git switch main`、`git merge --ff-only feature/your-change`、`git push origin main`。发布前更新 CHANGELOG，给通过测试的提交加带说明的标签，例如 `git tag -a vX.Y.Z -m "说明"`，核对指向后单独推送该标签。

## 比较与回退

```powershell
git tag --list --sort=-version:refname
git log --oneline --decorate --graph -20
git diff --stat v6.2.0 v7.0.0
git worktree add --detach ../light-elec-v7.0 v7.0.0
```

最后一条会把旧版源码放在另一个目录，不影响当前改动。历史版本需要自行准备运行环境和本地资源。撤回已发布的一次普通提交时，确认工作区干净后用 `git revert 提交号` 新建撤回记录，测试再推送。不要覆盖公共历史，也不要在存放预算和原件的主工作区清理被忽略文件。

## 发布范围

- `.gitignore` 默认忽略未批准目录。用 `git check-ignore -v -- 路径` 查原因。新增文件需要同时核对忽略规则和 `tools/check_public.py` 的范围。不要通过强制加入绕过审核。
- 检查工具读取暂存区内容。加 `--history` 后检查本地所有分支和标签可达的历史文件。它会拦截越界路径、超过 512 KiB 的文件、常见密钥和部分本地路径，不会发送文件。暂存区检查还会拦截文档、表格和 HTML 中常见的人民币金额与采购字段。此项只对待提交版本生效。旧版验证记录曾含几项预算汇总，已发布的历史提交保留原状。推送前还要人工查看差异、提交消息和作者信息。
- 只提交合成测试样例和未实测的车辆模板。不要把真实日志、相机帧、模型、个人联系方式或采购文档写进 Git。远端源码仓库不能代替本地完整资料备份。
- 策略验证固定随机种子、密度、驱动、对手和双方颜色。保留旧入口及其指纹，分开记录开发样本与验收样本。桌面速度和仿真成绩不能当作实车成绩。

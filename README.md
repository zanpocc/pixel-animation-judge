# pixel-animation-judge

像素人物动画生成 + 决策模型：任意像素人物、任意动画。
生图模型出候选帧，judge 模型打分，循环试错直到动画达标。

## 工作流

Muse 写代码和方案推到这里，你在 RTX 5060 的电脑上拉下来跑，
结果推回仓库，Muse 再读结果给下一步。

## 目录

- `docs/character-spec.md` — 像素小人角色与动作规格表
- `docs/decision-model-plan.md` — 决策模型方案（M2：帧序列 judge 模型）
- `docs/m2-training-resources.md` — 训练资源分配（RTX 5060 / Mac mini / Colab）
- `data/m2-dataset.py` — 数据集脚手架：帧归一化 + 自动生成坏样本
- `training/check_env.py` — 在训练机上检查 Python / PyTorch / CUDA

## 当前状态

- 角色：像素小人（棕发、红围巾、蓝外套），概念图已定稿
- Judge 第一版动作：待机、走、跳
- M2 数据集脚手架已跑通，待收集好样本
- Judge v1 训练代码已就绪（`training/judge_model.py`、`training/train_judge.py`），
  RTX 5060 环境已验证通过；先收集好样本再正式训练

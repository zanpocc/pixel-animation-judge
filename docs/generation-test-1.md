# 生成测试 1：第一次让 Judge 评新生成的动画

目标：Judge 在训练集上已经 0.97（332 对，2026-12-11 第二轮），
但那是“认自己见过的破坏”。真正的考验是：新生成的动画，
Judge 的分数跟人的眼睛是不是一致。这一步就是生成 → 打分 →
对照，跑通这个循环。

## 测什么角色、什么动作

用已经定稿的像素小人（docs/character-spec.md），别换角色，
先把“生成”这个变量孤立出来：

- 角色：像素小人冒险者，侧视图朝右，64×64 画布，角色高约 40 px，
  脚底固定在同一基线。棕短发 #5B3A29、皮肤 #F2C29B、亮蓝上衣
  #2E86DE、深蓝裤子 #1B3A5C、红围巾 #E4572E（绕颈一圈，前端打结，
  尾端垂在胸前至腰部，绝不横飘）、深灰鞋 #333333、描边 #222222。
- 待机 4 帧，8 fps：身体上下起伏 1 px，脚不动，第 3 帧眨眼。
- 走路 8 帧，10 fps：脚步落点固定，循环首尾闭合，脚不打滑。
- 跳跃 6 帧，12 fps：起跳 2 帧、腾空 2 帧、落地 2 帧，落地帧下蹲。

上一次待机 4 帧没过关的原因要写进提示词里防住：第 2 帧比例变大、
围巾四帧乱飘、首尾接不上。

## 生成提示词（给生图模型，每动作一条）

共用前缀（每条都带上，别省）：
`16-bit pixel art sprite sheet, side view facing right, 64x64 canvas per frame,
character about 40px tall, feet on the same baseline in every frame,
hard edges, no blur, no gradient, transparent background.
Character: short brown hair #5B3A29, skin #F2C29B, bright blue jacket #2E86DE,
dark blue pants #1B3A5C, red scarf #E4572E wrapped around the neck with the
end hanging down the front of the chest to the waist, never flying sideways,
dark gray shoes #333333, dark outline #222222.
Strictly identical proportions, colors and silhouette in every frame.`

- 待机：`4-frame idle animation loop, 8fps: subtle 1px vertical bob, feet
  completely still, frame 3 blinks, frame 1 and frame 4 connect seamlessly.`
- 走路：`8-frame walk cycle loop, 10fps: legs alternate stepping forward,
  feet land on fixed spots without sliding, first and last frame connect
  seamlessly into a loop.`
- 跳跃：`6-frame jump, 12fps: 2 frames crouching to launch, 2 frames airborne,
  2 frames landing with a crouch.`

## 两条生成路线（二选一，先走一条就行）

1. 本地模型（RTX 机）：便宜，能批量试错。先在本地跑通再说质量。
2. gpt-image-2（第三方代理）：质量更高，但 2026-12-10 第一次连通测试
   返回 rate_limit_reached，底层 Codex 账号的用量窗口已耗尽。
   额度恢复时间未知，先别等它；key 只在用户要求时临时用，绝不存盘。

## 打分命令（RTX 机，PowerShell）

```powershell
git pull
py training\score.py --model training\judge_v1.pt --frames <候选动画的帧目录> --action idle --fps 8 --calib "-19.59,-40.88"
py training\score.py --model training\judge_v1.pt --frames <候选动画的帧目录> --action walk --fps 10 --calib "-19.59,-40.88"
py training\score.py --model training\judge_v1.pt --frames <候选动画的帧目录> --action jump --fps 12 --calib "-19.59,-40.88"
```

注意：

- `--calib "-19.59,-40.88"` 只对手头这个检查点有效（第二轮自查打印
  的好坏原始分均值）。下一轮重训后检查点自带 calib，不用再传。
- 总分看校准后的 0-100，也看原始分：未见过的数据上总分常被压到
  0 或 100，原始分更能看出差距。
- 诊断归因（“为什么”）目前还不准：5 种破坏的最差分项全是 physics。
  train_judge.py 已加保持项（--preserve-weight），等下一轮重训后
  再看归因有没有改善；这一轮先只信总分和最差帧。

## 对照记录（每条生成结果记一行）

| 动作 | 生成路线 | Judge 总分 / 原始分 | 最差帧 | 你的判断（行 / 不行，哪帧） | 一致吗 |
|------|----------|---------------------|--------|------------------------------|--------|
| 待机 |          |                     |        |                              |        |
| 走路 |          |                     |        |                              |        |
| 跳跃 |          |                     |        |                              |        |

通过标准：Judge 给高分的，你看着也行；Judge 打回去的，你也觉得
有问题；至少能分出“能用的”和“不能用的”。不一致的例子就是下一
轮最值钱的数据。

## 别再测的东西

- `data/test` 里那 8 组（马 + 骑士攻击）已经进训练集了，再跑
  score_test 测它们没有意义。

## 2026-12-12 发现的读帧顺序 bug（重训前必修）

`training/train_judge.py` 的 `load_frames` 原来按文件名字典序排帧，
`frame_10` 排在 `frame_2` 前面。本地 60 组数据里 35 组超过 10 帧，
332 对训练样本里 175 对受影响（LPC 的 39 对都 ≤9 帧，不受影响）
（Knight 待机 51、走路 34、跳跃 30、Slash2 101、Benchmoth 多组
11–25 帧），这些序列训练时顺序是打乱的；`score.py` 共用同一个
函数，超过 10 帧时报的"最差帧"编号也对不上。好坏样本用了同一套
打乱顺序，所以 0.97 的排序准确率没有被完全推翻，但模型学到的
时序语义对长序列是错的，loop_break 弱、诊断归因差可能都与此有关。

本地已修复（未推送）：新增 `training/frame_order.py` 按帧号数字
排序，`load_frames` 改用它，`training/test_frame_order.py` 回归
测试通过（101 帧）。和 preserve-weight 修复一起推送后重训，
顺序：git pull → py training\test_frame_order.py →
py training\train_judge.py --data-dir data\samples --smoke →
满 100 轮。数据不用重切，旧检查点结构不变、照常加载，
但旧检查点是在打乱顺序上训的，生成测试请用重训后的。
待机 4 / 走路 8 / 跳跃 6 帧的候选本身不受字典序影响（都 ≤10 帧）。

## 2026-12-12 发现的打分入口两个问题（生成测试前必修）

1. `score.py` 的 `load_candidate` 的 def 行丢了，函数体挂在
   `score_frames` 的 return 后面成了死代码：py_compile 能过，
   但 main() 一调用就 NameError，生成测试的打分入口跑不起来。
   已恢复为模块级函数，新增 `training/test_score_candidate.py`
   用 ast 静态检查守住（本地没 torch，import 不了 score.py）。
2. 打分预处理与训练不一致：训练帧全是 m2.normalize 的产物
   （去纯色底 + 等比补边到 128），但 `load_frames` 和精灵条
   路径原来是 convert RGB 后直接拉伸到 128x128。白底生成图
   不去底会被整组拒绝（alizard 的马实测总分约 0），非方形
   帧格拉成方形正是模型被训练去罚的比例变形。已修复：新增
   `training/frame_prep.py`（与 m2.normalize 同一套逻辑），
   `load_frames` 与精灵条切分共用；`training/test_frame_prep.py`
   逐像素对照 m2.normalize 并验证白底去底、白肚皮保留、比例
   不拉伸。本地实测：500 张真实训练帧新旧预处理逐像素一致，
   训练数据不受影响。顺带给空帧目录和 --strip 漏 --n-frames
   加了明确报错，不再是看不懂的崩溃。

推送后 RTX 顺序更新为：git pull →
py training\test_frame_order.py →
py training\test_frame_prep.py →
py training\test_score_candidate.py →
py training\train_judge.py --data-dir data\samples --smoke →
满 100 轮 → 生成测试。

# 生成第五批：参考图 + 姿态骨架双约束（实验设计，2026-12-16）

## 要回答的问题

第四批结论：参考图锚定压住了比例漂移（伸展姿势高极差 13→4、
围巾断裂消失），但视角在腾空帧松动（jump-cand4 第 4–5 帧偏正面）。
第五批只问一件事：**在参考图锚定之上叠加姿态骨架约束，能不能把
视角也钉住，同时不丢掉一致性收益？** 骨架管"朝哪、摆什么姿势"，
参考图管"是谁"。

## 骨架从哪来（2026-12-16 实测结论）

自动提取走不通。MediaPipe Pose 在本仓库像素帧上的实测
（脚本在目标 hidden_files/pose_extract_test*.py）：

- 最近邻放大 ×4：0/55 检出（Benchmoth walk/idle、cand3、cand4，白/黑底都一样）；
- 双线性平滑 + 高斯模糊 + heavy 模型 + 阈值 0.1：10/64 零星检出，
  逐帧不连续，做不成骨架序列。

与社区经验一致（DWPose 同样读不了像素图）。所以骨架手工编：
`data/pose_skeletons.py`，按走路生物力学相位（接触→下沉→经过→
上推 ×2）编 COCO-18 关键帧，数值锚点全部实测：站立高 116@128
（Benchmoth 三组实测 110–123）、身体起伏 ±3（实测 top-y 极差
2–6）、跳跃峰值 -29@128 在第 4 帧（jump-cand4 实测脚底弧线）。
自检全过：步幅峰在接触帧（56/54）、谷在经过帧（4/6），
循环回绕跳变 8 ≤ 最大步进 28。叠加 cand3 好帧目视验证：
接触帧脚踝落在脚上、经过帧腿并拢、髋高对齐；手臂摆幅按
cand3 实测加大到 ±18。

产物：`skeleton-idle.png`（1024×256）、`skeleton-walk.png`
（2048×256）、`skeleton-jump.png`（1536×256），256px 帧格，
与生成规格逐格对齐，整条横图一次生成（不是逐帧独立生成——
逐帧独立生成正是社区案例里漂移的根源，骨架条 + 精灵条同图
生成保留单图内的时序一致性）。

## 实验臂（三臂对照，walk + jump）

| 臂 | 参考图（IP-Adapter） | 骨架（ControlNet OpenPose） | 目的 |
|----|----------------------|------------------------------|------|
| A | 有 | 无 | 复刻 cand4 方法，对照组 |
| B | 有 | 有 | 双约束，本批主角 |
| C | 无 | 有 | 消融：骨架单独能管多少 |

每臂每动作 4 个 seed，共 24 条。先 smoke：B 臂 jump 用 1 个 seed
扫 ControlNet 强度 0.6 / 0.8 / 1.0，盲看视角再定强度，然后跑满。

模型（SDXL 路线，沿用 generation-local-setup.md）：
SDXL 1.0 Base + fp16fix VAE + Pixel Art XL LoRA 0.9 +
IP-Adapter Plus SDXL（h94/IP-Adapter，参考图=围巾修正版定稿
概念图，scale 0.7 起步）+ ControlNet OpenPose SDXL
（xinsir/controlnet-openpose-sdxl-1.0）。提示词用
generation-test-1.md 共用前缀 + 动作句，加
`sprite sheet, N frames in a horizontal strip, equal-width cells,
pure white background`（纯白底走 strip_background 去底，
与训练同一套）。

## 算力路由（显存账，2026-12-16 核对）

双约束全家桶：SDXL fp16 ~6.5G + IP-Adapter Plus ~2.5G +
ControlNet SDXL ~1.4–2.5G + 工作内存 ~2.5G ≈ 13.4G，
RTX 5060 的 7.9G 装不下（实测 SDXL+单个 ControlNet 在 12G 卡上
峰值 11.5GiB）。所以：

- **B 臂（双约束）→ Colab T4（16G）**，Muse 用 Colab CLI 直接
  操作（2026-12-16 已授权）。T4 费率 1.32 单位/时，下载模型 +
  24 条生成约 1–1.5 小时 ≈ 2 单位。
- A/C 臂单约束可在 RTX 上靠 ComfyUI 卸载跑，但为保证三臂同
  环境可比，建议三臂都在 Colab 同一会话跑完。

驱动脚本：`generation/gen_dual_colab.py`（diffusers，
StableDiffusionXLControlNetPipeline + load_ip_adapter）。
**未在 GPU 上实测过**——先跑 smoke 段（1 条 B 臂 jump）确认
模型加载与显存，再跑满批。

## 预注册盲标标准（打分之前写死，沿用前四批口径）

每条候选人先盲标、再量数、最后才看 Judge 分：

1. **视角**：纯侧面帧数 / 总帧数。B 臂成功线：jump 4 个 seed
   中 ≥3 个全帧纯侧面（cand4 是 6 帧里 3 帧纯侧面）。
2. **一致性**：伸展姿势帧高极差 @128 ≤ 6（cand4 是 4，cand3
   是 13）；围巾 6 帧完整不断裂。B 臂不能比 A 臂差。
3. **时序**：walk 腿交替（相邻 IoU 不出现连续 ≥0.9 的重复帧，
   cand1 的病）；jump 脚底弧线峰值在第 4±1 帧。
4. **循环**（walk）：循环 IoU 与相邻 IoU 同量级（cand3 为 0.40）。

判定：B 同时满足 1+2+3 且 A 不满足 1 → 双约束成立，本地路线
定型为"参考图 + 骨架"；B 满足 1 但 2 变差 → 骨架强度或
IP-Adapter scale 需要再平衡（先降 ControlNet 强度到 0.6 复测
1 个 seed 再下结论）；B 与 A 无差别 → 骨架在 256px 帧格太粗，
下一步试 512px 帧格（4096×512 条，Colab 可跑）或改用
lineart/depth 类约束。

## 对 Judge 的预注册预期（重训结果回来后对照）

- B 臂 jump 应排在 cand4 之上（视角修好、一致性不丢）；
  jump 排序题升级为五级：B ≳ cand4 ≳ cand3 > cand2 > cand1。
- 若 Judge 把 B 排到 cand4 之下，看维度：若是风格/一致性维度
  在罚骨架带来的姿势僵硬，说明 Judge 对"姿势自然度"敏感，
  这是新信息；若 B 的最差帧指向骨架最别扭的帧（预计第 4 帧
  收腿），说明 Judge 与骨架的薄弱点对齐，骨架可迭代。
- C 臂预期：视角好、身份漂（围巾/比例飘），Judge 应给出
  "视角对、一致性差"的镜像诊断，与 cand3 同类。

## 排队与顺序

1. 第三轮重训（Colab 进行中）出结果 → 先对照八条盲标下结论；
2. 本批 smoke（B 臂 jump，强度三档）→ 定强度；
3. 跑满 24 条 → 盲标 + 测量 → prep_generated 预处理 → Judge 打分对照；
4. 不一致样本（人行 Judge 不行 / 人不行 Judge 行）单独登记，
   是否回流训练集等用户点头（沿用既有规矩，不自动回流）。

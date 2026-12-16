# 本地生成路线：RTX 5060（7.9G 显存）上跑像素精灵生成

2026-12-13 备。背景：generation-test-1.md 定了两条路线（本地 RTX /
gpt-image-2 代理），本地路线一直没落到"装什么、怎么跑"。这份把
本地路线写成可执行清单，等重训后的新检查点就绪即可开跑；
生成本身不依赖 Judge，可以在重训的同时先装好环境、先生成候选，
重训一完立刻打分对照。

## 选型结论（按 7.9G 显存筛）

主路线：ComfyUI + SDXL 1.0 Base + Pixel Art XL LoRA（nerijs/pixel-art-xl，
v1.1）。理由：SDXL 在 8G 显存上以 fp16 可跑 1024x1024（ComfyUI
显存不足时自动分块卸载）；Pixel Art XL 专为把 SDXL 像素收成
8x8 干净块而训，1024 画布 / 8 = 128 真像素，再由
data/prep_generated.py 收成 64x64 并吸附角色调色板。
参考：https://pixelartharbor.com/blog/comfyui-pixel-art-workflow
（SDXL + fp16 VAE + Pixel Art XL，LoRA 强度 0.85–1.0，
euler/normal 或 dpmpp_2m/karras，22–28 步，CFG 6.5–7.5）。

备选（先别装）：FLUX 系的像素工作流（如 Sprite Forge 的
FLUX.2 Klein 4B + pixel LoRA）模型本体 4G + 文本编码器 5.6G，
官方实测整机峰值约 15.5G（16G 卡），7.9G 上大概率要靠大量
CPU 卸载、慢且不稳。SDXL 路线跑通后再评估。

## 安装（RTX Windows，PowerShell）

1. 装 ComfyUI（官方 Windows 便携包或 git 版均可），确认能打开
   http://127.0.0.1:8188 的默认界面。
2. 模型放进 ComfyUI 的 models 目录：
   - checkpoints：sd_xl_base_1.0.safetensors（SDXL 1.0 Base）
   - vae：sdxl_vae_fp16fix.safetensors（fp16 修复版 VAE）
   - loras：pixel-art-xl-v1.1.safetensors
3. 默认文生图工作流改三处：Load LoRA 接 pixel-art-xl（强度
   0.85–1.0）；Load VAE 单独接 fp16fix 并喂给 VAE Decode；
   画布按动作帧数选横条尺寸（见下）。
4. 采样：euler + normal，25 步，CFG 7。

## 生成规格（与 generation-test-1.md 的提示词配套）

- 精灵条横向等宽帧格，帧格边长 256（4 帧=1024x256，
  6 帧=1536x256，8 帧=2048x256）；显存吃紧就先 4 帧待机试水。
- 提示词直接用 generation-test-1.md 的共用前缀 + 动作句，
  另加一句 `sprite sheet, N frames in a horizontal strip,
  equal-width cells, transparent background`。
- 每动作先生成 8 个候选（换 seed），不要只生成 1 个：
  Judge 的价值在"从一堆候选里挑"，单候选测不出区分度。
- 透明底：SDXL 直出多为纯色底。纯色底没关系——
  prep_generated 的吸附只处理不透明像素，底色会被吸附成
  调色板色污染角色。正确做法：生成时要求纯白底，预处理前
  先用 ComfyUI 的去底节点或本仓库 m2 的 strip_background
  逻辑去底（训练侧同一套，frame_prep 已共用）。
  prep_generated 输入应为已去底的 RGBA 精灵条。

## 预处理 → 打分（仓库内，RTX 上）

```powershell
py data\prep_generated.py --strip <候选精灵条.png> --n-frames 8 --out data\generated\walk-cand1
py training\score.py --model training\judge_v1.pt --frames data\generated\walk-cand1 --action walk --fps 10
```

prep_generated 做：等分切帧 → 全帧统一裁剪框（脚底基线对齐）
→ 最近邻缩 64x64 → 颜色吸附到角色定稿调色板；并打印每帧
包围盒、脚底基线漂移、平均色距。诊断只供对照参考，不做
好坏判定——判定只归 Judge（检测器原则）。

## 对照记录（每候选一行，沿用 generation-test-1.md 的表）

每动作 8 候选 × 3 动作 = 24 行。人先盲标"行/不行+哪帧"，
再看 Judge 分数，避免被分数带偏；不一致的行单独标出，
那是下一轮最值钱的数据（考虑把不一致候选经人工确认后
作为新训练组回流，但回流要等用户点头，不自动进训练集）。

## 预期与风险（实话）

- SDXL 像素风的一致性是三条路线里最弱的：帧间比例、围巾
  位置大概率飘。这正是 Judge 要测的东西，飘得越真实，
  对照越有信息量；但若 8 个候选全军覆没，先换 seed/强度
  再下结论，别急着判 Judge 不行。
- 2048 宽横条在 7.9G 上可能触发显存卸载变慢，属正常；
  先用待机 4 帧（1024x256）验证全链路，再上走路 8 帧。
- 本地生成质量上限低于 gpt-image-2；本地路线定位是
  "便宜批量测 Judge"，不是最终美术产线。

"""切泛化测试组：判官没见过的东西，看它能不能分出好坏。

切到 data/test/（不进 data/samples，不污染训练数据）：
  - 像素马（两个 CC0 来源）：walk / run / idle，马是四足动物，
    训练数据里全是两足类人角色。
  - 骑士攻击（Dark Knight 包里现成的）：Attack1 / Slash / Slash2 / Slash3，
    训练数据里没有攻击动作。

马原图都是朝左的，这里水平翻转成朝右，和训练数据方向一致，
这样测的是“身体类型”而不是“朝向”。

用法：
  py data/cut_test.py --src data/diverse --out data/test
  # --src 下要有 knight/（Knight 2D）和 horse/（Horse.zip 解开的 Horse/
  #   目录 + alizard 的三张 cycle 图）

测试：
  py training/score_test.py --model training/judge_v1.pt --test-dir data/test
  # 攻击组检查点里没有 attack 的说明，会跳过；加 --action walk 可以
  # 借 walk 的说明评（条件错配，只看视觉主干能不能分好坏）。
"""
import argparse
import importlib.util
from pathlib import Path

from PIL import Image

from cut_diverse import cut_knight, load_m2_dataset, write_group


def split_strip(img: Image.Image, fw: int) -> list:
    """横向帧条按帧宽等分，并水平翻转成朝右。"""
    img = img.convert("RGBA")
    n = img.size[0] // fw
    out = []
    for i in range(n):
        f = img.crop((i * fw, 0, (i + 1) * fw, img.size[1]))
        out.append(f.transpose(Image.FLIP_LEFT_RIGHT))
    return out


def cut_horse(root: Path, out: Path, m2) -> int:
    n = 0
    base = root / "horse"
    # ScratchIO：60x33 的帧，Walk 8 帧、Run 6 帧
    for action, fname in [("walk", "Horse_Walk.png"), ("run", "Horse_Run.png")]:
        p = base / "horse-scratchio" / "Horse" / fname
        if not p.exists():
            print(f"跳过马 {action}：缺 {p}")
            continue
        frames = split_strip(Image.open(p), 60)
        write_group(frames, out / f"{action}-horse-scratchio", m2, fps=8.0, action=action)
        n += 1
    # alizard：82x66 的帧，run 5 帧、idle 7 帧
    for action, fname in [("run", "horse_run_cycle_0.png"), ("idle", "horse_idle_cycle.png")]:
        p = base / fname
        if not p.exists():
            print(f"跳过马 {action}：缺 {p}")
            continue
        frames = split_strip(Image.open(p), 82)
        write_group(frames, out / f"{action}-horse-alizard", m2, fps=8.0, action=action)
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/diverse")
    ap.add_argument("--out", default="data/test")
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    m2 = load_m2_dataset(Path(__file__).parent / "m2-dataset.py")
    n = cut_knight(src, out, m2, actions=("attack1", "slash", "slash2", "slash3"),
                   action_map={"attack1": "attack", "slash": "attack",
                               "slash2": "attack", "slash3": "attack"})
    print(f"knight 攻击：{n} 组")
    n = cut_horse(src, out, m2)
    print(f"马：{n} 组")
    (out / "README-test.md").write_text(
        "# 泛化测试组\n\n"
        "马：ScratchIO Animated Horse（CC0，https://opengameart.org/content/animated-horse）\n"
        "与 alizard pixel horse（CC0，https://opengameart.org/content/pixel-horse）。\n"
        "原图朝左，已水平翻转成朝右，和训练数据方向一致。\n\n"
        "攻击：Dark Knight 2D（CC0，comphonia，https://opengameart.org/content/dark-knight-2d-character-sprites）\n"
        "的 Attack1 / Slash / Slash2 / Slash3。训练数据里没有攻击动作。\n\n"
        "测试：py training/score_test.py --model training/judge_v1.pt --test-dir data/test\n",
        encoding="utf-8")
    print(f"完成，写到 {out}")


if __name__ == "__main__":
    main()

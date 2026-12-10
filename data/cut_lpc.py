"""从 Liberated Pixel Cup 上游库切出待机 / 走 / 跳的真实好样本。

LPC 身体表是按动作分文件的：spritesheets/body/bodies/<body>/walk.png 等，
每张表 64x64 一格，4 行对应 4 个方向（n, w, s, e），列是帧。
本脚本只取侧面（e 行，朝右），拼成横条后复用 m2-dataset.py 的流程：
归一化 128x128 + 5 种破坏 + pairs.json，输出成 train_judge.py 能直接读的组。

用法（在 RTX 机器上，仓库根目录）：
    git clone --depth 1 https://github.com/LiberatedPixelCup/Universal-LPC-Spritesheet-Character-Generator.git lpc-upstream
    py data\\cut_lpc.py --lpc-dir lpc-upstream --out data\\samples

组名按动作开头（walk-lpc-male），因为 train_judge.py 按组名前缀认动作。
来源与署名：见输出目录下的 README-lpc.md（作者与许可证来自上游 CREDITS.csv
与 sheet_definitions/body/body.json，使用时请保留）。
"""
import argparse
import importlib.util
import json
from pathlib import Path

from PIL import Image

CELL = 64
# 行顺序与 tools/layout/universal-expanded.json 一致：n, w, s, e
DIRECTIONS = {"n": 0, "w": 1, "s": 2, "e": 3}
ACTIONS = ["walk", "idle", "jump"]

# 穿戴方案：身体表本身没有头，必须把头 / 头发 / 上衣 / 裤子 / 鞋叠上去
# 才是完整角色。路径里的 {anim} 会被换成 walk / idle / jump。
# 顺序 = 叠放顺序（从下到上）。
OUTFITS = {
    "male": [
        "body/bodies/male/{anim}.png",
        "legs/pants/male/{anim}.png",
        "feet/shoes/basic/male/{anim}.png",
        "torso/clothes/longsleeve/longsleeve/male/{anim}.png",
        "head/heads/human/male/{anim}.png",
        "hair/bangsshort/adult/{anim}.png",
    ],
    "female": [
        "body/bodies/female/{anim}.png",
        "legs/pants/thin/{anim}.png",
        "feet/shoes/basic/thin/{anim}.png",
        "torso/clothes/longsleeve/longsleeve/female/{anim}.png",
        "head/heads/human/female/{anim}.png",
        "hair/bangsshort/adult/{anim}.png",
    ],
    "teen": [
        "body/bodies/teen/{anim}.png",
        "legs/pants/thin/{anim}.png",
        "feet/shoes/basic/thin/{anim}.png",
        "torso/clothes/longsleeve/longsleeve/teen/{anim}.png",
        "head/heads/human/male_small/{anim}.png",
        "hair/bangsshort/adult/{anim}.png",
    ],
}


def load_m2_dataset(script: Path):
    spec = importlib.util.spec_from_file_location("m2_dataset", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def composite_sheet(spritesheets: Path, layers: list[str], action: str) -> Image.Image:
    """把同一动作的多个图层按 64x64 网格叠成一张整表。"""
    base = None
    for rel in layers:
        p = spritesheets / rel.format(anim=action)
        if not p.exists():
            print(f"  缺图层，跳过此层：{p}")
            continue
        layer = Image.open(p).convert("RGBA")
        if base is None:
            base = Image.new("RGBA", layer.size, (0, 0, 0, 0))
        base.alpha_composite(layer)
    if base is None:
        raise FileNotFoundError(f"动作 {action} 没有任何可用图层")
    return base


def cut_group(spritesheets: Path, layers: list[str], action: str,
              direction: str, m2, outdir: Path) -> int:
    """切出一组侧面帧，写成好/坏样本，返回帧数。"""
    img = composite_sheet(spritesheets, layers, action)
    row = DIRECTIONS[direction]
    n_frames = img.size[0] // CELL
    frames = [
        img.crop((i * CELL, row * CELL, (i + 1) * CELL, (row + 1) * CELL))
        for i in range(n_frames)
    ]
    frames = [m2.normalize(f) for f in frames]

    outdir.mkdir(parents=True, exist_ok=True)
    good_dir = outdir / "frames"
    good_dir.mkdir(exist_ok=True)
    for i, f in enumerate(frames):
        f.save(good_dir / f"frame_{i}.png")

    pairs = []
    for name, fn in m2.CORRUPTIONS.items():
        bad = [m2.normalize(f) for f in fn(frames)]
        # 破坏后与好样本像素相同（比如 2 帧待机打乱顺序）就跳过，没意义
        if all(
            a.tobytes() == b.tobytes() for a, b in zip(frames, bad)
        ) and len(frames) == len(bad):
            continue
        bad_dir = outdir / "corrupted" / name
        bad_dir.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(bad):
            f.save(bad_dir / f"frame_{i}.png")
        pairs.append({"good": "frames", "bad": f"corrupted/{name}",
                      "corruption": name, "n_frames": len(frames)})

    (outdir / "pairs.json").write_text(
        json.dumps(pairs, ensure_ascii=False, indent=2), encoding="utf-8")
    (outdir / "meta.json").write_text(
        json.dumps({"n_frames": len(frames), "fps": 8.0,
                    "n_pairs": len(pairs), "action": action},
                   ensure_ascii=False, indent=2),
        encoding="utf-8")
    return len(frames)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lpc-dir", default="lpc-upstream",
                    help="LPC 上游库目录（git clone 下来的）")
    ap.add_argument("--out", default="data/samples",
                    help="输出目录，train_judge.py 的 --data-dir 指向这里")
    ap.add_argument("--bodies", nargs="+",
                    default=["male", "female", "teen", "child", "muscular"],
                    help="身体类型")
    ap.add_argument("--actions", nargs="+", default=ACTIONS)
    ap.add_argument("--direction", default="e", choices=DIRECTIONS)
    args = ap.parse_args()

    lpc = Path(args.lpc_dir)
    m2 = load_m2_dataset(Path(__file__).parent / "m2-dataset.py")
    out = Path(args.out)

    total_groups = 0
    for body in args.bodies:
        layers = OUTFITS.get(body)
        if layers is None:
            print(f"跳过（无穿戴方案）：{body}，可选：{sorted(OUTFITS)}")
            continue
        for action in args.actions:
            group = out / f"{action}-lpc-{body}"
            n = cut_group(lpc / "spritesheets", layers, action,
                          args.direction, m2, group)
            print(f"{group.name}：{n} 帧")
            total_groups += 1

    readme = out / "README-lpc.md"
    if not readme.exists():
        readme.write_text(
            "# LPC 真实样本来源\n\n"
            "切自 Liberated Pixel Cup 上游库：\n"
            "https://github.com/LiberatedPixelCup/Universal-LPC-Spritesheet-Character-Generator\n\n"
            "样本由身体、头、头发、上衣、裤子、鞋六个图层叠成，\n"
            "各图层的作者与许可证见上游 `CREDITS.csv` 与 `sheet_definitions/`\n"
            "下各图层的 json；身体表主要作者包括 bluecarrot16、JaidynReiman、\n"
            "Benjamin K. Smith (BenCreating)、Evert、Eliza Wyatt (ElizaWy)、\n"
            "TheraHedwig 等；许可证 OGA-BY 3.0 / CC-BY-SA 3.0 / GPL 3.0。\n"
            "使用、发布或再分发这些样本时请保留署名。\n",
            encoding="utf-8")
    print(f"完成：{total_groups} 组，写到 {out}")


if __name__ == "__main__":
    main()

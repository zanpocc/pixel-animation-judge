"""从 5 个非 LPC 的 CC0 来源切出待机 / 走 / 跳 / 跑的真实好样本。

来源（全部 CC0，见各输出目录下的 README-diverse.md；使用时保留署名）：
- Benchmoth 免费包：16 个角色 × 待机/走路，JSON 给每帧精确位置，10fps，
  取 64px 表、东向（朝右）。无跳。
- Dark Knight：Unity 图集 + .meta 帧表（Walk 34 帧、Idle 51 帧、Jump 30 帧），
  按 .meta 的 rect 裁帧，底部对齐到底线（保留跳跃高度），贴到 256 画布。
- Centurion（Chasersgaming）：24x32 帧条，96x32 一条 4 帧，取东向；
  蓝/绿/紫/红 4 个配色 × 待机/走/跑。跳只有单帧，跳过。
- Ranger（Chasersgaming）：16x24，取东向帧条；走/待机/跑 4 帧，跳 4 帧。
- Margery：单帧文件 24x26，取朝右；待机 2 帧、跑 6 帧。跳只有单帧，跳过。

骷髅（MV Platformer Skeleton）暂未收：单张 320x640 表的行与动作对应关系
在页面上没写清楚，硬切会张冠李戴，先放着。

用法（仓库根目录，先把各来源解压到 data/diverse/ 下）：
    py data\\cut_diverse.py --src data\\diverse --out data\\samples

组名按动作开头（walk-benchmoth-alien），因为 train_judge.py 按组名前缀认动作。
跑（run）是新增动作，train_judge.py 的 ACTIONS 里已有 run: 3。
"""
import argparse
import importlib.util
import json
import re
from pathlib import Path

from PIL import Image


def load_m2_dataset(script: Path):
    spec = importlib.util.spec_from_file_location("m2_dataset", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_group(frames, outdir: Path, m2, fps: float = 8.0, action: str = None) -> int:
    """frames: 未归一化的 RGBA 帧列表。归一化 + 破坏 + pairs.json + meta.json。
    动作写进 meta.json，训练时从这里读，不再只靠文件夹名前缀猜。"""
    frames = [m2.normalize(f) for f in frames]
    outdir.mkdir(parents=True, exist_ok=True)
    good_dir = outdir / "frames"
    good_dir.mkdir(exist_ok=True)
    for i, f in enumerate(frames):
        f.save(good_dir / f"frame_{i}.png")
    pairs = []
    for name, fn in m2.CORRUPTIONS.items():
        bad = [m2.normalize(f) for f in fn(frames)]
        if all(a.tobytes() == b.tobytes() for a, b in zip(frames, bad)):
            continue
        # 抽帧到 16 帧后与好样本相同的破坏是标签噪声，跳过
        # （见 m2-dataset.py 的 identical_after_sampling）。
        if m2.identical_after_sampling(frames, bad):
            print(f"  跳过 {outdir.name} 的 {name}：抽帧后与好样本相同")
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
        json.dumps({"n_frames": len(frames), "fps": fps,
                    "n_pairs": len(pairs),
                    "action": action or outdir.name.split("-")[0]},
                   ensure_ascii=False, indent=2),
        encoding="utf-8")
    return len(frames)


# ---------------- Benchmoth ----------------

def cut_benchmoth(root: Path, out: Path, m2) -> int:
    n = 0
    pack = root / "benchmoth"
    for char_dir in sorted(pack.glob("*")):
        if not char_dir.is_dir():
            continue
        for action in ["idle", "walk"]:
            js = char_dir / f"{char_dir.name}-{action}-64px.json"
            if not js.exists():
                continue
            d = json.loads(js.read_text(encoding="utf-8"))
            sheet = Image.open(char_dir / f"{char_dir.name}-{action}-64px.png").convert("RGBA")
            # directions 里找东向（E，angle 270）
            clips = [c for c in d["clips"] if c["id"] == action]
            if not clips:
                continue
            dirs = [x for x in clips[0]["directions"] if x["facing"] == "E"]
            if not dirs:
                continue
            frames = [sheet.crop((f["x"], f["y"], f["x"] + f["w"], f["y"] + f["h"]))
                      for f in dirs[0]["frames"]]
            write_group(frames, out / f"{action}-benchmoth-{char_dir.name}", m2, fps=10.0, action=action)
            n += 1
    return n


# ---------------- Dark Knight ----------------

META_RE = re.compile(
    r"- name: \d*([A-Za-z]+)(\d+)\s+rect:\s+serializedVersion: 2\s+"
    r"x: (\d+)\s+y: (\d+)\s+width: (\d+)\s+height: (\d+)")


def cut_knight(root: Path, out: Path, m2, actions=("walk", "idle", "jump"),
               action_map: dict | None = None) -> int:
    """action_map：把图集名映射成训练动作名，比如
    {"attack1": "attack", "slash": "attack"}——目录名还是 attack1-knight，
    但 meta.json 里的 action 写 attack，训练时按 attack 的说明打分。"""
    n = 0
    sprites = root / "knight" / "Knight 2D" / "Sprites"
    for action in actions:
        png = sprites / f"{action.capitalize()}.png"
        meta = sprites / f"{action.capitalize()}.png.meta"
        if not png.exists() or not meta.exists():
            print(f"跳过 Knight {action}：缺文件")
            continue
        img = Image.open(png).convert("RGBA")
        W, H = img.size
        rects = META_RE.findall(meta.read_text(encoding="utf-8", errors="ignore"))
        # 只要这个动画自己的帧。注意帧名里常带一个数字前缀做区分
        # （比如 Attack1 的帧叫 1Attack0000），比对时把数字都去掉。
        rects = [r for r in rects
                 if re.sub(r"\d", "", r[0]).lower() == re.sub(r"\d", "", action).lower()]
        rects = sorted(rects, key=lambda r: int(r[1]))
        frames = []
        for _, _, x, y, w, h in rects:
            x, y, w, h = int(x), int(y), int(w), int(h)
            top = H - y - h  # Unity 的 y 从底边算起
            cell = img.crop((x, top, x + w, top + h))
            # 底部对齐到底线，保留跳跃高度与走路起伏
            canvas = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
            canvas.alpha_composite(cell, ((256 - w) // 2, 246 - h))
            frames.append(canvas)
        write_group(frames, out / f"{action}-knight", m2, fps=8.0,
                    action=(action_map or {}).get(action, action))
        n += 1
    return n


# ---------------- Centurion ----------------

def cut_centurion(root: Path, out: Path, m2) -> int:
    n = 0
    base = root / "centurion" / "T Orbon"
    for color in ["Blue", "Green", "Purple", "Red"]:
        for action in ["idle", "walk", "run"]:
            strip = base / color / action.capitalize() / f"{action.capitalize()}_East_StripSheet.png"
            if not strip.exists():
                continue
            img = Image.open(strip).convert("RGBA")
            fw = img.size[0] // 4  # 96x32，一条 4 帧
            frames = [img.crop((i * fw, 0, (i + 1) * fw, img.size[1])) for i in range(4)]
            write_group(frames, out / f"{action}-centurion-{color.lower()}", m2, fps=8.0, action=action)
            n += 1
    return n


# ---------------- Ranger ----------------

def ranger_east_strip(root: Path, action: str):
    """优先用 PNG 版东向帧条，没有再用 BMP 版。"""
    base = root / "ranger"
    for pat in [f"**/*{action.capitalize()}*EAST*.png",
                f"**/*{action.capitalize()}*EAST*.bmp",
                f"**/NES_Ranger_{action.capitalize()}_EAST*.bmp"]:
        hits = sorted(base.glob(pat))
        if hits:
            return Image.open(hits[0]).convert("RGBA")
    return None


def cut_ranger(root: Path, out: Path, m2) -> int:
    n = 0
    for action in ["idle", "walk", "run"]:
        strip = ranger_east_strip(root, action)
        if strip is None:
            print(f"跳过 Ranger {action}：缺东向帧条")
            continue
        fw = strip.size[0] // 4
        frames = [strip.crop((i * fw, 0, (i + 1) * fw, strip.size[1])) for i in range(4)]
        write_group(frames, out / f"{action}-ranger", m2, fps=8.0, action=action)
        n += 1
    # 跳：不要收。Jump 的 64x24 合条 4 格是同一跳跃姿势的 4 个方向，
    # 不是 4 帧时间序列，收进来会教坏模型（已实测确认并删组）。
    return n


# ---------------- Margery ----------------

def cut_margery(root: Path, out: Path, m2) -> int:
    n = 0
    base = root / "margery"
    for action, files in [
        ("idle", ["Margery_Idle Right_0.png", "Margery_Idle Right_1.png"]),
        ("run", [f"Margery_Run Right_{i}.png" for i in range(6)]),
    ]:
        frames = []
        for name in files:
            p = base / name
            if not p.exists():
                print(f"跳过 Margery {action}：缺 {name}")
                frames = []
                break
            frames.append(Image.open(p).convert("RGBA"))
        if frames:
            write_group(frames, out / f"{action}-margery", m2, fps=8.0, action=action)
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/diverse",
                    help="解压后的各来源目录：benchmoth/ knight/ centurion/ ranger/ margery/")
    ap.add_argument("--out", default="data/samples")
    ap.add_argument("--only", nargs="*", default=None,
                    help="只切指定来源，如 --only benchmoth knight")
    args = ap.parse_args()

    m2 = load_m2_dataset(Path(__file__).parent / "m2-dataset.py")
    src, out = Path(args.src), Path(args.out)
    cutters = {"benchmoth": cut_benchmoth, "knight": cut_knight,
               "centurion": cut_centurion, "ranger": cut_ranger,
               "margery": cut_margery}
    total = 0
    for name, fn in cutters.items():
        if args.only and name not in args.only:
            continue
        c = fn(src, out, m2)
        print(f"{name}：{c} 组")
        total += c
    readme = out / "README-diverse.md"
    if not readme.exists():
        readme.write_text(
            "# 多样化真实样本来源（全部 CC0）\n\n"
            "- Benchmoth 免费包：16 个 CC0 像素角色（待机/走路），\n"
            "  https://benchmoth.itch.io/free-pixel-art-characters-cc0\n"
            "  原型是 Quaternius、KayKit、Kenney 的 CC0 3D 模型渲染而成。\n"
            "- Dark Knight 2D（comphonia）：37 个动作的写实渲染骑士，\n"
            "  https://opengameart.org/content/dark-knight-2d-character-sprites\n"
            "- Centurion / Ranger（Chasersgaming）：NES 风角色，\n"
            "  https://opengameart.org/content/rpg-asset-character-centurion-nes\n"
            "  https://opengameart.org/content/rpg-character-ranger-nes\n"
            "  注意：Centurion 四个方向的帧条像素完全相同，都是正面视图，\n"
            "  不是侧面；Ranger 的跳只有一张 4 方向合条，没有时间序列，未收。\n"
            "- Margery Limited（software_atelier）：手绘像素女孩，\n"
            "  https://opengameart.org/content/margery-limited\n"
            "各组目录下的 meta.json 记录帧数与 fps（Benchmoth 为 10fps，\n"
            "其余来源页面未注明，暂按 8fps 计）。\n",
            encoding="utf-8")
    print(f"完成：{total} 组，写到 {out}")


if __name__ == "__main__":
    main()

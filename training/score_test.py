"""批量测试判官的泛化能力：对 data/test/ 里的测试组逐组打分。

每个测试组是一个目录，里面是 frames/、corrupted/<破坏类型>/、
pairs.json、meta.json（切帧脚本生成）。对每组打好样本和每个坏
样本的总分，看好样本是不是都高于坏样本。

用法：
  py training/score_test.py --model training/judge_v1.pt --test-dir data/test
  py training/score_test.py --model training/judge_v1.pt --test-dir data/test --action walk

--action 不给时，按各组 meta.json 里的动作打分；给了就全部用这个
动作打分。--fallback-action 只在某组动作不在检查点里时生效，
借这个动作的说明去评（比如攻击组：检查点里没有 attack 的说明，
只能借 walk 的说明评——条件是错配的，这个结果只说明视觉主干
本身能不能分出好坏，不能说明判官懂攻击）。

输出示例：
  walk-horse-scratchio（动作 walk）：好 82.3 | 坏 foot_slide 12.1, ... | 5/5 分开
"""
import argparse
import json
from pathlib import Path

from score import load_judge, score_frames
from train_judge import load_frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="training/judge_v1.pt")
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--action", help="强制用这个动作的说明打分（见文件头说明）")
    ap.add_argument("--fallback-action", help="某组动作不在检查点里时，借这个动作的说明打分")
    ap.add_argument("--fps", type=float, default=8.0)
    ap.add_argument("--calib", help="手动校准参数，形如 -19.59,-40.88（只影响显示的总分，不影响排名）")
    args = ap.parse_args()

    model, ckpt, device = load_judge(args.model)
    calib = None
    if args.calib:
        g, b = args.calib.split(",")
        calib = {"good_raw": float(g), "bad_raw": float(b)}
    root = Path(args.test_dir)
    if not root.exists():
        raise SystemExit(
            f"找不到 {root}。先确认测试包解压到了这个位置——常见原因是 zip 里"
            f"多了一层 data/，实际在 {root.parent / 'data' / root.name}。")
    groups = sorted(p for p in root.iterdir() if p.is_dir() and (p / "pairs.json").exists())
    if not groups:
        raise SystemExit(f"{root} 里没有测试组，先用 data/cut_test.py 切。")

    total_ok = total_n = 0
    for group in groups:
        meta = group / "meta.json"
        action = json.loads(meta.read_text(encoding="utf-8")).get("action") \
            if meta.exists() else group.name.split("-")[0]
        score_action = args.action or action
        if score_action not in ckpt["specs"]:
            if args.fallback_action and args.fallback_action in ckpt["specs"]:
                score_action = args.fallback_action
            else:
                print(f"{group.name}：跳过，动作 {score_action!r} 不在检查点里。")
                continue
        good = score_frames(model, ckpt, device,
                            load_frames(group / "frames"), score_action, args.fps, calib)
        pairs = json.loads((group / "pairs.json").read_text(encoding="utf-8"))
        ok, bad_scores = 0, []
        for pair in pairs:
            bad = score_frames(model, ckpt, device,
                               load_frames(group / pair["bad"]), score_action, args.fps, calib)
            bad_scores.append(f"{pair['corruption']} {bad['total']:.1f}({bad['total_raw']:.1f})")
            if good["total_raw"] > bad["total_raw"]:
                ok += 1
        total_ok += ok
        total_n += len(pairs)
        flag = "" if score_action == action else f"（借 {score_action} 的说明评，条件错配）"
        print(f"{group.name}（动作 {action}）{flag}："
              f"好 {good['total']:.1f}({good['total_raw']:.1f}) | 坏 {', '.join(bad_scores)} | {ok}/{len(pairs)} 分开")

    print(f"合计：{total_ok}/{total_n} 分开")


if __name__ == "__main__":
    main()

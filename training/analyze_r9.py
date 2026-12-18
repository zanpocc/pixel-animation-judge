"""Round-9 acceptance verification + held-out penalty quantification.

Parses scores.txt (raw + dims) for rounds 8 and 9, checks the 12
preregistered round-9 criteria on RAW scores, and measures whether
held-out strips are systematically ranked below their blind rank
(the "held-out absorbs the penalty" pattern noted after round 9).

Blind ranks: full 12-strip order per action from rebuild_r9.py
(batch5-blind-labels.md, written before any scoring).
"""
import json
import re
from pathlib import Path

BASE = Path("/home/hatch/workspace/pixel-hero")

WALK_RANK = {"B-walk-s1": 12, "B-walk-s2": 11, "B-walk-s0": 10,
             "C-walk-s2": 9, "C-walk-s1": 8, "C-walk-s0": 7,
             "B-walk-s3": 6, "C-walk-s3": 5, "A-walk-s0": 4,
             "A-walk-s3": 3, "A-walk-s2": 2, "A-walk-s1": 1}
JUMP_RANK = {"B-jump-s0": 12, "C-jump-s2": 11, "B-jump-s2": 10,
             "C-jump-s0": 9, "B-jump-s3": 8, "C-jump-s3": 7,
             "B-jump-s1": 6, "C-jump-s1": 5, "A-jump-s1": 4,
             "A-jump-s0": 3, "A-jump-s2": 2, "A-jump-s3": 1}
GPT_WALK = {"walk-cand3": 3, "walk-cand2": 2, "walk-cand1": 1}
GPT_JUMP = {"jump-cand4": 4, "jump-cand3": 3, "jump-cand2": 2, "jump-cand1": 1}

HELD_R8 = {"B-jump-s2", "B-walk-s2", "C-walk-s1", "walk-cand2", "jump-cand3",
           "C-jump-s2", "A-walk-s3", "A-jump-s2"}
HELD_R9 = {"B-jump-s3", "B-walk-s0", "C-jump-s2", "A-walk-s3", "A-jump-s2",
           "C-walk-s1", "walk-cand3", "jump-cand3"}

DIM_CN = {"可读性": "readability", "一致性": "consistency", "循环": "loop",
          "物理合理": "physics", "风格统一": "style"}


def parse_scores(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    out = {}
    blocks = re.split(r"\$ /usr/bin/python3 training/score\.py", text)
    for b in blocks[1:]:
        m = re.search(r"--frames data/generated/(\S+)", b)
        if not m:
            m = re.search(r"--frames data/corpus-all/b5-(\S+)", b)
            name = m.group(1) if m else None
        else:
            name = m.group(1)
        if not name:
            continue
        tot = re.search(r"总分：([\d.]+) / 100（原始分 (-?[\d.]+)", b)
        if not tot:
            continue
        dims = {}
        for cn, en in DIM_CN.items():
            dm = re.search(rf"{cn}\s+([\d.]+)", b)
            if dm:
                dims[en] = float(dm.group(1))
        out[name] = {"total": float(tot.group(1)), "raw": float(tot.group(2)),
                     "dims": dims}
    return out


def rank_in(scores: dict, names: list, key="raw") -> dict:
    """1 = best (highest score). Ties share the better rank."""
    ordered = sorted(names, key=lambda n: -scores[n][key])
    ranks = {}
    for i, n in enumerate(ordered):
        if i and scores[n][key] == scores[ordered[i - 1]][key]:
            ranks[n] = ranks[ordered[i - 1]]
        else:
            ranks[n] = i + 1
    return ranks


def spearman(xs, ys):
    n = len(xs)
    def rk(v):
        order = sorted(range(n), key=lambda i: v[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    rx, ry = rk(xs), rk(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else 0.0


def pairwise_acc(scores, blind: dict):
    names = list(blind)
    ok = tot = 0
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            if blind[a] == blind[b]:
                continue
            tot += 1
            hi, lo = (a, b) if blind[a] > blind[b] else (b, a)
            if scores[hi]["raw"] > scores[lo]["raw"]:
                ok += 1
            elif scores[hi]["raw"] == scores[lo]["raw"]:
                ok += 0.5
    return ok, tot


def main():
    r9 = parse_scores(BASE / "round9/results/scores.txt")
    r8 = parse_scores(BASE / "round8/results/scores.txt")
    print(f"parsed: r9={len(r9)} items, r8={len(r8)} items")

    walk12 = list(WALK_RANK)
    jump12 = list(JUMP_RANK)
    walk7 = ["B-walk-s0", "B-walk-s1", "B-walk-s2", "B-walk-s3",
             "C-walk-s0", "C-walk-s1", "C-walk-s2"]
    r9w7 = rank_in(r9, walk7)
    r9w12 = rank_in(r9, walk12)
    r9j12 = rank_in(r9, jump12)
    r8w12 = rank_in(r8, walk12)
    r8j12 = rank_in(r8, jump12)

    def raw(s, n):
        return s[n]["raw"]

    crit = []
    # 1: gpt walk cand3>cand2>cand1 raw, cand2 raw>0
    c1_order = raw(r9, "walk-cand3") > raw(r9, "walk-cand2") > raw(r9, "walk-cand1")
    c1_tie = raw(r9, "walk-cand3") == raw(r9, "walk-cand2") > raw(r9, "walk-cand1")
    crit.append(("1 gpt走路 cand3>cand2>cand1 且 cand2原始>0",
                 "PASS" if c1_order and raw(r9, "walk-cand2") > 0 else
                 "PARTIAL" if c1_tie and raw(r9, "walk-cand2") > 0 else "FAIL",
                 f"cand3={raw(r9,'walk-cand3')} cand2={raw(r9,'walk-cand2')} cand1={raw(r9,'walk-cand1')}"))
    # 2: B-jump s0>s2>s3>s1
    bj = ["B-jump-s0", "B-jump-s2", "B-jump-s3", "B-jump-s1"]
    crit.append(("2 B-jump s0>s2>s3>s1",
                 "PASS" if all(raw(r9, bj[i]) > raw(r9, bj[i + 1]) for i in range(3)) else
                 "PARTIAL" if raw(r9, "B-jump-s2") > raw(r9, "B-jump-s3") else "FAIL",
                 " ".join(f"{n}={raw(r9,n)}" for n in bj)))
    ok, tot = pairwise_acc(r9, GPT_JUMP)
    crit.append(("3 gpt跳跃 ≥5/6", "PASS" if ok >= 5 else "FAIL", f"{ok}/{tot}"))
    crit.append(("4 idle-cand1 ≥50", "PASS" if r9["idle-cand1"]["total"] >= 50 else "FAIL",
                 f"total={r9['idle-cand1']['total']}"))
    crit.append(("5 C-walk-s1 在7条走路排4-6",
                 "PASS" if 4 <= r9w7["C-walk-s1"] <= 6 else "FAIL",
                 f"rank={r9w7['C-walk-s1']}/7 raw={raw(r9,'C-walk-s1')}"))
    crit.append(("6 B-walk-s0 在7条走路排第3",
                 "PASS" if r9w7["B-walk-s0"] == 3 else "FAIL",
                 f"rank={r9w7['B-walk-s0']}/7 raw={raw(r9,'B-walk-s0')}"))
    cj = rank_in(r9, ["C-jump-s0", "C-jump-s1", "C-jump-s2", "C-jump-s3"])
    crit.append(("7 C-jump-s2 在C-jump排1-2",
                 "PASS" if cj["C-jump-s2"] <= 2 else "FAIL", f"rank={cj['C-jump-s2']}/4"))
    aw = rank_in(r9, ["A-walk-s0", "A-walk-s1", "A-walk-s2", "A-walk-s3"])
    aw_all = all(raw(r9, f"A-walk-s{i}") < raw(r9, "B-walk-s1") for i in range(4))
    crit.append(("8 A-walk-s3排第2且A-walk全<B-walk-s1",
                 "PASS" if aw["A-walk-s3"] == 2 and aw_all else "PARTIAL" if aw_all else "FAIL",
                 f"s3 rank={aw['A-walk-s3']}/4 all_below={aw_all}"))
    crit.append(("9 C-jump-s1 低于B-jump-s0≥20(总分)",
                 "PASS" if r9["B-jump-s0"]["total"] - r9["C-jump-s1"]["total"] >= 20 else "FAIL",
                 f"{r9['C-jump-s0']['total'] if False else r9['B-jump-s0']['total']}-{r9['C-jump-s1']['total']}"))
    aj = rank_in(r9, ["A-jump-s0", "A-jump-s1", "A-jump-s2", "A-jump-s3"])
    aj_all = all(raw(r9, f"A-jump-s{i}") < raw(r9, "C-jump-s1") for i in range(4))
    crit.append(("10 A-jump-s2排第3且A-jump全<C-jump-s1",
                 "PASS" if aj["A-jump-s2"] == 3 and aj_all else "PARTIAL" if aj_all else "FAIL",
                 f"s2 rank={aj['A-jump-s2']}/4 all_below={aj_all}"))
    crit.append(("11 B-walk-s2 在7条走路排第2",
                 "PASS" if r9w7["B-walk-s2"] == 2 else "FAIL", f"rank={r9w7['B-walk-s2']}/7"))

    print("\n== 第九轮验收（原始分口径）==")
    for name, verdict, detail in crit:
        print(f"[{verdict}] {name} :: {detail}")
    npass = sum(1 for _, v, _ in crit if v == "PASS")
    npart = sum(1 for _, v, _ in crit if v == "PARTIAL")
    print(f"PASS {npass} / PARTIAL {npart} / FAIL {len(crit)-npass-npart}（第12条可复现性另查日志）")

    print("\n== 排序质量（Spearman 盲标 vs 原始分；成对准确率）==")
    for label, scores, blind in [("r8 walk12", r8, WALK_RANK), ("r9 walk12", r9, WALK_RANK),
                                 ("r8 jump12", r8, JUMP_RANK), ("r9 jump12", r9, JUMP_RANK),
                                 ("r8 gpt-walk", r8, GPT_WALK), ("r9 gpt-walk", r9, GPT_WALK),
                                 ("r8 gpt-jump", r8, GPT_JUMP), ("r9 gpt-jump", r9, GPT_JUMP)]:
        names = list(blind)
        rho = spearman([blind[n] for n in names], [scores[n]["raw"] for n in names])
        ok, tot = pairwise_acc(scores, blind)
        print(f"{label}: rho={rho:.3f} pairwise={ok}/{tot}={ok/tot:.3f}")

    print("\n== 留出罚量化：judge名次 − 盲标名次（12条内，>0=判官排得比盲标差）==")
    def gaps(scores, blind, ranks12):
        out = {}
        for n, br in blind.items():
            blind_rank = len(blind) + 1 - br  # 1=best
            out[n] = ranks12[n] - blind_rank
        return out
    for label, scores, held, rw, rj in [("r8", r8, HELD_R8, r8w12, r8j12),
                                        ("r9", r9, HELD_R9, r9w12, r9j12)]:
        gw, gj = gaps(scores, WALK_RANK, rw), gaps(scores, JUMP_RANK, rj)
        g = {**gw, **gj}
        held_g = [g[n] for n in g if n in held]
        train_g = [g[n] for n in g if n not in held]
        print(f"{label}: 留出条({len(held_g)}) 平均罚={sum(held_g)/len(held_g):+.2f} "
              f"入训条({len(train_g)}) 平均罚={sum(train_g)/len(train_g):+.2f}")
        worst = sorted(g.items(), key=lambda kv: -kv[1])[:6]
        print(f"   罚最重: " + ", ".join(f"{n}({'+' if v>0 else ''}{v}{'*' if n in held else ''})" for n, v in worst))

    print("\n== r8→r9 状态切换条（* = 该轮留出）==")
    gw8, gj8 = gaps(r8, WALK_RANK, r8w12), gaps(r8, JUMP_RANK, r8j12)
    gw9, gj9 = gaps(r9, WALK_RANK, r9w12), gaps(r9, JUMP_RANK, r9j12)
    g8, g9 = {**gw8, **gj8}, {**gw9, **gj9}
    for n in sorted(set(g8) | set(g9)):
        s8 = "*" if n in HELD_R8 else " "
        s9 = "*" if n in HELD_R9 else " "
        print(f"{n:12s} r8罚={g8[n]:+3d}{s8} (raw {r8[n]['raw']:+.2f})  r9罚={g9[n]:+3d}{s9} (raw {r9[n]['raw']:+.2f})")
    for n in ["walk-cand2", "walk-cand3", "jump-cand3"]:
        print(f"{n:12s} r8 raw={r8[n]['raw']:+.2f}{'*' if n in HELD_R8 else ''}  r9 raw={r9[n]['raw']:+.2f}{'*' if n in HELD_R9 else ''}")

    print("\n== r9 未过项分项剖面 ==")
    for n in ["B-jump-s3", "C-walk-s1", "B-walk-s0", "A-jump-s2", "A-walk-s3", "B-jump-s1"]:
        d = r9[n]["dims"]
        print(f"{n:12s} raw={r9[n]['raw']:+.2f} " +
              " ".join(f"{k}={v:.1f}" for k, v in sorted(d.items(), key=lambda kv: kv[1])))

    out = {"r9": r9, "r8": r8,
           "criteria": [{"name": n, "verdict": v, "detail": d} for n, v, d in crit]}
    (BASE / "round10/r9-analysis.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nwrote round10/r9-analysis.json")


if __name__ == "__main__":
    main()

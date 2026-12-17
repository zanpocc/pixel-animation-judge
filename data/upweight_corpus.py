"""语料对加权：把引用 batch-5 语料条的对复制 N 倍。

第八轮：1020 对里语料对只有约 59 对，合成破坏主导梯度，
语料内的细微排序（B-jump-s1 身份崩坏等）学不透。复制 3 倍
后语料对占比约 15%。

用法：python3 data/upweight_corpus.py <samples_root> [times]
"""
import json
import sys
from pathlib import Path


def main() -> None:
    root = Path(sys.argv[1])
    times = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    total_before = total_after = 0
    for g in sorted(root.iterdir()):
        pf = g / "pairs.json"
        if not pf.exists():
            continue
        pairs = json.loads(pf.read_text())
        total_before += len(pairs)
        extra = []
        for p in pairs:
            if "b5-" in p["good"] or "b5-" in p["bad"] or "corpus" in p["good"] or "corpus" in p["bad"]:
                extra.extend([dict(p) for _ in range(times - 1)])
        if extra:
            pairs = pairs + extra
            pf.write_text(json.dumps(pairs, ensure_ascii=False, indent=1))
        total_after += len(pairs)
    print(f"pairs {total_before} -> {total_after}")


if __name__ == "__main__":
    main()

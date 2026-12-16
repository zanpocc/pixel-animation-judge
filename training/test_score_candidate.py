"""回归测试：score.py 的 load_candidate 必须是模块级函数。

2026-12-12 发现它的 def 行丢了，函数体挂在 score_frames 的
return 后面成了死代码：py_compile 能过，但 main() 一调用
load_candidate 就 NameError，生成测试的打分入口直接跑不起来。
本地没有 torch、import 不了 score.py，所以用 ast 静态检查。
跑法：py training/test_score_candidate.py
"""
import ast
from pathlib import Path


def main() -> None:
    src = (Path(__file__).parent / "score.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    top_level = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert "load_candidate" in top_level, \
        f"load_candidate 不是模块级函数，现有：{sorted(top_level)}"
    # main() 里调用的本文件函数都得真的存在
    called = {n.func.id for n in ast.walk(tree)
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    missing = {c for c in called
               if c in {"load_judge", "calibrated_total", "score_frames",
                        "load_candidate", "main"} and c not in top_level}
    assert not missing, f"调用了不存在的函数：{missing}"
    print("OK：load_candidate 是模块级函数，main() 的调用都能解析")


if __name__ == "__main__":
    main()

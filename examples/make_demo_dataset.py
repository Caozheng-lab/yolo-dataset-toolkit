"""一行命令生成演示数据集（等价于 `ydt demo -o demo-dataset --inject-issues`）。

    python examples/make_demo_dataset.py
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ydt import demo  # noqa: E402


if __name__ == "__main__":
    out = demo.build("demo-dataset", images=60, inject_issues=True)
    print(f"已生成 {out}")
    print("下一步：ydt audit demo-dataset --examples 2 --html demo-report.html")

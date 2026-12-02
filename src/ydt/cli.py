"""命令行入口：ydt audit / convert / split / demo。"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from . import __version__


def _fmt_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def _print_audit(result, *, show_examples: int = 0) -> None:
    mark = {"PASS": "[ OK ]", "WARN": "[WARN]", "FAIL": "[FAIL]"}[result.verdict]
    print(f"{mark} {result.root}")
    print(
        f"       图片 {result.images} · 标签 {result.label_files} · 标注框 {result.instances} · "
        f"类别 {len(result.class_counts)} · 用时 {result.elapsed:.1f}s"
    )

    for issue in sorted(result.issues, key=lambda i: (i.level != "error", -i.count)):
        tag = "ERR " if issue.level == "error" else "WARN"
        print(f"  [{tag}] {issue.title} —— {issue.count} 处")
        print(f"         {issue.advice}")
        if show_examples:
            for ex in issue.examples[:show_examples]:
                print(f"         · {ex}")

    if result.verdict == "PASS":
        print("  没有发现明显问题，可以训练。")


def cmd_audit(args: argparse.Namespace) -> int:
    from . import audit as audit_mod
    from . import report as report_mod

    start = time.perf_counter()
    try:
        result = audit_mod.audit(
            args.path,
            hash_images=not args.no_hash,
            max_examples=max(1, args.examples),
            task=args.task,
            tiny_area=args.min_box_area,
            max_aspect=args.max_aspect,
            imbalance_ratio=args.imbalance_ratio,
        )
    except Exception as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 2
    result.elapsed = time.perf_counter() - start

    _print_audit(result, show_examples=args.examples)

    if args.html:
        path = report_mod.render(result, args.html, show_path=args.show_path)
        print(f"  HTML 报告：{path}")
    if args.json:
        path = report_mod.write_json(result, args.json)
        print(f"  JSON 结果：{path}")

    return _exit_code(result.verdict, args.fail_on)


def _exit_code(verdict: str, fail_on: str) -> int:
    """把结论映射成退出码：never 永不失败，warn 连 WARN 也卡，fail 只卡 FAIL。"""
    if fail_on == "never":
        return 0
    if verdict == "FAIL":
        return 1
    if verdict == "WARN" and fail_on == "warn":
        return 1
    return 0


def cmd_convert(args: argparse.Namespace) -> int:
    from . import converters

    src = Path(args.source).expanduser()
    fmt = args.format
    if fmt == "auto":
        fmt = converters.detect_format(src)
    if fmt == "unknown":
        print("[FAIL] 无法识别输入格式，请用 --format 显式指定 coco/voc/labelme", file=sys.stderr)
        return 2

    images = args.images
    if fmt == "coco" and not images:
        for candidate in (src.parent / "images", src.parent.parent / "images", src.parent):
            if candidate.exists():
                images = str(candidate)
                break

    try:
        if fmt == "coco":
            if not images:
                print("[FAIL] COCO 需要 --images 指定图片目录", file=sys.stderr)
                return 2
            res = converters.coco_to_yolo(src, images, args.out, mode=args.mode)
        elif fmt == "voc":
            res = converters.voc_to_yolo(src, args.out, mode=args.mode)
        else:
            res = converters.labelme_to_yolo(src, args.out, mode=args.mode)
    except Exception as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 2

    print(f"[ OK ] {fmt} → YOLO")
    print(f"       输出 {res.out}")
    print(f"       图片 {res.images} · 标注框 {res.boxes} · 类别 {res.class_count}（{', '.join(res.names[:8])}{'...' if res.class_count > 8 else ''}）")
    if res.skipped:
        print(f"       跳过 {len(res.skipped)} 项，前 5 条：")
        for line in res.skipped[:5]:
            print(f"         · {line}")
    return 0


def cmd_split(args: argparse.Namespace) -> int:
    from . import split as split_mod

    ratios = tuple(float(x) for x in args.ratios.split(","))
    if len(ratios) == 2:
        ratios = (ratios[0], ratios[1], 0.0)
    if len(ratios) != 3:
        print("[FAIL] --ratios 需要 2 或 3 个数字，例如 0.8,0.2 或 0.7,0.2,0.1", file=sys.stderr)
        return 2

    try:
        res = split_mod.split(
            args.path, args.out,
            ratios=ratios, seed=args.seed, mode=args.mode,
            group_by=args.group_by, prefix_pattern=args.pattern, stratify=args.stratify,
        )
    except Exception as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 2

    print(f"[ OK ] 已切分到 {res.out}")
    print(f"       分组 {res.groups} 个，其中被整体归组的重复图片 {res.duplicates_grouped} 张")
    for name, n in res.counts.items():
        print(f"       {name:<5} {n} 张")
    print()
    print(split_mod.distribution_table(res))
    print("\n  data.yaml 已生成，直接 `yolo train data=<上面目录>/data.yaml` 即可。")
    return 0


def cmd_seg2box(args: argparse.Namespace) -> int:
    from . import converters

    try:
        res = converters.yolo_seg_to_box(args.path, args.out, mode=args.mode)
    except Exception as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 2

    print(f"[ OK ] 多边形 → 外接框")
    print(f"       输出 {res.out}")
    print(f"       图片 {res.images} · 框 {res.boxes} · 类别 {len(res.names)}")
    print("       已生成 data.yaml；原有 train/val 目录结构保留。")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    from . import preview

    only = {k.strip() for k in args.only.split(",") if k.strip()} if args.only else None
    unknown = only - set(preview.SHORT) if only else set()
    if unknown:
        print(f"[FAIL] --only 不认识这些类型：{', '.join(sorted(unknown))}；"
              f"可选：{', '.join(sorted(preview.SHORT))}", file=sys.stderr)
        return 2

    try:
        res = preview.render(
            args.path, args.out,
            limit=max(1, args.limit), only=only, cols=max(1, args.cols), thumb=max(96, args.thumb),
        )
    except Exception as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 2

    print(f"[ OK ] 可疑标注预览：{res.sheets[0]}")
    print(f"       命中 {res.total_problem} 张，图上展示 {len(res.findings)} 张"
          f"{'（其余用 --limit 调大）' if res.total_problem > len(res.findings) else ''}")
    for finding in res.findings[:5]:
        print(f"       · {finding.image.name}  {' '.join(finding.kinds)}")
    if res.total_problem > len(res.findings):
        print(f"       还有 {res.total_problem - len(res.findings)} 张未展示")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    from . import demo

    path = demo.build(args.out, images=args.images, inject_issues=args.inject_issues)
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    print(f"[ OK ] 合成数据集已生成：{path}")
    print(f"       图片 {args.images} 张，共 {_fmt_size(total)}")
    if args.inject_issues:
        print("       已埋入典型错误，跑 `ydt audit` 可以看到告警长什么样")
    else:
        print("       干净数据，跑 `ydt audit` 应当是 PASS")
    return 0


def cmd_version(_: argparse.Namespace) -> int:
    print(f"ydt {__version__}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ydt",
        description="YOLO 数据集体检 / 格式转换 / 防泄漏切分",
    )
    parser.add_argument("-v", "--version", action="version", version=f"ydt {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="体检：缺标签、坏行、越界框、重复图、类别不平衡")
    p_audit.add_argument("path", help="数据集目录或 data.yaml")
    p_audit.add_argument("--html", help="输出 HTML 报告路径")
    p_audit.add_argument("--json", help="输出 JSON 结果路径")
    p_audit.add_argument("--no-hash", action="store_true", help="跳过重复图检测（大数据集提速）")
    p_audit.add_argument("--examples", type=int, default=0, help="每个问题展示几个具体样例")
    p_audit.add_argument("--task", default="detect", choices=["detect", "seg"],
                         help="任务类型：detect=检测（多边形报错），seg=分割（多边形正常、纯检测行提示）")
    p_audit.add_argument("--fail-on", default="fail", choices=["fail", "warn", "never"],
                         help="哪种结论让退出码为 1：fail（默认，仅 FAIL）/ warn（WARN 也失败）/ never（永不失败）")
    p_audit.add_argument("--min-box-area", type=float, default=0.001,
                         help="超小框阈值，占整图面积的比例，默认 0.001（千分之一）")
    p_audit.add_argument("--max-aspect", type=float, default=8.0,
                         help="极端长宽比阈值，默认 8（宽高比超过 8:1 提示）")
    p_audit.add_argument("--imbalance-ratio", type=float, default=5.0,
                         help="类别不平衡阈值，最多类/最少类的倍数，默认 5")
    p_audit.add_argument("--show-path", action="store_true",
                         help="报告里显示完整本地路径（默认只显示数据集名，方便分享截图）")
    p_audit.set_defaults(func=cmd_audit)

    p_convert = sub.add_parser("convert", help="COCO / VOC / LabelMe → YOLO")
    p_convert.add_argument("source", help="COCO json、VOC 根目录或 LabelMe 目录")
    p_convert.add_argument("-o", "--out", required=True, help="输出目录")
    p_convert.add_argument("--format", default="auto", choices=["auto", "coco", "voc", "labelme"])
    p_convert.add_argument("--images", help="COCO 的图片目录（不填则自动猜）")
    p_convert.add_argument("--link", dest="mode", action="store_const", const="link", default="copy",
                           help="用硬链接代替复制，省磁盘（同盘才生效）")
    p_convert.set_defaults(func=cmd_convert)

    p_split = sub.add_parser("split", help="按重复图分组切分 train/val/test")
    p_split.add_argument("path", help="数据集目录")
    p_split.add_argument("-o", "--out", required=True, help="输出目录")
    p_split.add_argument("--ratios", default="0.8,0.2", help="train,val[,test] 比例")
    p_split.add_argument("--seed", type=int, default=42)
    p_split.add_argument("--group-by", default="hash", choices=["hash", "stem", "none"],
                         help="分组依据：hash=近重复图，stem=同名，none=不分组")
    p_split.add_argument("--pattern", help="额外用正则从文件名提取组名（如视频抽帧 `frame_(\\d+)`）")
    p_split.add_argument("--no-stratify", dest="stratify", action="store_false", help="不做类别分层")
    p_split.add_argument("--link", dest="mode", action="store_const", const="link", default="copy")
    p_split.set_defaults(func=cmd_split)

    p_seg = sub.add_parser("seg2box", help="把 YOLO-seg 多边形标签转成检测外接框")
    p_seg.add_argument("path", help="数据集目录（data.yaml 或 images/ 均可）")
    p_seg.add_argument("-o", "--out", required=True, help="输出目录")
    p_seg.add_argument("--link", dest="mode", action="store_const", const="link", default="copy")
    p_seg.set_defaults(func=cmd_seg2box)

    p_ins = sub.add_parser("inspect", help="可疑标注可视化：把有问题的框画出来拼成缩略图")
    p_ins.add_argument("path", help="数据集目录或 data.yaml")
    p_ins.add_argument("-o", "--out", default="inspect-preview.png",
                       help="输出 PNG 路径，或交给目录（默认 inspect-preview.png）")
    p_ins.add_argument("--limit", type=int, default=16, help="最多展示几张图，默认 16")
    p_ins.add_argument("--cols", type=int, default=4, help="每行几张，默认 4")
    p_ins.add_argument("--thumb", type=int, default=320, help="单张缩略图边长，默认 320")
    p_ins.add_argument("--only", help="只画某几类问题，逗号分隔：oob,polygon,unknown,tiny,ratio,missing,empty,bad")
    p_ins.set_defaults(func=cmd_inspect)

    p_demo = sub.add_parser("demo", help="生成合成数据集用于演示")
    p_demo.add_argument("-o", "--out", default="demo-dataset", help="输出目录")
    p_demo.add_argument("--images", type=int, default=60)
    p_demo.add_argument("--inject-issues", action="store_true", help="故意埋错误，演示体检告警")
    p_demo.set_defaults(func=cmd_demo)

    sub.add_parser("version", help="打印版本").set_defaults(func=cmd_version)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

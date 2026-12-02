"""把审计结果渲染成单文件 HTML 报告（无外部依赖，直接双击打开）。"""

from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path

from .audit import AuditResult

_CSS = """
:root { --bg:#f7f8fa; --card:#ffffff; --ink:#1f2329; --muted:#646a73; --line:#e5e6eb;
        --ok:#00a870; --warn:#ff8800; --bad:#f53f3f; --accent:#0e5fd8; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink);
       font-family:-apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; }
.wrap { max-width:1080px; margin:0 auto; padding:32px 24px 56px; }
header { display:flex; align-items:flex-start; justify-content:space-between; gap:16px; margin-bottom:24px; }
h1 { font-size:24px; margin:0 0 8px; }
.sub { color:var(--muted); font-size:13px; word-break:break-all; }
.badge { padding:6px 14px; border-radius:999px; color:#fff; font-weight:600; font-size:14px; white-space:nowrap; }
.card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:20px 22px; margin-bottom:18px; }
.grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:14px; margin-bottom:18px; }
.kpi { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px 18px; }
.kpi .n { font-size:26px; font-weight:700; line-height:1.2; }
.kpi .t { color:var(--muted); font-size:12px; margin-top:4px; }
h2 { font-size:16px; margin:0 0 14px; }
.bar-row { display:grid; grid-template-columns:140px 1fr 90px; gap:10px; align-items:center; margin-bottom:9px; font-size:13px; }
.bar-track { background:#f0f1f4; border-radius:6px; height:14px; overflow:hidden; }
.bar-fill { height:100%; border-radius:6px; background:var(--accent); }
.bar-fill.warn { background:var(--warn); }
.issue { border-left:3px solid var(--line); padding:12px 0 12px 14px; margin-bottom:12px; }
.issue.error { border-color:var(--bad); }
.issue.warn { border-color:var(--warn); }
.issue .head { display:flex; gap:10px; align-items:baseline; }
.issue .tag { font-size:11px; font-weight:700; padding:2px 8px; border-radius:4px; color:#fff; }
.issue.error .tag { background:var(--bad); }
.issue.warn .tag { background:var(--warn); }
.issue .cnt { color:var(--muted); font-size:12px; }
.issue .advice { color:var(--muted); font-size:13px; margin-top:6px; line-height:1.7; }
.issue code { background:#f2f3f5; padding:1px 5px; border-radius:4px; font-size:12px; }
ul.ex { margin:8px 0 0; padding-left:18px; color:var(--muted); font-size:12px; }
table { width:100%; border-collapse:collapse; font-size:13px; }
th,td { text-align:left; padding:8px 10px; border-bottom:1px solid var(--line); }
th { color:var(--muted); font-weight:500; }
footer { color:var(--muted); font-size:12px; margin-top:24px; text-align:center; }
"""

_LEVEL_COLOR = {"PASS": "#00a870", "WARN": "#ff8800", "FAIL": "#f53f3f"}
_LEVEL_TEXT = {
    "PASS": "通过：没有发现会直接影响训练的问题",
    "WARN": "有隐患：能训练，但精度可能被拖累",
    "FAIL": "不可用：存在会让训练报错或数据错位的问题",
}


def render(result: AuditResult, out: str | Path, *, show_path: bool = False) -> Path:
    path = Path(out).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)

    verdict = result.verdict
    color = _LEVEL_COLOR[verdict]
    location = html.escape(str(result.root)) if show_path else html.escape(result.root.name)

    kpis = [
        (result.images, "图片"),
        (result.label_files, "标签文件"),
        (result.instances, "标注框"),
        (len(result.class_counts), "类别"),
        (len([i for i in result.issues if i.count]), "发现问题"),
    ]

    class_section = _render_classes(result)
    issue_section = _render_issues(result)
    size_section = _render_sizes(result)
    split_section = _render_splits(result)

    document = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>数据集体检报告 · {html.escape(result.root.name)}</title>
<style>{_CSS}</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>数据集体检报告</h1>
      <div class="sub">数据集 {location}<br>
      生成时间 {datetime.now().strftime("%Y-%m-%d %H:%M:%S")} · ydt audit</div>
    </div>
    <div class="badge" style="background:{color}">{verdict}</div>
  </header>

  <div class="grid">
    {''.join(f'<div class="kpi"><div class="n">{n}</div><div class="t">{html.escape(t)}</div></div>' for n, t in kpis)}
  </div>

  <div class="card">
    <h2>结论</h2>
    <p style="margin:0;line-height:1.8">{_LEVEL_TEXT[verdict]}</p>
    <p style="margin:10px 0 0;color:#646a73;font-size:13px">逐项明细见下方，按 error → warn 排序；每项都给了修改建议。</p>
  </div>

  {class_section}

  <div class="card">
    <h2>问题清单</h2>
    {issue_section or '<p style="margin:0;color:#00a870">没有发现问题。</p>'}
  </div>

  {size_section}
  {split_section}

  <footer>由 <strong>yolo-dataset-toolkit</strong> 生成 · 建议在训练前跑一次，改完标签再跑一次</footer>
</div>
</body>
</html>
"""

    path.write_text(document, encoding="utf-8")
    return path


def _render_classes(result: AuditResult) -> str:
    if not result.class_counts:
        return ""

    total = sum(result.class_counts.values()) or 1
    top = max(result.class_counts.values())

    rows = []
    for cls_id, count in sorted(result.class_counts.items(), key=lambda kv: -kv[1]):
        name = result.class_names.get(cls_id, f"class_{cls_id}")
        pct = count / total * 100
        width = count / top * 100
        rows.append(
            f'<div class="bar-row"><span>{html.escape(name)}</span>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{width:.1f}%"></div></div>'
            f'<span style="text-align:right">{count}（{pct:.1f}%）</span></div>'
        )

    return f'<div class="card"><h2>类别分布</h2>{"".join(rows)}</div>'


def _render_issues(result: AuditResult) -> str:
    blocks = []
    for issue in sorted(result.issues, key=lambda i: (i.level != "error", -i.count)):
        ex = ""
        if issue.examples:
            ex = "<ul class='ex'>" + "".join(f"<li>{html.escape(str(e))}</li>" for e in issue.examples) + "</ul>"
        blocks.append(
            f'<div class="issue {issue.level}">'
            f'<div class="head"><span class="tag">{"ERROR" if issue.level == "error" else "WARN"}</span>'
            f'<strong>{html.escape(issue.title)}</strong>'
            f'<span class="cnt">{issue.count} 处</span></div>'
            f'<div class="advice">{html.escape(issue.advice)}</div>{ex}</div>'
        )
    return "".join(blocks)


def _render_sizes(result: AuditResult) -> str:
    rows = [
        (f"{w} × {h}" if isinstance(w, int) else str(w), n)
        for (w, h), n in result.sizes.most_common(6)
    ]
    if not rows:
        return ""

    body = "".join(f"<tr><td>{html.escape(k)}</td><td>{n}</td></tr>" for k, n in rows)
    return (
        '<div class="card"><h2>图片尺寸分布（Top 6）</h2>'
        '<table><thead><tr><th>尺寸（宽 × 高）</th><th>图片数</th></tr></thead>'
        f"<tbody>{body}</tbody></table>"
        '<p style="margin:12px 0 0;color:#646a73;font-size:12px">'
        '尺寸差异过大时，确认训练时的 imgsz 与 letterbox 策略；不要盲目改成 640。</p></div>'
    )


def _render_splits(result: AuditResult) -> str:
    if not result.split_counts:
        return ""
    body = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{v}</td></tr>" for k, v in result.split_counts.items()
    )
    return (
        '<div class="card"><h2>数据划分</h2>'
        '<table><thead><tr><th>划分</th><th>图片数</th></tr></thead>'
        f"<tbody>{body}</tbody></table></div>"
    )


def write_json(result: AuditResult, out: str | Path) -> Path:
    path = Path(out).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return path

"""用 pytest 跑：pip install -e ".[dev]" && pytest -q"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from ydt import audit, converters, demo, preview, split


def _make_dataset(root: Path, n: int = 6, names=("cat", "dog")) -> Path:
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    for i in range(n):
        img = Image.new("RGB", (64, 48), (230, 232, 235))
        draw = ImageDraw.Draw(img)
        x0 = 4 + (i * 9) % 40
        y0 = 3 + (i * 7) % 30
        draw.rectangle([x0, y0, x0 + 12, y0 + 14], fill=(30 + i * 12, 140 - i * 8, 60 + i * 5))
        img.save(root / "images" / f"{i:03d}.jpg")
        (root / "labels" / f"{i:03d}.txt").write_text(
            f"{i % len(names)} 0.5 0.5 0.4 0.6\n", encoding="utf-8"
        )
    (root / "data.yaml").write_text(
        "path: .\ntrain: images\nval: images\nnames:\n"
        + "".join(f"  {k}: {v}\n" for k, v in enumerate(names)),
        encoding="utf-8",
    )
    return root


def test_audit_clean_dataset_passes(tmp_path: Path):
    root = _make_dataset(tmp_path / "clean")
    result = audit.audit(root)
    assert result.images == 6
    assert result.instances == 6
    assert result.verdict == "PASS", [i.title for i in result.issues]


def test_audit_detects_problems(tmp_path: Path):
    root = _make_dataset(tmp_path / "broken", n=4)
    (root / "labels" / "000.txt").unlink()                       # 缺标签
    (root / "labels" / "001.txt").write_text("", encoding="utf-8")  # 空标签
    (root / "labels" / "002.txt").write_text("0 0.5 0.5 0.9\n0 1.2 0.5 0.2 0.2\n", encoding="utf-8")
    Image.new("RGB", (64, 48), (1, 2, 3)).save(root / "images" / "999.jpg")  # 孤立标签

    result = audit.audit(root)
    kinds = {i.kind for i in result.issues if i.count}
    assert "missing_label" in kinds
    assert "empty_label" in kinds
    assert "bad_line" in kinds
    assert "out_of_bounds" in kinds
    assert result.verdict == "FAIL"


def test_audit_finds_duplicates(tmp_path: Path):
    root = _make_dataset(tmp_path / "dup", n=3)
    Image.open(root / "images" / "000.jpg").save(root / "images" / "copy.jpg")
    (root / "labels" / "copy.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")

    result = audit.audit(root)
    assert result.duplicate_groups >= 1
    assert result.duplicate_images >= 1


def test_html_report(tmp_path: Path):
    from ydt import report

    root = _make_dataset(tmp_path / "ds")
    result = audit.audit(root)
    path = report.render(result, tmp_path / "r.html")
    text = path.read_text(encoding="utf-8")
    assert "数据集体检报告" in text
    assert "PASS" in text
    # 默认不把本地绝对路径写进报告，方便直接分享截图
    assert str(tmp_path) not in text


def test_report_can_show_full_path(tmp_path: Path):
    from ydt import report

    root = _make_dataset(tmp_path / "ds2")
    result = audit.audit(root)
    text = report.render(result, tmp_path / "r2.html", show_path=True).read_text(encoding="utf-8")
    assert str(root) in text


def test_coco_roundtrip(tmp_path: Path):
    root = _make_dataset(tmp_path / "src", n=3, names=("cat",))
    payload = {
        "images": [
            {"id": i, "file_name": f"{i:03d}.jpg", "width": 64, "height": 48} for i in range(3)
        ],
        "annotations": [
            {"id": 10 + i, "image_id": i, "category_id": 1, "bbox": [20, 15, 12, 18]} for i in range(3)
        ],
        "categories": [{"id": 1, "name": "cat"}],
    }
    ann = tmp_path / "instances.json"
    ann.write_text(json.dumps(payload), encoding="utf-8")

    res = converters.coco_to_yolo(ann, root / "images", tmp_path / "coco")
    assert res.images == 3
    assert res.boxes == 3
    assert res.names == ["cat"]

    txt = (tmp_path / "coco" / "labels" / "000.txt").read_text().split()
    assert txt[0] == "0"
    assert abs(float(txt[1]) - 26 / 64) < 0.01

    out = audit.audit(tmp_path / "coco")
    assert not [i for i in out.issues if i.kind == "out_of_bounds"]


def test_voc_conversion(tmp_path: Path):
    root = _make_dataset(tmp_path / "voc", n=2, names=("dog",))
    voc = tmp_path / "VOC"
    (voc / "Annotations").mkdir(parents=True)
    (voc / "JPEGImages").mkdir()
    for i in range(2):
        Image.open(root / "images" / f"{i:03d}.jpg").save(voc / "JPEGImages" / f"{i:03d}.jpg")
        (voc / "Annotations" / f"{i:03d}.xml").write_text(
            f"""<annotation><filename>{i:03d}.jpg</filename>
            <size><width>64</width><height>48</height></size>
            <object><name>dog</name><bndbox>
            <xmin>20</xmin><ymin>15</ymin><xmax>32</xmax><ymax>33</ymax>
            </bndbox></object></annotation>""",
            encoding="utf-8",
        )

    res = converters.voc_to_yolo(voc, tmp_path / "voc-out")
    assert res.images == 2 and res.boxes == 2
    assert (tmp_path / "voc-out" / "labels" / "000.txt").exists()


def test_split_groups_duplicates(tmp_path: Path):
    root = _make_dataset(tmp_path / "splitme", n=8)
    Image.open(root / "images" / "000.jpg").save(root / "images" / "000_dup.jpg")
    (root / "labels" / "000_dup.txt").write_text("0 0.5 0.5 0.4 0.6\n", encoding="utf-8")

    res = split.split(root, tmp_path / "out", ratios=(0.75, 0.25, 0), seed=1)
    assert sum(res.counts.values()) == 9
    assert set(res.counts) <= {"train", "val"}

    train_names = {p.name for p in (tmp_path / "out" / "train" / "images").iterdir()}
    val_names = {p.name for p in (tmp_path / "out" / "val" / "images").iterdir()}
    assert not ({"000.jpg", "000_dup.jpg"} & train_names) or not ({"000.jpg", "000_dup.jpg"} & val_names)


def test_polygon_labels_flagged_and_converted(tmp_path: Path):
    root = _make_dataset(tmp_path / "seg", n=2, names=("berry",))
    (root / "labels" / "000.txt").write_text(
        "0 0.2 0.2 0.8 0.2 0.8 0.8 0.2 0.8\n", encoding="utf-8"
    )

    result = audit.audit(root)
    kinds = {i.kind for i in result.issues if i.count}
    assert "polygon" in kinds
    assert result.polygon_lines == 1
    assert "out_of_bounds" not in kinds

    res = converters.yolo_seg_to_box(root, tmp_path / "seg-box", mode="copy")
    assert res.images == 2 and res.boxes == 2

    cols = (tmp_path / "seg-box" / "labels" / "000.txt").read_text().split()
    assert len(cols) == 5
    assert abs(float(cols[3]) - 0.6) < 0.01

    after = audit.audit(tmp_path / "seg-box")
    assert after.polygon_lines == 0
    assert after.verdict == "PASS"


def test_demo_dataset_has_issues(tmp_path: Path):
    path = demo.build(tmp_path / "demo", images=10, inject_issues=True)
    result = audit.audit(path)
    assert result.verdict != "PASS"


@pytest.mark.parametrize("group_by", ["hash", "stem", "none"])
def test_split_group_modes(tmp_path: Path, group_by: str):
    root = _make_dataset(tmp_path / f"g_{group_by}", n=4)
    res = split.split(root, tmp_path / f"o_{group_by}", ratios=(0.5, 0.5, 0), group_by=group_by)
    assert sum(res.counts.values()) == 4


def _make_split_dataset(root: Path, duplicate: bool = True) -> Path:
    """train/ 和 val/ 各自一份目录；duplicate=True 时 val 里放同一张图。"""
    for part in ("train", "val"):
        (root / part / "images").mkdir(parents=True)
        (root / part / "labels").mkdir()
    img = Image.new("RGB", (64, 48), (220, 220, 220))
    ImageDraw.Draw(img).rectangle([10, 8, 30, 28], fill=(200, 40, 40))
    img.save(root / "train" / "images" / "000.jpg")
    if duplicate:
        img.save(root / "val" / "images" / "000.jpg")
    for part in ("train", "val"):
        if part == "val" and not duplicate:
            continue
        (root / part / "labels" / "000.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
    (root / "data.yaml").write_text(
        "path: .\ntrain: train/images\nval: val/images\nnc: 1\nnames:\n  0: cat\n",
        encoding="utf-8",
    )
    return root


def test_audit_detects_cross_split_leak(tmp_path: Path):
    root = _make_split_dataset(tmp_path / "leak")
    result = audit.audit(root)
    kinds = {i.kind for i in result.issues if i.count}
    assert "leakage" in kinds
    assert result.cross_split_leaks >= 2
    assert result.verdict == "FAIL"


def test_audit_no_leak_when_splits_are_clean(tmp_path: Path):
    root = _make_split_dataset(tmp_path / "clean-split", duplicate=False)
    Image.new("RGB", (64, 48), (10, 200, 10)).save(root / "val" / "images" / "001.jpg")
    (root / "val" / "labels" / "001.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
    result = audit.audit(root)
    assert result.cross_split_leaks == 0
    assert "leakage" not in {i.kind for i in result.issues if i.count}


def test_seg_task_treats_polygons_as_normal(tmp_path: Path):
    root = _make_dataset(tmp_path / "segmode", n=2, names=("berry",))
    for i in range(2):
        (root / "labels" / f"{i:03d}.txt").write_text(
            "0 0.2 0.2 0.8 0.2 0.8 0.8 0.2 0.8\n", encoding="utf-8"
        )

    detect = audit.audit(root)
    assert any(i.kind == "polygon" and i.count for i in detect.issues)

    seg = audit.audit(root, task="seg")
    assert seg.polygon_lines == 2
    assert not [i for i in seg.issues if i.kind == "polygon" and i.count]
    assert seg.verdict == "PASS"


def test_seg_task_flags_detection_rows(tmp_path: Path):
    root = _make_dataset(tmp_path / "segmix", n=2, names=("berry",))
    result = audit.audit(root, task="seg")
    assert result.detect_rows == 2
    assert any(i.kind == "detect_row" and i.count for i in result.issues)


def test_audit_flags_nc_mismatch(tmp_path: Path):
    root = _make_dataset(tmp_path / "nc", n=2, names=("cat", "dog"))
    yaml_text = (root / "data.yaml").read_text(encoding="utf-8").replace("names:", "nc: 3\nnames:")
    (root / "data.yaml").write_text(yaml_text, encoding="utf-8")

    result = audit.audit(root)
    assert result.nc_mismatch == 1
    assert any(i.kind == "nc_mismatch" and i.count for i in result.issues)
    assert result.verdict == "FAIL"


def test_thresholds_are_adjustable(tmp_path: Path):
    root = _make_dataset(tmp_path / "tiny", n=2, names=("big",))
    for i in range(2):
        (root / "labels" / f"{i:03d}.txt").write_text("0 0.5 0.5 0.05 0.08\n", encoding="utf-8")

    assert audit.audit(root).tiny_boxes == 0
    assert audit.audit(root, tiny_area=0.01).tiny_boxes == 2


def test_fail_on_controls_exit_code(tmp_path: Path):
    from ydt import cli

    warn_root = _make_dataset(tmp_path / "warn", n=3)
    (warn_root / "labels" / "000.txt").unlink()
    assert audit.audit(warn_root).verdict == "WARN"
    assert cli.main(["audit", str(warn_root)]) == 0
    assert cli.main(["audit", str(warn_root), "--fail-on", "warn"]) == 1
    assert cli.main(["audit", str(warn_root), "--fail-on", "never"]) == 0

    fail_root = _make_dataset(tmp_path / "fail", n=3)
    (fail_root / "labels" / "000.txt").write_text("0 1.2 0.5 0.2 0.2\n", encoding="utf-8")
    assert audit.audit(fail_root).verdict == "FAIL"
    assert cli.main(["audit", str(fail_root)]) == 1
    assert cli.main(["audit", str(fail_root), "--fail-on", "never"]) == 0


def test_preview_draws_suspicious_boxes(tmp_path: Path):
    root = _make_dataset(tmp_path / "preview", n=4, names=("cat",))
    (root / "labels" / "000.txt").write_text("0 0.5 0.5 0.02 0.02\n", encoding="utf-8")   # 超小框
    (root / "labels" / "001.txt").write_text("0 1.2 0.5 0.2 0.2\n", encoding="utf-8")     # 越界
    (root / "labels" / "002.txt").unlink()                                                # 缺标签

    res = preview.render(root, tmp_path / "preview.png")
    assert res.sheets and res.sheets[0].exists()
    assert res.total_problem >= 3
    assert len(res.findings) >= 3
    kinds = {k for f in res.findings for k in f.kinds}
    assert {"tiny", "oob", "missing"} <= kinds

    with Image.open(res.sheets[0]) as im:
        assert im.width > 300 and im.height > 200


def test_preview_only_filter(tmp_path: Path):
    root = _make_dataset(tmp_path / "only", n=3, names=("cat",))
    (root / "labels" / "000.txt").write_text("0 0.5 0.5 0.02 0.02\n", encoding="utf-8")
    (root / "labels" / "001.txt").unlink()

    res = preview.render(root, tmp_path / "only.png", only={"missing"})
    assert {k for f in res.findings for k in f.kinds} == {"missing"}


def test_preview_clean_dataset_makes_empty_sheet(tmp_path: Path):
    from ydt import cli

    root = _make_dataset(tmp_path / "cleanprev", n=3, names=("cat",))
    res = preview.render(root, tmp_path / "clean.png")
    assert res.total_problem == 0
    assert res.sheets[0].exists()
    assert cli.main(["inspect", str(root), "-o", str(tmp_path / "cli.png")]) == 0
    assert (tmp_path / "cli.png").exists()


def test_preview_rejects_unknown_only(tmp_path: Path):
    from ydt import cli

    root = _make_dataset(tmp_path / "badonly", n=2, names=("cat",))
    assert cli.main(["inspect", str(root), "-o", str(tmp_path / "x.png"), "--only", "nope"]) == 2


def test_converter_rejects_path_traversal_in_coco_filename(tmp_path: Path):
    ann = tmp_path / "bad.json"
    ann.write_text(json.dumps({
        "images": [{"id": 1, "file_name": "../escape.jpg", "width": 10, "height": 10}],
        "annotations": [],
        "categories": [],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="不安全"):
        converters.coco_to_yolo(ann, tmp_path, tmp_path / "out")


def test_converter_rejects_absolute_labelme_image_path(tmp_path: Path):
    root = tmp_path / "labelme"
    root.mkdir()
    (root / "sample.json").write_text(json.dumps({
        "imagePath": str(tmp_path / "outside.jpg"),
        "imageWidth": 10,
        "imageHeight": 10,
        "shapes": [{"label": "cat", "shape_type": "rectangle",
                    "points": [[1, 1], [8, 8]]}],
    }), encoding="utf-8")
    (tmp_path / "outside.jpg").write_bytes(b"not actually opened")
    result = converters.labelme_to_yolo(root, tmp_path / "out")
    assert result.images == 0
    assert any("不安全" in item for item in result.skipped)

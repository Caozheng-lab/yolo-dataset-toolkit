# yolo-dataset-toolkit

[![tests](https://github.com/Caozheng-lab/yolo-dataset-toolkit/actions/workflows/test.yml/badge.svg)](https://github.com/Caozheng-lab/yolo-dataset-toolkit/actions/workflows/test.yml)
[![pypi](https://img.shields.io/pypi/v/yolo-dataset-toolkit.svg)](https://pypi.org/project/yolo-dataset-toolkit/)
[![python](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![deps](https://img.shields.io/badge/deps-Pillow%20%2B%20PyYAML-lightgrey)](pyproject.toml)

**Know what is wrong with your YOLO dataset in 30 seconds, before you train.**

The most expensive part of YOLO training is not the GPU — it is discovering after 12 hours of training that the same image sits in both `train` and `val`.
`ydt` surfaces these problems up front: `audit` for a health check, `convert` for format conversion, `split` for leakage-free splitting, `inspect` for drawing the suspicious boxes.

No `ultralytics` dependency, no model downloads, everything runs locally and inside CI.

![demo](https://raw.githubusercontent.com/Caozheng-lab/yolo-dataset-toolkit/main/docs/demo.gif)

---

## What it checks

| Check | What happens if you skip it |
| --- | --- |
| **Same image across train / val (leakage)** | Inflated val mAP, collapses in production (reported as `FAIL`, not just a warning) |
| Images without label files | Trained as pure background negatives; the model learns to stay silent |
| Malformed label rows | Silently dropped at training time — you never notice the missing boxes |
| Polygon (YOLO-seg) labels used for detection | Mis-parsed, boxes land somewhere unrelated (`--task seg` turns this off) |
| Out-of-range boxes / zero width or height | Training crashes, or learns the wrong location |
| Severe class imbalance / class with zero instances | Rare-class mAP never recovers, with no visible cause |
| Tiny boxes / extreme aspect ratios | Weak learning signal; thresholds adjustable via `--min-box-area` / `--max-aspect` |
| Label files without matching images | Broken directory layout, or images deleted without labels |
| Class id outside `names` | Training crashes or classes shift by one |
| `nc` disagreeing with `names` | Class table silently misaligned |

Three verdicts: `PASS` / `WARN` (trains, but drags accuracy) / `FAIL` (crashes or misaligned data).

![audit report](https://raw.githubusercontent.com/Caozheng-lab/yolo-dataset-toolkit/main/docs/report-demo.png)

---

## Install

```bash
pip install yolo-dataset-toolkit
```

Only `Pillow` and `PyYAML`.

From source:

```bash
git clone https://github.com/Caozheng-lab/yolo-dataset-toolkit.git
cd yolo-dataset-toolkit
pip install -e ".[dev]"
```

## Quick start (no real dataset needed)

```bash
ydt demo -o demo-dataset --inject-issues   # 60 synthetic images with 5 typical errors baked in
ydt audit demo-dataset --examples 3
```

```text
[FAIL] demo-dataset
       images 61 · labels 60 · boxes 240 · classes 3 · 0.4s
  [ERR ] unparsable label rows —— 1
         These rows are not `class x y w h`; training drops them silently.
  [ERR ] boxes outside the image —— 1
  [WARN] images without label files —— 1
  [WARN] label files with no valid boxes —— 1
  [WARN] duplicate images —— 1
```

`--html report.html` produces a single-file HTML report (the screenshot above). By default the report shows only the dataset folder name, not absolute paths, so it is safe to paste into a group chat; add `--show-path` when you need the real paths.

---

## The five commands

### 1. `ydt audit` — health check

```bash
ydt audit datasets/fruit                       # folder or data.yaml
ydt audit datasets/fruit --html report.html    # visual report
ydt audit datasets/fruit --json out.json       # machine readable, for scripts / dashboards
ydt audit datasets/fruit --examples 5          # show 5 concrete files per issue
ydt audit datasets/fruit --task seg            # segmentation: polygons are fine, 5-column rows are flagged
ydt audit datasets/fruit --fail-on warn        # treat WARN as failure in CI
```

All thresholds are adjustable, no code changes:

```bash
ydt audit datasets/remote-sensing \
  --min-box-area 0.0005 \    # default 0.001
  --max-aspect 12 \          # default 8
  --imbalance-ratio 10       # default 5
```

Two layouts are supported:

```text
standard YOLO:              bare folder:
datasets/fruit/            datasets/fruit/
├── data.yaml              ├── images/
├── images/{train,val}/    └── labels/
└── labels/{train,val}/
```

**Exit code** decides whether it can gate CI:

| `--fail-on` | FAIL | WARN | PASS |
| --- | --- | --- | --- |
| `fail` (default) | 1 | 0 | 0 |
| `warn` | 1 | 1 | 0 |
| `never` | 0 | 0 | 0 |

Path / argument errors always return 2.

```yaml
# .github/workflows/dataset-check.yml
- run: pip install yolo-dataset-toolkit
- run: ydt audit datasets/fruit --fail-on warn --no-hash
```

### 2. `ydt convert` — COCO / VOC / LabelMe → YOLO

```bash
# COCO
ydt convert annotations/instances_train2017.json --images images/train -o out

# Pascal VOC (needs Annotations/ and JPEGImages/)
ydt convert datasets/VOC2012 -o out

# LabelMe
ydt convert labelme_raw -o out
```

Output is a uniform `images/` + `labels/` + `data.yaml`. Images are copied by default; `--link` hardlinks them instead (same volume only). File names coming from annotations are validated, so `../escape.jpg` and absolute paths are rejected instead of silently written.

### 3. `ydt seg2box` — polygon labels to detection boxes

Datasets exported as "segmentation" from Roboflow carry `class x1 y1 x2 y2 ...` rows. Feeding them to a detection task mis-parses every line. This rewrites labels as bounding boxes and keeps the directory layout and `data.yaml`:

```bash
ydt seg2box datasets/strawberry -o datasets/strawberry-box
```

### 4. `ydt split` — leakage-free splitting

```bash
ydt split datasets/fruit -o datasets/fruit-split --ratios 0.8,0.2 --seed 42
```

The usual trap: adjacent frames of one video, or augmented copies of one photo, end up on both sides of the split, and val accuracy jumps by double digits.

How `ydt split` avoids it:

1. perceptual hashing groups near-duplicate images into one **group**;
2. groups are assigned as a whole — a group never straddles splits;
3. greedy assignment keeps per-class ratios close to the target;
4. video frames can be grouped with `--pattern "frame_(\d+)"`.

It prints a class distribution table:

```text
[ OK ] split written to datasets/fruit-split
       groups 40, duplicate images kept together 1

| class  | train | val |
| ------ | ----- | --- |
| apple  | 50    | 14  |
| leaf   | 28    | 5   |
| orange | 52    | 11  |
```

### 5. `ydt inspect` — draw the suspicious boxes

`audit` says "472 tiny boxes". `inspect` says "in these 12 images".
Problem images are laid out as a thumbnail grid: flagged boxes in red / orange, normal boxes in grey — enough to tell an annotator error from a genuinely small object.

```bash
ydt inspect datasets/strawberry -o inspect.png --limit 16
ydt inspect datasets/strawberry --only tiny,oob      # only certain issue types
ydt inspect datasets/strawberry --cols 3 --thumb 480 # zoom in
```

![suspicious boxes](https://raw.githubusercontent.com/Caozheng-lab/yolo-dataset-toolkit/main/docs/inspect-demo.png)

`--only` accepts `oob,polygon,unknown,tiny,ratio,missing,empty,bad`. Output is a single PNG — paste it into an issue or send it to whoever labelled the data.

---

## Real-world run: 566-image strawberry ripeness dataset

```text
[FAIL] datasets/strawberry
       images 566 · labels 566 · boxes 1734 · classes 3 · 2.1s
  [ERR ] labels are polygons (segmentation), not detection boxes —— 1734
  [WARN] tiny boxes —— 472
  [WARN] extreme aspect ratios —— 2
  [WARN] duplicate images —— 1
```

The data was exported from Roboflow as segmentation but was about to be trained for detection: all 1734 instances were polygons.
Detection training either errors on these or parses the first five numbers into completely wrong boxes — loss looks fine, predictions are garbage.
After `ydt seg2box` the re-check left only two `WARN`s. If you actually want segmentation, run `ydt audit --task seg` and polygons are treated as normal labels.

> 566 images take about 2 seconds (0.6 s with `--no-hash`); thousands of images are fine.

---

## As a library

```python
from ydt import audit, split, coco_to_yolo, preview

result = audit.audit("datasets/fruit")
print(result.verdict, result.instances, len(result.class_counts))
print(result.cross_split_leaks)

for issue in result.issues:
    print(issue.level, issue.title, issue.count)

res = coco_to_yolo("instances.json", "images/train", "out")
print(res.images, res.boxes, res.names)

preview.render("datasets/fruit", "preview.png")   # thumbnail grid of suspicious boxes
```

## Tests

```bash
pip install -e ".[dev]"
pytest -q      # 26 cases, all built from synthetic data in temp dirs, no dataset download
```

## Design choices

- **No training code**: this is the data side only, decoupled from ultralytics / YOLOv8 so version bumps cannot break each other.
- **No labelling GUI**: that is labelImg / Label Studio territory; this does batch processing and QA.
- **Perceptual hashing, not file md5**: re-encoded or slightly resized copies of one image are still caught. Cost is ~0.1 s per 40 images; use `--no-hash` on very large sets.
- **Cross-split leakage is a separate error**: duplicates inside one split are only redundant (warning), but the same image on both sides invalidates the evaluation and must block the build.
- **Thresholds are configurable, not hard-coded**: small-object, elongated, and long-tailed datasets have very different reasonable ranges; the defaults are just common cases.

## How it differs from the built-in ultralytics check

ultralytics' `check_det_dataset` is part of the training entry point: it validates the paths in `data.yaml`, scans labels into a `.npy` cache to speed up later epochs, warns about corrupt images and malformed rows, and counts classes and instances. It guarantees "this data can be trained on".

`ydt` covers the other half: **is this data worth training on, and is the evaluation trustworthy?**

| Check | ultralytics at train time | ydt |
| --- | --- | --- |
| `data.yaml` paths / file existence | ✅ blocks with an error | ✅ |
| Label cache for faster epochs | ✅ writes `.npy` | ❌ never touches training artifacts |
| Corrupt images / malformed rows | ✅ skips with a warning | ✅ reports the exact line |
| `nc` vs `names` consistency | may error while reading | ✅ dedicated error with a fix |
| Near-duplicate images | ❌ | ✅ perceptual-hash groups |
| Same image across train / val | ❌ does not look at splits | ✅ separate **error** |
| Class imbalance | counts only | ✅ configurable warning |
| Tiny boxes / extreme ratios | ❌ | ✅ configurable |
| Visual inspection of suspicious boxes | ❌ | ✅ `ydt inspect` |
| COCO / VOC / LabelMe → YOLO | ❌ (reads its own layout) | ✅ with filename safety checks |
| Leakage-free splitting | ❌ | ✅ groups duplicates and video frames |

They are complementary: the built-in check is enough for your own clean dataset; run `ydt audit` when you **inherit someone else's data, reproduce a paper, or suspect an inflated val score**.

## Roadmap

- [ ] Pre-labelling with YOLO-World / a detector, so humans only correct boxes (optional dependency)
- [x] `ydt inspect`: draw suspicious boxes into a thumbnail grid (v0.3.1)
- [ ] `ydt merge`: merge and deduplicate multiple labelling batches
- [ ] DOTA-oriented rotated-box format checks

## License

MIT © 2026 Caozheng-lab

# yolo-dataset-toolkit

[![tests](https://github.com/Caozheng-lab/yolo-dataset-toolkit/actions/workflows/test.yml/badge.svg)](https://github.com/Caozheng-lab/yolo-dataset-toolkit/actions/workflows/test.yml)
[![python](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![deps](https://img.shields.io/badge/deps-Pillow%20%2B%20PyYAML-lightgrey)](pyproject.toml)

**训练之前，先花 30 秒知道你的数据集哪里坏了。**

YOLO 训练最贵的成本不是 GPU，是“训完 12 小时才发现 val 集里混着 train 的同一张图”。
`ydt` 用三条命令把这类问题提前暴露：`audit` 体检、`convert` 转格式、`split` 防泄漏切分。

不依赖 `ultralytics`，不下载模型，纯本地跑，CI 里也能跑。

---

## 它到底查什么

| 检查项 | 不查会怎样 |
| --- | --- |
| 图片有、标签没有 | 被当成纯背景负样本训练，模型学成“看到目标就闭嘴” |
| 标签里的坏行（列数不对、非数字） | 训练时**静默丢弃**，你完全不知道少了框 |
| 标签是多边形（YOLO-seg）却拿去训检测 | 解析错位，框套到完全不相干的位置 |
| 框越界 / 宽高为 0 | 训练报错，或坐标错位学到错误位置 |
| 同一张图同时出现在 train 和 val | val mAP 虚高，上线即崩 |
| 类别严重不平衡 / 某类 0 实例 | 稀有类 mAP 永远上不去，却查不出原因 |
| 超小框 / 极端长宽比 | 学习信号太弱，等于白标 |
| `labels/` 里有 txt 没图片 | 目录结构错位，或删图没删标签 |
| 类别 id 超出 `names` 范围 | 训练直接报错或类别错位 |

体检输出三档结论：`PASS` / `WARN`（能训但会拖精度）/ `FAIL`（会报错或数据错位）。

![体检报告](docs/report-demo.png)

---

## 安装

```bash
git clone https://github.com/Caozheng-lab/yolo-dataset-toolkit.git
cd yolo-dataset-toolkit
pip install -e ".[dev]"
```

只依赖 `Pillow` 和 `PyYAML`。

## 快速开始（不需要真实数据集）

```bash
ydt demo -o demo-dataset --inject-issues   # 生成 40 张合成图，故意埋 5 个典型错误
ydt audit demo-dataset --examples 3
```

```text
[FAIL] demo-dataset
       图片 41 · 标签 40 · 标注框 160 · 类别 3 · 用时 0.1s
  [ERR ] 标签文件里有无法解析的行 —— 1 处
         这些行不是 `类别 x y w h` 五列格式，训练时会被静默丢弃，务必修正。
  [ERR ] 标注框超出图像边界 —— 1 处
  [WARN] 图片没有对应标签文件 —— 1 处
  [WARN] 标签文件存在但没有任何有效框 —— 1 处
  [WARN] 存在重复图片 —— 1 处
```

加 `--html report.html` 出一份单文件 HTML 报告（就是上面那张图），发给同组同学看比贴终端输出清楚。
报告默认只写数据集名、不写本地绝对路径，截图可以直接发群；需要原始路径时加 `--show-path`。

---

## 三个命令

### 1. `ydt audit` —— 体检

```bash
ydt audit datasets/fruit                      # 目录或 data.yaml 都行
ydt audit datasets/fruit --html report.html   # 可视化报告
ydt audit datasets/fruit --json out.json      # 机器可读，接脚本/看板
ydt audit datasets/fruit --examples 5         # 每类问题列 5 个具体文件
```

支持两种目录形态：

```text
标准 YOLO：                裸目录：
datasets/fruit/            datasets/fruit/
├── data.yaml              ├── images/
├── images/{train,val}/    └── labels/
└── labels/{train,val}/
```

**退出码**：`PASS/WARN` → 0，`FAIL` → 1。可以直接卡在 CI 里：

```yaml
# .github/workflows/dataset-check.yml
- run: pip install yolo-dataset-toolkit
- run: ydt audit datasets/fruit --no-hash
```

### 2. `ydt convert` —— COCO / VOC / LabelMe → YOLO

```bash
# COCO
ydt convert annotations/instances_train2017.json --images images/train -o out

# Pascal VOC（目录里要有 Annotations/ 和 JPEGImages/）
ydt convert datasets/VOC2012 -o out

# LabelMe
ydt convert labelme_raw -o out
```

输出统一的 `images/` + `labels/` + `data.yaml`。默认复制图片，加 `--link` 用硬链接省磁盘（同盘生效）。

### 3. `ydt seg2box` —— 多边形标签转检测框

Roboflow 上勾成“分割”导出的数据集，标签是多边形：`class x1 y1 x2 y2 ...`。直接拿去训检测会解析错位。这条命令按外接框重写标签，目录结构和 `data.yaml` 保留：

```bash
ydt seg2box datasets/strawberry -o datasets/strawberry-box
```

### 4. `ydt split` —— 防泄漏切分
```bash
ydt split datasets/fruit -o datasets/fruit-split --ratios 0.8,0.2 --seed 42
```

普通 `train_test_split` 的坑：同一个视频抽的相邻帧、同一张图的不同增强版本，会被随机分到 train 和 val 两侧，val 精度直接虚高十几个点。

`ydt split` 的做法：

1. 用 64 位感知哈希把近重复图片归为**一组**；
2. 以组为单位整体分配，同一组绝不跨 split；
3. 按类别分布贪心分配，尽量让各 split 的类别比例贴近目标；
4. 视频抽帧可以加 `--pattern "frame_(\d+)"` 按源视频分组。

输出会直接打印类别分布对照表：

```text
[ OK ] 已切分到 datasets/fruit-split
       分组 40 个，其中被整体归组的重复图片 1 张

| 类别   | train | val |
| ------ | ----- | --- |
| apple  | 50    | 14  |
| leaf   | 28    | 5   |
| orange | 52    | 11  |
```

---

## 实战：在 566 张草莓成熟度数据集上跑出来的结果

```text
[FAIL] datasets/strawberry
       图片 566 · 标签 566 · 标注框 1734 · 类别 3 · 用时 2.1s
  [ERR ] 标签是多边形（分割格式），不是检测框 —— 1734 处
  [WARN] 存在超小标注框 —— 472 处
  [WARN] 存在极端长宽比的框 —— 2 处
  [WARN] 存在重复图片 —— 1 处
```

数据是从 Roboflow 按“分割”导出、却准备按检测任务训练的：1734 个实例全是多边形。
这种标签在检测训练里要么报错、要么按前 5 个数解析成完全错误的框，人眼看着 loss 正常，训出来框全是歪的。
`ydt seg2box` 转完后复检只剩两条 `WARN`，可以开始训练。

> 体检 566 张图耗时 2 秒左右（关掉哈希约 0.6 秒），批量几千张完全够用。

---

## 作为库用

```python
from ydt import audit, split, coco_to_yolo

result = audit.audit("datasets/fruit")
print(result.verdict, result.instances, len(result.class_counts))

for issue in result.issues:
    print(issue.level, issue.title, issue.count)

res = coco_to_yolo("instances.json", "images/train", "out")
print(res.images, res.boxes, res.names)
```

## 测试

```bash
pip install -e ".[dev]"
pytest -q      # 15 个用例，全部用临时目录合成数据，不需要下载数据集
```

## 设计取舍

- **不做训练**：只做数据侧，和 ultralytics / YOLOv8 解耦，版本升级不会互相拖累。
- **不做可视化标注界面**：那是 labelImg / Label Studio 的活，这里只做“批处理与体检”。
- **感知哈希而非文件 md5**：重新编码、轻微缩放过的同一张图也能抓到；代价是 40 张图约 0.1 秒，上万张可加 `--no-hash`。

## Roadmap

- [ ] 预标注：用 `ultralytics` 的 YOLO-World / 检测模型生成候选框，人工只做修正（依赖保持可选）
- [ ] `ydt inspect`：把可疑框画到图上，输出缩略图网格，肉眼抽检
- [ ] `ydt merge`：多批标注合并去重
- [ ] 支持 DOTA 旋转框的格式检查

## License

MIT © 2026 Caozheng-lab

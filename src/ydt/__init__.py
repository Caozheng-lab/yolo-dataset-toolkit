"""ydt —— YOLO 数据集工具链（体检 / 转换 / 切分）。

    from ydt import audit, split

    result = audit.audit("datasets/fruit")
    print(result.verdict, result.instances)
"""

__version__ = "0.3.1"

from . import audit, converters, dataset, preview, split  # noqa: E402,F401
from .converters import coco_to_yolo, labelme_to_yolo, voc_to_yolo, yolo_seg_to_box  # noqa: E402,F401

__all__ = [
    "__version__",
    "audit",
    "converters",
    "dataset",
    "preview",
    "split",
    "coco_to_yolo",
    "voc_to_yolo",
    "labelme_to_yolo",
    "yolo_seg_to_box",
]

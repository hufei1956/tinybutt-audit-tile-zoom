import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


FOLDS_DIR = Path("output")
FOLDS = [1, 2, 3, 4, 5]

SOURCE_IMAGES_DIR = Path("small_object") / "images"

DEST_ROOT = Path("datasets") / "cigarette"
DATASET_NAME_PREFIX = "cigarette_f"


@dataclass(frozen=True)
class CocoImage:
    id: int
    file_name: str
    width: int
    height: int


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
        return
    except OSError:
        shutil.copy2(src, dst)


def _categories_mapping(coco: Dict[str, Any]) -> Tuple[Dict[int, int], Dict[int, str]]:
    categories = coco.get("categories", [])
    if not isinstance(categories, list) or not categories:
        raise ValueError("COCO categories 为空。")

    parsed: List[Tuple[int, str]] = []
    for c in categories:
        if not isinstance(c, dict):
            continue
        cid = c.get("id")
        name = c.get("name")
        if isinstance(cid, int) and isinstance(name, str):
            parsed.append((cid, name.strip()))

    if not parsed:
        raise ValueError("COCO categories 无有效条目。")

    parsed.sort(key=lambda x: x[0])
    id_to_index = {cid: idx for idx, (cid, _) in enumerate(parsed)}
    index_to_name = {idx: name for idx, (_, name) in enumerate(parsed)}
    return id_to_index, index_to_name


def _parse_images(coco: Dict[str, Any]) -> Dict[int, CocoImage]:
    images = coco.get("images", [])
    if not isinstance(images, list):
        raise ValueError("COCO images 字段不是 list。")

    out: Dict[int, CocoImage] = {}
    for img in images:
        if not isinstance(img, dict):
            continue
        img_id = img.get("id")
        file_name = img.get("file_name")
        width = img.get("width")
        height = img.get("height")
        if (
            isinstance(img_id, int)
            and isinstance(file_name, str)
            and isinstance(width, int)
            and isinstance(height, int)
        ):
            out[img_id] = CocoImage(id=img_id, file_name=file_name, width=width, height=height)
    return out


def _yolo_line(
    class_id: int,
    bbox: List[Any],
    img_w: int,
    img_h: int,
) -> Optional[str]:
    if not (isinstance(bbox, list) and len(bbox) == 4):
        return None

    x, y, w, h = bbox
    try:
        x = float(x)
        y = float(y)
        w = float(w)
        h = float(h)
    except (TypeError, ValueError):
        return None

    if img_w <= 0 or img_h <= 0:
        return None
    if w <= 0 or h <= 0:
        return None

    x_center = (x + w / 2.0) / float(img_w)
    y_center = (y + h / 2.0) / float(img_h)
    w_norm = w / float(img_w)
    h_norm = h / float(img_h)

    return f"{class_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}"


def _write_labels(
    coco: Dict[str, Any],
    images_by_id: Dict[int, CocoImage],
    id_to_index: Dict[int, int],
    dest_labels_dir: Path,
) -> Tuple[int, int]:
    annotations = coco.get("annotations", [])
    if not isinstance(annotations, list):
        raise ValueError("COCO annotations 字段不是 list。")

    img_id_to_lines: Dict[int, List[str]] = {}
    invalid_ann = 0
    for ann in annotations:
        if not isinstance(ann, dict):
            invalid_ann += 1
            continue
        image_id = ann.get("image_id")
        category_id = ann.get("category_id")
        bbox = ann.get("bbox")
        if not isinstance(image_id, int) or not isinstance(category_id, int):
            invalid_ann += 1
            continue
        img = images_by_id.get(image_id)
        if img is None:
            invalid_ann += 1
            continue
        cls = id_to_index.get(category_id)
        if cls is None:
            invalid_ann += 1
            continue
        line = _yolo_line(cls, bbox, img.width, img.height)
        if line is None:
            invalid_ann += 1
            continue
        img_id_to_lines.setdefault(image_id, []).append(line)

    written = 0
    for img_id, img in images_by_id.items():
        label_path = dest_labels_dir / f"{Path(img.file_name).stem}.txt"
        lines = img_id_to_lines.get(img_id, [])
        label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        written += 1

    return written, invalid_ann


def _prepare_split(
    coco: Dict[str, Any],
    dest_images_dir: Path,
    dest_labels_dir: Path,
) -> Dict[str, Any]:
    _ensure_dir(dest_images_dir)
    _ensure_dir(dest_labels_dir)

    id_to_index, index_to_name = _categories_mapping(coco)
    images_by_id = _parse_images(coco)
    if not images_by_id:
        raise ValueError("COCO images 为空或无有效条目。")

    missing_images = 0
    linked_images = 0
    for img in images_by_id.values():
        src = SOURCE_IMAGES_DIR / img.file_name
        if not src.is_file():
            missing_images += 1
            continue
        dst = dest_images_dir / Path(img.file_name).name
        _link_or_copy(src, dst)
        linked_images += 1

    labels_written, invalid_annotations = _write_labels(
        coco=coco,
        images_by_id=images_by_id,
        id_to_index=id_to_index,
        dest_labels_dir=dest_labels_dir,
    )

    return {
        "images_total": len(images_by_id),
        "images_linked": linked_images,
        "images_missing": missing_images,
        "labels_written": labels_written,
        "invalid_annotations": invalid_annotations,
        "names": index_to_name,
    }


def _write_yaml(path: Path, fold_dir: Path, names: Dict[int, str]) -> None:
    lines: List[str] = []
    lines.append(f"path: {fold_dir.as_posix()}")
    lines.append("train: images/train")
    lines.append("val: images/val")
    lines.append(f"nc: {len(names)}")
    lines.append("names:")
    for k in sorted(names.keys()):
        lines.append(f"  {k}: {names[k]}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    if not SOURCE_IMAGES_DIR.is_dir():
        raise FileNotFoundError(f"找不到源图片目录：{SOURCE_IMAGES_DIR.resolve()}")

    _ensure_dir(DEST_ROOT)

    report_lines: List[str] = []
    report_lines.append("fold,split,images_total,images_linked,images_missing,labels_written,invalid_annotations")

    for fold in FOLDS:
        train_json = FOLDS_DIR / f"fold_{fold}_train.json"
        val_json = FOLDS_DIR / f"fold_{fold}_val.json"
        if not train_json.is_file() or not val_json.is_file():
            raise FileNotFoundError(f"缺少 fold_{fold} 的 train/val json：{train_json.as_posix()} / {val_json.as_posix()}")

        fold_root = DEST_ROOT / f"fold_{fold}"
        train_images_dir = fold_root / "images" / "train"
        val_images_dir = fold_root / "images" / "val"
        train_labels_dir = fold_root / "labels" / "train"
        val_labels_dir = fold_root / "labels" / "val"

        train_coco = _load_json(train_json)
        val_coco = _load_json(val_json)

        train_stats = _prepare_split(train_coco, train_images_dir, train_labels_dir)
        val_stats = _prepare_split(val_coco, val_images_dir, val_labels_dir)

        yaml_path = DEST_ROOT / f"{DATASET_NAME_PREFIX}{fold}.yaml"
        names = train_stats["names"]
        if val_stats["names"] != names:
            raise ValueError(f"fold_{fold} 的 train/val categories 不一致。")
        _write_yaml(yaml_path, fold_root, names)

        report_lines.append(
            f"{fold},train,{train_stats['images_total']},{train_stats['images_linked']},{train_stats['images_missing']},"
            f"{train_stats['labels_written']},{train_stats['invalid_annotations']}"
        )
        report_lines.append(
            f"{fold},val,{val_stats['images_total']},{val_stats['images_linked']},{val_stats['images_missing']},"
            f"{val_stats['labels_written']},{val_stats['invalid_annotations']}"
        )

    (DEST_ROOT / "build_report.csv").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"完成：数据集目录已生成到 {DEST_ROOT.as_posix()}")
    print(f"报告：{(DEST_ROOT / 'build_report.csv').as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

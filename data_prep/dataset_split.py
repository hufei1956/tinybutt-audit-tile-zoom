import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple


TACO_DATA_DIR = Path("TACO") / "data"
ANNOTATIONS_JSON = TACO_DATA_DIR / "annotations.json"
INPUT_IMAGE_LIST_TXT = Path("Cigarette.txt")

TARGET_CATEGORY_NAME = "Cigarette"
TARGET_CATEGORY_ID = 59

OUTPUT_ROOT_DIR = Path("small_object")
OUTPUT_IMAGES_DIR = OUTPUT_ROOT_DIR / "images"
OUTPUT_COCO_JSON = Path("Cigarette_annotations_coco.json")

OUTPUT_IMAGE_PREFIX = "cigarette"
OUTPUT_IMAGE_EXT = ".jpg"
OUTPUT_CATEGORY_ID = 1
OUTPUT_CATEGORY_NAME = "cigarette_butt"


@dataclass(frozen=True)
class SourceImage:
    image_id: int
    file_name: str
    width: int
    height: int


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _parse_image_list(txt_path: Path) -> List[str]:
    pattern = re.compile(r"\"file_name\"\s*:\s*\"(?P<name>[^\"]+)\"")
    file_names: List[str] = []
    seen: Set[str] = set()
    with txt_path.open("r", encoding="utf-8") as f:
        for line in f:
            m = pattern.search(line)
            if not m:
                continue
            name = m.group("name").strip()
            if not name or name in seen:
                continue
            seen.add(name)
            file_names.append(name)
    return file_names


def _resolve_category_id_and_name(
    categories: List[Any], category_id: int, category_name: str
) -> Tuple[int, str]:
    id_to_name: Dict[int, str] = {}
    for c in categories:
        if not isinstance(c, dict):
            continue
        cid = c.get("id")
        cname = c.get("name")
        if isinstance(cid, int) and isinstance(cname, str):
            id_to_name[cid] = cname.strip()

    actual_name = id_to_name.get(category_id)
    if actual_name is None:
        raise ValueError(f"category_id={category_id} 在 categories 中不存在。")

    if actual_name.strip().lower() != category_name.strip().lower():
        raise ValueError(f'category_id={category_id} 对应类别名为 "{actual_name}"，与 "{category_name}" 不一致。')

    return category_id, actual_name


def main() -> int:
    if not INPUT_IMAGE_LIST_TXT.is_file():
        raise FileNotFoundError(f"找不到图片列表文件: {INPUT_IMAGE_LIST_TXT.resolve()}")
    if not ANNOTATIONS_JSON.is_file():
        raise FileNotFoundError(f"找不到标注文件: {ANNOTATIONS_JSON.resolve()}")

    coco = _load_json(ANNOTATIONS_JSON)

    categories = coco.get("categories", [])
    try:
        target_category_id, target_category_name = _resolve_category_id_and_name(
            categories=categories,
            category_id=TARGET_CATEGORY_ID,
            category_name=TARGET_CATEGORY_NAME,
        )
    except ValueError as e:
        print(str(e))
        return 1

    selected_file_names = _parse_image_list(INPUT_IMAGE_LIST_TXT)
    if not selected_file_names:
        print(f"在 {INPUT_IMAGE_LIST_TXT.as_posix()} 中没有解析到任何 file_name。")
        return 1

    source_images_by_file_name: Dict[str, SourceImage] = {}
    for img in coco.get("images", []):
        if not isinstance(img, dict):
            continue
        image_id = img.get("id")
        file_name = img.get("file_name")
        width = img.get("width")
        height = img.get("height")
        if (
            isinstance(image_id, int)
            and isinstance(file_name, str)
            and isinstance(width, int)
            and isinstance(height, int)
        ):
            source_images_by_file_name[file_name] = SourceImage(
                image_id=image_id,
                file_name=file_name,
                width=width,
                height=height,
            )

    anns_by_source_image_id: Dict[int, List[Dict[str, Any]]] = {}
    for ann in coco.get("annotations", []):
        if not isinstance(ann, dict):
            continue
        if ann.get("category_id") != target_category_id:
            continue
        image_id = ann.get("image_id")
        if not isinstance(image_id, int):
            continue
        anns_by_source_image_id.setdefault(image_id, []).append(ann)

    OUTPUT_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    output_images: List[Dict[str, Any]] = []
    output_annotations: List[Dict[str, Any]] = []

    ann_id = 1
    copied_count = 0
    skipped_missing_count = 0

    for idx, src_file_name in enumerate(selected_file_names, start=1):
        source_image = source_images_by_file_name.get(src_file_name)
        if source_image is None:
            skipped_missing_count += 1
            continue

        src_image_path = TACO_DATA_DIR / src_file_name
        if not src_image_path.is_file():
            skipped_missing_count += 1
            continue

        dst_file_name = f"{OUTPUT_IMAGE_PREFIX}{idx:03d}{OUTPUT_IMAGE_EXT}"
        dst_image_path = OUTPUT_IMAGES_DIR / dst_file_name
        shutil.copy2(src_image_path, dst_image_path)
        copied_count += 1

        output_image_id = idx
        output_images.append(
            {
                "id": output_image_id,
                "file_name": dst_file_name,
                "width": source_image.width,
                "height": source_image.height,
            }
        )

        for ann in anns_by_source_image_id.get(source_image.image_id, []):
            bbox = ann.get("bbox")
            if not (isinstance(bbox, list) and len(bbox) == 4):
                continue

            area = ann.get("area")
            if not isinstance(area, (int, float)):
                try:
                    area = float(bbox[2]) * float(bbox[3])
                except Exception:
                    area = 0.0

            out_ann = {
                "id": ann_id,
                "image_id": output_image_id,
                "category_id": OUTPUT_CATEGORY_ID,
                "bbox": bbox,
                "area": float(area),
                "iscrowd": int(ann.get("iscrowd", 0) or 0),
            }

            if "segmentation" in ann:
                out_ann["segmentation"] = ann["segmentation"]

            output_annotations.append(out_ann)
            ann_id += 1

    output_coco = {
        "images": output_images,
        "annotations": output_annotations,
        "categories": [{"id": OUTPUT_CATEGORY_ID, "name": OUTPUT_CATEGORY_NAME}],
    }

    with OUTPUT_COCO_JSON.open("w", encoding="utf-8") as f:
        json.dump(output_coco, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(
        f"完成：复制图片 {copied_count} 张到 {OUTPUT_IMAGES_DIR.as_posix()}，"
        f"生成标注 {len(output_annotations)} 条到 {OUTPUT_COCO_JSON.as_posix()}。"
        f"（跳过缺失条目 {skipped_missing_count}）"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

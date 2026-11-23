import argparse
import json
import os
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _dump_json(path: Path, payload: Dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)


def _index_annotations_by_image_id(annotations: Iterable[Dict[str, Any]]) -> Dict[int, List[Dict[str, Any]]]:
    out: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for ann in annotations:
        out[int(ann["image_id"])].append(ann)
    return out


def _index_scene_by_image_id(scene_annotations: Iterable[Dict[str, Any]]) -> Dict[int, List[int]]:
    out: Dict[int, List[int]] = {}
    for sa in scene_annotations:
        out[int(sa["image_id"])] = [int(x) for x in sa.get("background_ids", [])]
    return out


def _image_ids_with_category(annotations: Iterable[Dict[str, Any]], category_id: int) -> Set[int]:
    out: Set[int] = set()
    for ann in annotations:
        if int(ann.get("category_id", -1)) == category_id:
            out.add(int(ann["image_id"]))
    return out


def _prefix_from_scene_ids(scene_ids: List[int]) -> str:
    if not scene_ids:
        return "bs99"
    ordered = sorted(set(int(sid) for sid in scene_ids))
    return "bs" + "".join(f"{sid:02d}" for sid in ordered)


def _init_prefix_counters(images_dir: Path) -> Dict[str, int]:
    counters: Dict[str, int] = defaultdict(lambda: 1)
    if not images_dir.exists():
        return counters

    for p in images_dir.iterdir():
        if not p.is_file():
            continue
        stem = p.stem
        m = re.match(r"^(bs\d+)_([0-9]{5})$", stem)
        if m is None:
            continue
        prefix = m.group(1)
        seq = int(m.group(2))
        counters[prefix] = max(counters[prefix], seq + 1)
    return counters


def _resolve_image_path(dataset_dir: Path, file_name: str) -> Path:
    file_name = file_name.replace("\\", "/")
    return dataset_dir.joinpath(*file_name.split("/"))


def build_background_subset(
    dataset: Dict[str, Any],
    dataset_dir: Path,
    out_dir: Path,
    exclude_category_id: int,
    exclude_scene_id: int,
    require_scene_annotation: bool,
    limit: Optional[int] = None,
    dry_run: bool = False,
) -> Tuple[Dict[str, Any], int, int, int, int]:
    out_images_dir = out_dir / "images"
    if not dry_run:
        out_images_dir.mkdir(parents=True, exist_ok=True)

    categories = dataset.get("categories", [])
    scene_categories = dataset.get("scene_categories", [])

    anns = dataset.get("annotations", [])
    imgs = dataset.get("images", [])
    scene_anns = dataset.get("scene_annotations", [])

    anns_by_img = _index_annotations_by_image_id(anns)
    scene_by_img = _index_scene_by_image_id(scene_anns)
    img_ids_with_excluded_category = _image_ids_with_category(anns, exclude_category_id)
    prefix_counters = _init_prefix_counters(out_images_dir)

    out_dataset: Dict[str, Any] = {
        "info": dataset.get("info"),
        "images": [],
        "annotations": [],
        "scene_annotations": [],
        "licenses": dataset.get("licenses", []),
        "categories": categories,
        "scene_categories": scene_categories,
    }

    copied = 0
    skipped_missing = 0
    skipped_filtered = 0
    skipped_missing_scene = 0
    next_image_id = 0
    next_ann_id = 0

    for img in imgs:
        old_img_id = int(img["id"])
        if old_img_id in img_ids_with_excluded_category:
            skipped_filtered += 1
            continue

        raw_scene_ids = scene_by_img.get(old_img_id)
        if raw_scene_ids is None:
            if require_scene_annotation:
                skipped_missing_scene += 1
                continue
            scene_ids = []
        else:
            scene_ids = sorted(set(raw_scene_ids))
        if exclude_scene_id in scene_ids:
            skipped_filtered += 1
            continue

        src = _resolve_image_path(dataset_dir, str(img["file_name"]))
        if not src.exists():
            skipped_missing += 1
            continue

        prefix = _prefix_from_scene_ids(scene_ids)
        seq = prefix_counters[prefix]
        prefix_counters[prefix] = seq + 1

        ext = src.suffix.lower() if src.suffix else ".jpg"
        new_file_name = f"{prefix}_{seq:05d}{ext}"
        dst = out_images_dir / new_file_name
        if not dry_run:
            shutil.copy2(src, dst)

        new_img = dict(img)
        new_img["id"] = next_image_id
        new_img["file_name"] = f"images/{new_file_name}"
        out_dataset["images"].append(new_img)

        for ann in anns_by_img.get(old_img_id, []):
            new_ann = dict(ann)
            new_ann["id"] = next_ann_id
            new_ann["image_id"] = next_image_id
            out_dataset["annotations"].append(new_ann)
            next_ann_id += 1

        out_dataset["scene_annotations"].append(
            {"image_id": next_image_id, "background_ids": scene_ids}
        )

        next_image_id += 1
        copied += 1

        if limit is not None and copied >= limit:
            break

    return out_dataset, copied, skipped_filtered, skipped_missing, skipped_missing_scene


def main() -> None:
    parser = argparse.ArgumentParser(description="Copy background images from TACO and export COCO JSON")
    parser.add_argument(
        "--dataset_dir",
        required=False,
        default=None,
        help="TACO/data目录路径(包含annotations.json与batch_x目录)。默认使用仓库内TACO/data",
    )
    parser.add_argument(
        "--out_dir",
        required=False,
        default=None,
        help="输出目录(会在其中创建images/与annotations_background.json)。默认使用仓库根目录/2_backgroud",
    )
    parser.add_argument("--limit", type=int, default=None, required=False, help="仅处理前N张(用于快速验证)")
    parser.add_argument("--dry_run", action="store_true", help="只统计不复制不写文件")
    parser.add_argument("--exclude_category_id", type=int, default=59)
    parser.add_argument("--exclude_scene_id", type=int, default=6)
    parser.add_argument("--allow_missing_scene", action="store_true", help="允许缺失scene标签的图片(将使用bs99前缀)")
    parser.add_argument("--no_clean", action="store_true", help="不清理既有images与JSON(默认每次都会清理防止重复累积)")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    dataset_dir = Path(args.dataset_dir) if args.dataset_dir else (repo_root / "TACO" / "data")
    out_dir = Path(args.out_dir) if args.out_dir else (repo_root / "2_backgroud")

    ann_path = dataset_dir / "annotations.json"
    if not ann_path.exists():
        raise FileNotFoundError(f"找不到标注文件: {ann_path}")

    dataset = _load_json(ann_path)
    if (not args.dry_run) and (not args.no_clean):
        images_dir = out_dir / "images"
        if images_dir.exists():
            shutil.rmtree(images_dir)
        out_json_path = out_dir / "annotations_background.json"
        if out_json_path.exists():
            out_json_path.unlink()

    out_dataset, copied, skipped_filtered, skipped_missing, skipped_missing_scene = build_background_subset(
        dataset=dataset,
        dataset_dir=dataset_dir,
        out_dir=out_dir,
        exclude_category_id=int(args.exclude_category_id),
        exclude_scene_id=int(args.exclude_scene_id),
        require_scene_annotation=not bool(args.allow_missing_scene),
        limit=args.limit,
        dry_run=bool(args.dry_run),
    )

    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        out_json_path = out_dir / "annotations_background.json"
        _dump_json(out_json_path, out_dataset)

    print(
        json.dumps(
            {
                "dataset_dir": str(dataset_dir),
                "out_dir": str(out_dir),
                "copied_images": copied,
                "skipped_filtered": skipped_filtered,
                "skipped_missing_files": skipped_missing,
                "skipped_missing_scene": skipped_missing_scene,
                "output_json": None if args.dry_run else str(out_dir / "annotations_background.json"),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

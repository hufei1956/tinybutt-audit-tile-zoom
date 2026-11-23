import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _dump_json(path: Path, payload: Dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)


def _resolve_image_path(dataset_dir: Path, file_name: str) -> Path:
    file_name = file_name.replace("\\", "/")
    return dataset_dir.joinpath(*file_name.split("/"))


def _index_cigarette_anns_by_image_id(annotations: List[Dict[str, Any]], category_id: int) -> Dict[int, List[Dict[str, Any]]]:
    out: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for ann in annotations:
        if int(ann.get("category_id", -1)) == category_id:
            out[int(ann["image_id"])].append(ann)
    return out


def export_cigarette_images_and_annotations(
    dataset_dir: Path,
    out_dir: Path,
    category_id: int = 59,
    limit: int = 999,
    dry_run: bool = False,
) -> Dict[str, Any]:
    ann_path = dataset_dir / "annotations.json"
    dataset = _load_json(ann_path)

    images = dataset.get("images", [])
    annotations = dataset.get("annotations", [])
    cig_anns_by_img = _index_cigarette_anns_by_image_id(annotations, category_id)

    images_out_dir = out_dir / "images"
    json_out_path = out_dir / "cigar_annotations.json"

    if not dry_run:
        if images_out_dir.exists():
            shutil.rmtree(images_out_dir)
        images_out_dir.mkdir(parents=True, exist_ok=True)
        if json_out_path.exists():
            json_out_path.unlink()

    exported_images: List[Dict[str, Any]] = []
    exported_annotations: List[Dict[str, Any]] = []

    total_candidates = 0
    for img in images:
        if cig_anns_by_img.get(int(img["id"])):
            total_candidates += 1

    copied = 0
    skipped_missing_files = 0
    skipped_over_limit = 0

    seq = 1
    for img in images:
        old_image_id = int(img["id"])
        cig_anns = cig_anns_by_img.get(old_image_id)
        if not cig_anns:
            continue

        if seq > limit:
            break

        src = _resolve_image_path(dataset_dir, str(img["file_name"]))
        if not src.exists():
            skipped_missing_files += 1
            continue

        ext = src.suffix.lower() if src.suffix else ".jpg"
        new_file_name = f"cigar_{seq:03d}{ext}"
        dst = images_out_dir / new_file_name
        if not dry_run:
            shutil.copy2(src, dst)

        exported_images.append(
            {
                "file_name": new_file_name,
                "relative_path": f"images/{new_file_name}",
                "source_file_name": str(img.get("file_name")),
                "source_image_id": old_image_id,
                "width": int(img.get("width", 0)) if img.get("width") is not None else 0,
                "height": int(img.get("height", 0)) if img.get("height") is not None else 0,
            }
        )

        for ann in cig_anns:
            exported_annotations.append(
                {
                    "file_name": new_file_name,
                    "relative_path": f"images/{new_file_name}",
                    "category_id": int(ann.get("category_id", category_id)),
                    "segmentation": ann.get("segmentation"),
                    "bbox": ann.get("bbox"),
                    "area": ann.get("area"),
                    "iscrowd": ann.get("iscrowd"),
                    "source_annotation_id": int(ann.get("id", -1)) if ann.get("id") is not None else -1,
                    "source_image_id": old_image_id,
                }
            )

        copied += 1
        seq += 1

    skipped_over_limit = max(0, total_candidates - copied - skipped_missing_files)

    payload: Dict[str, Any] = {
        "dataset_dir": str(dataset_dir),
        "out_dir": str(out_dir),
        "category_id": int(category_id),
        "images": exported_images,
        "annotations": exported_annotations,
        "copied_images": copied,
        "skipped_missing_files": skipped_missing_files,
        "skipped_over_limit": skipped_over_limit,
    }

    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        _dump_json(json_out_path, payload)

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Export TACO Cigarette images and segmentation annotations")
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
        help="输出目录(会在其中创建images/与cigar_annotations.json)。默认使用1_cigarette_butt_png/cigar_org",
    )
    parser.add_argument("--category_id", type=int, default=59)
    parser.add_argument("--limit", type=int, default=999, help="最多导出图片数量(最大999)")
    parser.add_argument("--dry_run", action="store_true", help="只统计不复制不写文件")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    dataset_dir = Path(args.dataset_dir) if args.dataset_dir else (repo_root / "TACO" / "data")
    out_dir = Path(args.out_dir) if args.out_dir else (repo_root / "1_cigarette_butt_png" / "cigar_org")

    ann_path = dataset_dir / "annotations.json"
    if not ann_path.exists():
        raise FileNotFoundError(f"找不到标注文件: {ann_path}")

    if args.limit > 999:
        args.limit = 999
    if args.limit < 1:
        args.limit = 1

    result = export_cigarette_images_and_annotations(
        dataset_dir=dataset_dir,
        out_dir=out_dir,
        category_id=int(args.category_id),
        limit=int(args.limit),
        dry_run=bool(args.dry_run),
    )

    print(
        json.dumps(
            {
                "dataset_dir": result["dataset_dir"],
                "out_dir": result["out_dir"],
                "category_id": result["category_id"],
                "copied_images": result["copied_images"],
                "skipped_missing_files": result["skipped_missing_files"],
                "skipped_over_limit": result["skipped_over_limit"],
                "output_json": None if args.dry_run else str((Path(result["out_dir"]) / "cigar_annotations.json")),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

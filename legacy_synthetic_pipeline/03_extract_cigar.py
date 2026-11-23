import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import cv2
except Exception as e:
    raise ImportError("缺少opencv-python(cv2)。请在当前环境安装opencv-python后再运行。") from e


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _dump_json(path: Path, payload: Dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)


@dataclass(frozen=True)
class BlurHeuristic:
    white_thresh: int
    white_ratio_thresh: float
    jaggy_ratio_thresh: float


def _should_blur(mask: np.ndarray, bgr: np.ndarray, heuristic: BlurHeuristic) -> bool:
    if mask.dtype != np.uint8:
        return True

    area = int(cv2.countNonZero(mask))
    if area <= 0:
        return False

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dil = cv2.dilate(mask, kernel, iterations=1)
    ero = cv2.erode(mask, kernel, iterations=1)
    edge = cv2.subtract(dil, ero)
    edge_count = int(cv2.countNonZero(edge))
    if edge_count <= 0:
        return False

    jaggy_ratio = edge_count / float(area)
    if jaggy_ratio >= heuristic.jaggy_ratio_thresh:
        return True

    edge_pixels = bgr[edge > 0]
    if edge_pixels.size == 0:
        return False

    t = int(heuristic.white_thresh)
    is_white = np.all(edge_pixels >= t, axis=1)
    white_ratio = float(np.mean(is_white))
    return white_ratio >= heuristic.white_ratio_thresh


def _seg_to_mask(segmentation: Any, h: int, w: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    if segmentation is None:
        return mask

    if isinstance(segmentation, list):
        polys = segmentation
    else:
        return mask

    for poly in polys:
        if not isinstance(poly, list):
            continue
        if len(poly) < 6:
            continue
        pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
        pts = np.clip(np.round(pts), [0, 0], [w - 1, h - 1]).astype(np.int32)
        cv2.fillPoly(mask, [pts], 255)

    return mask


def _bounding_rect(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    nz = cv2.findNonZero(mask)
    if nz is None:
        return None
    x, y, w, h = cv2.boundingRect(nz)
    if w <= 0 or h <= 0:
        return None
    return int(x), int(y), int(w), int(h)


def extract_cigar_butts(
    src_dir: Path,
    annotations_path: Path,
    out_dir: Path,
    limit: int,
    force_blur: Optional[bool],
    heuristic: BlurHeuristic,
    dry_run: bool,
) -> Dict[str, Any]:
    data = _load_json(annotations_path)
    anns = data.get("annotations", [])

    if not dry_run:
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []
    extracted = 0
    skipped_missing_img = 0
    skipped_empty_mask = 0

    for ann in anns:
        if extracted >= limit:
            break

        rel = str(ann.get("relative_path") or "")
        if not rel:
            skipped_missing_img += 1
            continue

        img_path = src_dir / rel
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            skipped_missing_img += 1
            continue

        h, w = bgr.shape[:2]
        mask = _seg_to_mask(ann.get("segmentation"), h=h, w=w)
        if cv2.countNonZero(mask) <= 0:
            skipped_empty_mask += 1
            continue

        use_blur = _should_blur(mask, bgr, heuristic) if force_blur is None else bool(force_blur)
        alpha = cv2.GaussianBlur(mask, (3, 3), 0) if use_blur else mask
        rect = _bounding_rect(alpha)
        if rect is None:
            skipped_empty_mask += 1
            continue

        x, y, rw, rh = rect
        bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
        bgra[:, :, 3] = alpha
        crop = bgra[y : y + rh, x : x + rw]

        out_name = f"cigar_butt_{extracted + 1:03d}.png"
        out_path = out_dir / out_name
        if not dry_run:
            cv2.imwrite(str(out_path), crop)

        results.append(
            {
                "out_file": out_name,
                "out_relative_path": out_name,
                "source_image": str(ann.get("file_name")),
                "source_relative_path": rel.replace("\\", "/"),
                "source_annotation_id": int(ann.get("source_annotation_id", -1)),
                "blur": bool(use_blur),
                "crop_xywh": [x, y, rw, rh],
            }
        )
        extracted += 1

    payload: Dict[str, Any] = {
        "src_dir": str(src_dir),
        "annotations_path": str(annotations_path),
        "out_dir": str(out_dir),
        "limit": int(limit),
        "extracted": int(extracted),
        "skipped_missing_img": int(skipped_missing_img),
        "skipped_empty_mask": int(skipped_empty_mask),
        "items": results,
    }

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract cigarette butt PNG materials from polygon masks")
    parser.add_argument(
        "--src_dir",
        required=False,
        default=None,
        help="输入目录(包含cigar_org/images与cigar_annotations.json)。默认1_cigarette_butt_png/cigar_org",
    )
    parser.add_argument(
        "--annotations",
        required=False,
        default=None,
        help="cigar_annotations.json路径。默认<src_dir>/cigar_annotations.json",
    )
    parser.add_argument(
        "--out_dir",
        required=False,
        default=None,
        help="输出素材目录。默认1_cigarette_butt_png/cigar_butt_material",
    )
    parser.add_argument("--limit", type=int, default=999)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--force_blur", action="store_true")
    parser.add_argument("--no_blur", action="store_true")
    parser.add_argument("--white_thresh", type=int, default=245)
    parser.add_argument("--white_ratio", type=float, default=0.05)
    parser.add_argument("--jaggy_ratio", type=float, default=0.18)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    src_dir = Path(args.src_dir) if args.src_dir else (repo_root / "1_cigarette_butt_png" / "cigar_org")
    out_dir = Path(args.out_dir) if args.out_dir else (repo_root / "1_cigarette_butt_png" / "cigar_butt_material")
    annotations_path = Path(args.annotations) if args.annotations else (src_dir / "cigar_annotations.json")

    if args.limit > 999:
        args.limit = 999
    if args.limit < 1:
        args.limit = 1

    force_blur: Optional[bool] = None
    if args.force_blur and args.no_blur:
        force_blur = None
    elif args.force_blur:
        force_blur = True
    elif args.no_blur:
        force_blur = False

    if not annotations_path.exists():
        raise FileNotFoundError(f"找不到标注文件: {annotations_path}")

    heuristic = BlurHeuristic(
        white_thresh=int(args.white_thresh),
        white_ratio_thresh=float(args.white_ratio),
        jaggy_ratio_thresh=float(args.jaggy_ratio),
    )

    payload = extract_cigar_butts(
        src_dir=src_dir,
        annotations_path=annotations_path,
        out_dir=out_dir,
        limit=int(args.limit),
        force_blur=force_blur,
        heuristic=heuristic,
        dry_run=bool(args.dry_run),
    )

    if not args.dry_run:
        _dump_json(out_dir / "extract_manifest.json", payload)

    print(
        json.dumps(
            {
                "src_dir": payload["src_dir"],
                "annotations_path": payload["annotations_path"],
                "out_dir": payload["out_dir"],
                "extracted": payload["extracted"],
                "skipped_missing_img": payload["skipped_missing_img"],
                "skipped_empty_mask": payload["skipped_empty_mask"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

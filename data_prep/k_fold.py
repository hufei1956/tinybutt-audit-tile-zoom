import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

INPUT_COCO_JSON = Path("small_object") / "Cigarette_annotations_coco.json"
OUTPUT_DIR = Path("output")
N_SPLITS = 5
RANDOM_SEED = 42


def create_coco_subset(original_data: Dict[str, Any], image_ids: Set[int]) -> Dict[str, Any]:
    new_images = [img for img in original_data.get("images", []) if img.get("id") in image_ids]
    new_annotations = [
        ann for ann in original_data.get("annotations", []) if ann.get("image_id") in image_ids
    ]
    return {
        "images": new_images,
        "annotations": new_annotations,
        "categories": original_data.get("categories", []),
    }


def _difficulty_bin(count: int) -> int:
    if count == 1:
        return 0
    if count == 2:
        return 1
    if 3 <= count <= 4:
        return 2
    if 5 <= count <= 7:
        return 3
    return 4


def _bin_name(bin_id: int) -> str:
    return ["1", "2", "3-4", "5-7", "8+"][bin_id]


@dataclass(frozen=True)
class FoldStats:
    images_total: int
    instances_total: int
    images_by_bin: Tuple[int, int, int, int, int]


def _calc_fold_stats(
    data: Dict[str, Any], image_ids: Set[int], img_id_to_count: Dict[int, int]
) -> FoldStats:
    instances_total = 0
    for ann in data.get("annotations", []):
        if ann.get("image_id") in image_ids:
            instances_total += 1

    images_by_bin = [0, 0, 0, 0, 0]
    for img_id in image_ids:
        images_by_bin[_difficulty_bin(img_id_to_count.get(img_id, 0))] += 1

    return FoldStats(
        images_total=len(image_ids),
        instances_total=instances_total,
        images_by_bin=tuple(images_by_bin),
    )


def _allocate_folds(
    bin_to_img_ids: Dict[int, List[int]],
    img_id_to_count: Dict[int, int],
    n_splits: int,
    rng: random.Random,
) -> Tuple[List[List[int]], List[int]]:
    folds: List[List[int]] = [[] for _ in range(n_splits)]
    fold_instances = [0 for _ in range(n_splits)]

    fold_indices = list(range(n_splits))
    for bin_id in range(5):
        ids = list(bin_to_img_ids.get(bin_id, []))
        rng.shuffle(ids)
        ids.sort(key=lambda x: img_id_to_count.get(x, 0), reverse=True)

        base = len(ids) // n_splits
        rem = len(ids) % n_splits
        rng.shuffle(fold_indices)
        caps = [base for _ in range(n_splits)]
        for i in range(rem):
            caps[fold_indices[i]] += 1

        for img_id in ids:
            eligible = [i for i in range(n_splits) if caps[i] > 0]
            if not eligible:
                raise RuntimeError("内部错误：分配过程中没有可用 fold。")
            best = min(eligible, key=lambda i: (fold_instances[i], rng.random()))
            folds[best].append(img_id)
            fold_instances[best] += img_id_to_count.get(img_id, 0)
            caps[best] -= 1

    return folds, fold_instances


def main() -> int:
    if not INPUT_COCO_JSON.is_file():
        raise FileNotFoundError(f"找不到输入 COCO 标注：{INPUT_COCO_JSON.resolve()}")

    with INPUT_COCO_JSON.open("r", encoding="utf-8") as f:
        data: Dict[str, Any] = json.load(f)

    img_id_to_count: Dict[int, int] = {}
    for img in data.get("images", []):
        img_id = img.get("id")
        if isinstance(img_id, int):
            img_id_to_count[img_id] = 0

    for ann in data.get("annotations", []):
        img_id = ann.get("image_id")
        if isinstance(img_id, int) and img_id in img_id_to_count:
            img_id_to_count[img_id] += 1

    all_img_ids = sorted(img_id_to_count.keys())
    if not all_img_ids:
        raise ValueError("输入 COCO 的 images 为空，无法划分。")

    bin_to_img_ids: Dict[int, List[int]] = {i: [] for i in range(5)}
    for img_id in all_img_ids:
        count = img_id_to_count[img_id]
        if count <= 0:
            raise ValueError(f"发现 image_id={img_id} 的烟头实例数为 {count}，不符合分档定义。")
        bin_to_img_ids[_difficulty_bin(count)].append(img_id)

    for bin_id, ids in bin_to_img_ids.items():
        if len(ids) < N_SPLITS:
            raise ValueError(
                f"分档 {_bin_name(bin_id)} 的图片数为 {len(ids)}，小于 {N_SPLITS}，无法保证每折均衡。"
            )

    rng = random.Random(RANDOM_SEED)
    folds, fold_val_instances = _allocate_folds(
        bin_to_img_ids=bin_to_img_ids,
        img_id_to_count=img_id_to_count,
        n_splits=N_SPLITS,
        rng=rng,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_img_set = set(all_img_ids)
    summary_lines: List[str] = []
    summary_lines.append("折数 (Fold),训练集图片,训练集实例,验证集图片,验证集实例")

    distribution_lines: List[str] = []
    distribution_lines.append("每折验证集分布（图片数，按烟头数量分档）：")
    distribution_lines.append("1个 | 2个 | 3-4个 | 5-7个 | 8个以上")

    for fold_idx in range(N_SPLITS):
        fold_num = fold_idx + 1
        val_ids = set(folds[fold_idx])
        train_ids = all_img_set - val_ids

        train_coco = create_coco_subset(data, train_ids)
        val_coco = create_coco_subset(data, val_ids)

        train_path = OUTPUT_DIR / f"fold_{fold_num}_train.json"
        val_path = OUTPUT_DIR / f"fold_{fold_num}_val.json"
        with train_path.open("w", encoding="utf-8") as f:
            json.dump(train_coco, f, ensure_ascii=False, indent=2)
            f.write("\n")
        with val_path.open("w", encoding="utf-8") as f:
            json.dump(val_coco, f, ensure_ascii=False, indent=2)
            f.write("\n")

        val_stats = _calc_fold_stats(data, val_ids, img_id_to_count)
        train_stats = _calc_fold_stats(data, train_ids, img_id_to_count)

        summary_lines.append(
            f"Fold {fold_num},{train_stats.images_total},{train_stats.instances_total},"
            f"{val_stats.images_total},{val_stats.instances_total}"
        )

        bin_counts = val_stats.images_by_bin
        distribution_lines.append(
            f"Fold {fold_num}: {bin_counts[0]} | {bin_counts[1]} | {bin_counts[2]} | {bin_counts[3]} | {bin_counts[4]}"
        )

    (OUTPUT_DIR / "kfold_strata_stats.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    (OUTPUT_DIR / "kfold_bin_distribution.txt").write_text(
        "\n".join(distribution_lines) + "\n", encoding="utf-8"
    )

    print("划分完成：已生成 output/fold_1-5_train.json 与 output/fold_1-5_val.json")
    print("校验统计：output/kfold_strata_stats.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

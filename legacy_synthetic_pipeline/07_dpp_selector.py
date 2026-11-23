import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

DEFAULT_N_TARGET = 2000

def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_pool(data_dir: Path) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    features = np.load(str(data_dir / "features.npy"))
    q_path = data_dir / "q.npy"
    if q_path.exists():
        q = np.load(str(q_path))
    else:
        q = np.load(str(data_dir / "scores.npy"))
    img_ids = _load_json(data_dir / "image_ids.json")
    img_ids = [int(x) for x in img_ids]
    return features.astype(np.float32), q.astype(np.float32), img_ids


def load_image_meta(ann_path: Path) -> Dict[int, Dict[str, Any]]:
    data = _load_json(ann_path)
    out: Dict[int, Dict[str, Any]] = {}
    for img in data.get("images", []):
        img_id = img.get("id")
        if img_id is None:
            continue
        try:
            img_id = int(img_id)
        except Exception:
            continue
        out[img_id] = img
    return out


def zscore_normalize(features: np.ndarray) -> np.ndarray:
    mean = features.mean(axis=0, keepdims=True)
    std = features.std(axis=0, keepdims=True)
    return (features - mean) / (std + 1e-6)


def _rbf_sim_to_vector(x: np.ndarray, x_norm2: np.ndarray, y: np.ndarray, y_norm2: float, tau: float) -> np.ndarray:
    dot = x @ y
    dist2 = x_norm2 + y_norm2 - 2.0 * dot
    dist2 = np.maximum(dist2, 0.0)
    gamma = 1.0 / (2.0 * float(tau) * float(tau))
    return np.exp(-gamma * dist2, dtype=np.float32)


def greedy_dpp_select(features: np.ndarray, q: np.ndarray, n_target: int, tau: float) -> List[int]:
    n_pool = int(features.shape[0])
    n_target = int(min(max(0, n_target), n_pool))
    if n_target <= 0 or n_pool <= 0:
        return []

    q = np.nan_to_num(q.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    q = np.maximum(q, 0.0)

    x = features.astype(np.float32)
    x_norm2 = np.sum(x * x, axis=1).astype(np.float32)

    selected: List[int] = []
    selected_mask = np.zeros((n_pool,), dtype=bool)
    max_sim = np.zeros((n_pool,), dtype=np.float32)

    best_idx = int(np.argmax(q))
    selected.append(best_idx)
    selected_mask[best_idx] = True

    y = x[best_idx]
    sim = _rbf_sim_to_vector(x, x_norm2, y, float(x_norm2[best_idx]), tau=tau)
    max_sim = np.maximum(max_sim, sim)

    for i in range(1, n_target):
        marginal = q * (1.0 - max_sim)
        marginal[selected_mask] = -1.0
        best = int(np.argmax(marginal))
        if float(marginal[best]) <= 0:
            remaining = np.where(~selected_mask)[0]
            if remaining.size <= 0:
                break
            best = int(remaining[int(np.argmax(q[remaining]))])

        selected.append(best)
        selected_mask[best] = True

        y = x[best]
        sim = _rbf_sim_to_vector(x, x_norm2, y, float(x_norm2[best]), tau=tau)
        max_sim = np.maximum(max_sim, sim)

        if (i + 1) % 200 == 0:
            print(f"已选择: {i + 1}/{n_target}")

    return selected


def save_outputs(
    out_dir: Path,
    selected_indices: List[int],
    img_ids: List[int],
    image_meta_by_id: Optional[Dict[int, Dict[str, Any]]],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    selected_indices_arr = np.asarray(selected_indices, dtype=np.int32)
    np.save(str(out_dir / "selected_indices.npy"), selected_indices_arr)

    selected_image_ids = [int(img_ids[i]) for i in selected_indices]
    with (out_dir / "selected_image_ids.json").open("w", encoding="utf-8") as f:
        json.dump(selected_image_ids, f, ensure_ascii=False)

    selected_files = []
    selected_images = []
    if image_meta_by_id is not None:
        for img_id in selected_image_ids:
            meta = image_meta_by_id.get(int(img_id))
            if meta is None:
                continue
            fn = meta.get("file_name")
            if isinstance(fn, str) and fn:
                selected_files.append(fn)
            selected_images.append(meta)

    with (out_dir / "selected_file_names.json").open("w", encoding="utf-8") as f:
        json.dump(selected_files, f, ensure_ascii=False)
    with (out_dir / "selected_images.json").open("w", encoding="utf-8") as f:
        json.dump(selected_images, f, ensure_ascii=False)

    print(f"筛选完成：selected={len(selected_indices)}")
    print(f"已保存：{out_dir / 'selected_indices.npy'}")
    print(f"已保存：{out_dir / 'selected_image_ids.json'}")
    print(f"已保存：{out_dir / 'selected_file_names.json'}")
    print(f"已保存：{out_dir / 'selected_images.json'}")


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Greedy DPP selection (Route A: no full similarity matrix)")
    parser.add_argument("--data_dir", type=str, default=str(repo_root / "4_Selection"))
    parser.add_argument("--ann_path", type=str, default=str(repo_root / "3_Synthesis" / "annotations_synthe.json"))
    parser.add_argument("--n_target", type=int, default=DEFAULT_N_TARGET)
    parser.add_argument("--tau", type=float, default=1.0)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    ann_path = Path(args.ann_path)

    features, q, img_ids = load_pool(data_dir)
    features = zscore_normalize(features)

    image_meta = None
    if ann_path.exists():
        image_meta = load_image_meta(ann_path)

    selected = greedy_dpp_select(features, q, n_target=int(args.n_target), tau=float(args.tau))
    save_outputs(data_dir, selected, img_ids, image_meta)

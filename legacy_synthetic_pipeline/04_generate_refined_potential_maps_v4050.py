"""
04_generate_refined_potential_maps_v4050.py

该文件是 04_generate_refined_potential_maps.py 的“低显存版本副本”，用于在显存较小的 GPU 上
避免 softmax(1, C, H, W) 带来的巨大显存占用，同时保持输出势能图的语义先验能力。

核心差异（B方案）
- 原版：将 logits 上采样到原图尺寸后，对全部类别做 softmax 得到 probs(1,C,H,W)，再把可放置类概率求和。
- 本版：不构造 probs(1,C,H,W)。在模型输出的低分辨率上用 logsumexp 计算
    S = exp(logsumexp(logits_allowed) - logsumexp(logits_all))
  得到 S_small(1,h0,w0)，再上采样到原图尺寸 (H,W)。

这样 S_j 仍是概率图（0~1），但显存占用随 C 的线性大张量被消掉，通常可避免 OOM。
"""

import os
import torch
import cv2
import numpy as np
import json
from pathlib import Path
from tqdm import tqdm
import argparse
import random
import re
from typing import Dict, List, Optional, Tuple

try:
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
except Exception:
    SegformerForSemanticSegmentation = None
    SegformerImageProcessor = None

DEFAULT_NUM = 3  # 生成的潜在势能图的数量，0表示全部，默认3
DEFAULT_ALPHA = 0.85
H_REAL_NPY_NAME = "H_real.npy"
H_REAL_PNG_NAME = "H_real.png"
H_REAL_META_NAME = "H_real_meta.json"


class RefinedGravityGenerator:
    def __init__(self, device: Optional[str] = None, sigma_dist: float = 15.0, blur_k: int = 31):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.sigma_dist = float(sigma_dist)
        self.blur_k = int(blur_k)

        self.processor = None
        self.model = None
        if SegformerForSemanticSegmentation is None or SegformerImageProcessor is None:
            print("未检测到transformers，改用HSV启发式语义权重(不使用SegFormer)。")
        else:
            try:
                print("正在加载语义分割模型...")
                self.processor = SegformerImageProcessor.from_pretrained("nvidia/segformer-b2-finetuned-ade-512-512")
                self.model = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b2-finetuned-ade-512-512").to(self.device)
                self.model.eval()
            except Exception as e:
                self.processor = None
                self.model = None
                print(f"SegFormer加载失败({type(e).__name__})，改用HSV启发式语义权重(不使用SegFormer)。")

        self.semantic_weights = {
            "pavement_like": [6, 11, 94, 121],
            "vegetation_like": [12, 17, 28, 105],
            "sand_like": [13, 46, 60],
            "forbidden": [21, 26, 61, 113],
        }
        self.allowed_class_ids = sorted(
            set(self.semantic_weights["pavement_like"] + self.semantic_weights["vegetation_like"] + self.semantic_weights["sand_like"])
        )

    def _hsv_weight(self, img_bgr: np.ndarray, scene_ids: Optional[List[int]]) -> np.ndarray:
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        lower_green = np.array([35, 43, 46])
        upper_green = np.array([77, 255, 255])
        green_mask = cv2.inRange(hsv, lower_green, upper_green)

        lower_blue = np.array([100, 43, 46])
        upper_blue = np.array([124, 255, 255])
        blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)

        h, w = img_bgr.shape[:2]
        weight_map = np.ones((h, w), dtype=np.float32)
        weight_map[green_mask > 0] *= 1.5
        weight_map[blue_mask > 0] *= 0.0

        if scene_ids is None:
            scene_ids = []
        scene_ids = [int(x) for x in scene_ids]
        if 6 in scene_ids:
            weight_map.fill(0.0)
            return weight_map
        if 5 in scene_ids:
            weight_map *= 1.2
        if 2 in scene_ids:
            weight_map *= 1.1
        if 3 in scene_ids:
            weight_map *= 1.15
        return np.clip(weight_map, 0.0, 1.0)

    def _semantic_probability_map(self, img_bgr: np.ndarray, scene_ids: Optional[List[int]]) -> np.ndarray:
        if scene_ids is None:
            scene_ids = []
        scene_ids = [int(x) for x in scene_ids]
        if 6 in scene_ids:
            h, w = img_bgr.shape[:2]
            return np.zeros((h, w), dtype=np.float32)

        if self.model is None or self.processor is None:
            return self._hsv_weight(img_bgr, scene_ids)

        h, w = img_bgr.shape[:2]
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=img_rgb, return_tensors="pt").to(self.device)

        with torch.inference_mode():
            if self.device.startswith("cuda"):
                autocast = torch.cuda.amp.autocast
                with autocast(dtype=torch.float16):
                    outputs = self.model(**inputs)
            else:
                outputs = self.model(**inputs)
            logits = outputs.logits  # (1, C, h0, w0)

            logits_f = logits.float()
            denom = torch.logsumexp(logits_f, dim=1)  # (1, h0, w0)
            allowed_logits = logits_f[:, self.allowed_class_ids, :, :]
            num = torch.logsumexp(allowed_logits, dim=1)  # (1, h0, w0)
            s_small = torch.exp(num - denom).clamp(0.0, 1.0)  # (1, h0, w0)

            s_up = torch.nn.functional.interpolate(
                s_small.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False
            )[0, 0]
            s_map = s_up.detach().cpu().numpy().astype(np.float32)

        if 5 in scene_ids:
            s_map *= 1.10
        if 2 in scene_ids:
            s_map *= 1.05
        if 3 in scene_ids:
            s_map *= 1.08

        return np.clip(s_map, 0.0, 1.0)

    def process_batch(
        self,
        bg_dir: Path,
        out_dir: Path,
        scene_info: Dict[str, List[int]],
        num: Optional[int],
        seed: int,
        clean_output: bool,
        alpha: float,
        h_real: Optional[np.ndarray],
    ):
        bg_path = Path(bg_dir)
        save_path = Path(out_dir)
        if clean_output:
            if save_path.exists():
                for p in save_path.glob("*_phi.png"):
                    try:
                        p.unlink()
                    except Exception:
                        pass
        save_path.mkdir(parents=True, exist_ok=True)

        img_list = []
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
            img_list.extend(list(bg_path.glob(ext)))
        img_list = sorted(set(img_list))
        if not img_list:
            raise FileNotFoundError(f"背景图目录下没有可用图片: {bg_path}")

        if num is not None:
            k = int(num)
            if k < 1:
                k = 1
            if k > len(img_list):
                k = len(img_list)
            rng = random.Random(int(seed))
            img_list = rng.sample(img_list, k=k)

        for img_p in tqdm(img_list, desc="生成势能图"):
            img_bgr = cv2.imread(str(img_p))
            if img_bgr is None:
                continue
            h, w = img_bgr.shape[:2]

            scene_ids = _parse_scene_ids_from_stem(img_p.stem)
            if scene_ids is None:
                scene_ids = scene_info.get(f"images/{img_p.name}".replace("\\", "/")) or scene_info.get(img_p.name.replace("\\", "/")) or []

            s_map = self._semantic_probability_map(img_bgr, scene_ids)
            if h_real is None:
                w_map = s_map
            else:
                h_real_resized = cv2.resize(h_real, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                h_real_resized = np.clip(h_real_resized, 0.0, 1.0)
                a = float(alpha)
                w_map = a * s_map + (1.0 - a) * h_real_resized

            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 100, 200)
            dist_map = cv2.distanceTransform(cv2.bitwise_not(edges), cv2.DIST_L2, 3)
            phi_raw = np.exp(-(dist_map**2) / (2 * self.sigma_dist**2))

            phi_final = phi_raw * w_map
            phi_final = cv2.normalize(phi_final, None, 0, 1, cv2.NORM_MINMAX)
            phi_final = cv2.GaussianBlur(phi_final, (self.blur_k, self.blur_k), 0)
            storage = (phi_final * 255).astype(np.uint8)
            cv2.imwrite(str(save_path / f"{img_p.stem}_phi.png"), storage)


def _parse_scene_ids_from_stem(stem: str) -> Optional[List[int]]:
    m = re.match(r"^bs(\d+)", stem)
    if not m:
        return None
    digits = m.group(1)
    if len(digits) % 2 != 0:
        return None
    scene_ids: List[int] = []
    for i in range(0, len(digits), 2):
        scene_ids.append(int(digits[i : i + 2]))
    return scene_ids


def _load_scene_info(ann_json: Path) -> Dict[str, List[int]]:
    if not ann_json.exists():
        return {}
    with ann_json.open("r", encoding="utf-8") as f:
        data = json.load(f)
    scene_by_img_id: Dict[int, List[int]] = {}
    for sa in data.get("scene_annotations", []):
        img_id = int(sa.get("image_id"))
        scene_by_img_id[img_id] = [int(x) for x in sa.get("background_ids", [])]
    out: Dict[str, List[int]] = {}
    for img in data.get("images", []):
        fn = str(img.get("file_name", "")).replace("\\", "/")
        if not fn:
            continue
        scene = scene_by_img_id.get(int(img.get("id")))
        if scene is None:
            continue
        out[fn] = scene
    return out


def _compute_h_real_from_cigar_org(cigar_ann_path: Path, grid_size: int = 256, sigma: float = 6.0) -> Optional[np.ndarray]:
    if not cigar_ann_path.exists():
        return None

    with cigar_ann_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    img_info: Dict[str, Tuple[int, int]] = {}
    for img in data.get("images", []):
        fn = str(img.get("file_name") or "")
        if not fn:
            continue
        w = int(img.get("width", 0)) if img.get("width") is not None else 0
        h = int(img.get("height", 0)) if img.get("height") is not None else 0
        if w > 0 and h > 0:
            img_info[fn] = (w, h)

    impulse = np.zeros((int(grid_size), int(grid_size)), dtype=np.float32)
    used = 0
    for ann in data.get("annotations", []):
        fn = str(ann.get("file_name") or "")
        bbox = ann.get("bbox")
        if (not fn) or (bbox is None) or (not isinstance(bbox, list)) or (len(bbox) < 4):
            continue
        wh = img_info.get(fn)
        if wh is None:
            continue
        w_img, h_img = wh
        x, y, bw, bh = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        cx = (x + bw * 0.5) / float(w_img)
        cy = (y + bh * 0.5) / float(h_img)
        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
            continue
        gx = int(round(cx * (grid_size - 1)))
        gy = int(round(cy * (grid_size - 1)))
        impulse[gy, gx] += 1.0
        used += 1

    if used == 0:
        return None

    blurred = cv2.GaussianBlur(impulse, (0, 0), float(sigma))
    if float(blurred.max()) > 0:
        blurred = blurred / float(blurred.max())
    return blurred.astype(np.float32)


def _load_cached_h_real(cache_dir: Path) -> Optional[np.ndarray]:
    npy_path = cache_dir / H_REAL_NPY_NAME
    if npy_path.exists():
        try:
            arr = np.load(str(npy_path))
            if isinstance(arr, np.ndarray) and arr.ndim == 2:
                return arr.astype(np.float32)
        except Exception:
            return None

    png_path = cache_dir / H_REAL_PNG_NAME
    if png_path.exists():
        img = cv2.imread(str(png_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        return (img.astype(np.float32) / 255.0)

    return None


def _save_cached_h_real(cache_dir: Path, h_real: np.ndarray, meta: Dict[str, object]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    h_real = np.clip(h_real.astype(np.float32), 0.0, 1.0)
    np.save(str(cache_dir / H_REAL_NPY_NAME), h_real)
    cv2.imwrite(str(cache_dir / H_REAL_PNG_NAME), (h_real * 255).astype(np.uint8))
    with (cache_dir / H_REAL_META_NAME).open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate refined potential maps with SegFormer (low-VRAM)")
    parser.add_argument("--bg_dir", type=str, default=None, help="背景图目录，默认2_backgroud/images")
    parser.add_argument("--out_dir", type=str, default=None, help="输出目录，默认2_backgroud/Seg_phi_images")
    parser.add_argument("--ann_json", type=str, default=None, help="2_backgroud/annotations_background.json路径(用于场景回退)")
    parser.add_argument("--num", type=int, default=DEFAULT_NUM, help="随机抽取数量；<=0表示全量")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", type=str, default=None, help="cuda/cpu，默认自动选择")
    parser.add_argument("--sigma_dist", type=float, default=15.0)
    parser.add_argument("--blur_k", type=int, default=31)
    parser.add_argument("--no_clean", action="store_true", help="不清空输出目录")
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help="融合权重alpha：W = alpha*S + (1-alpha)*H_real")
    parser.add_argument("--real_ann", type=str, default=None, help="用于统计H_real的真实数据标注JSON(默认1_cigarette_butt_png/cigar_org/cigar_annotations.json)")
    parser.add_argument("--real_sigma", type=float, default=6.0, help="H_real高斯核sigma(在grid坐标系下)")
    parser.add_argument("--real_grid", type=int, default=256, help="H_real统计网格大小")
    parser.add_argument("--no_real_prior", action="store_true", help="禁用H_real，只使用S_j")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    bg_dir = Path(args.bg_dir) if args.bg_dir else (repo_root / "2_backgroud" / "images")
    out_dir = Path(args.out_dir) if args.out_dir else (repo_root / "2_backgroud" / "Seg_phi_images")
    ann_json = Path(args.ann_json) if args.ann_json else (repo_root / "2_backgroud" / "annotations_background.json")

    scene_info = _load_scene_info(ann_json)
    num = int(args.num)
    num_arg: Optional[int] = None if num <= 0 else num

    h_real = None
    if not bool(args.no_real_prior):
        out_dir.mkdir(parents=True, exist_ok=True)
        h_real = _load_cached_h_real(out_dir)
        if h_real is not None:
            print(f"已加载缓存H_real: {out_dir / H_REAL_NPY_NAME}")
        else:
            real_ann = Path(args.real_ann) if args.real_ann else (repo_root / "1_cigarette_butt_png" / "cigar_org" / "cigar_annotations.json")
            h_real = _compute_h_real_from_cigar_org(real_ann, grid_size=int(args.real_grid), sigma=float(args.real_sigma))
            if h_real is not None:
                _save_cached_h_real(
                    out_dir,
                    h_real,
                    {
                        "grid_size": int(args.real_grid),
                        "sigma": float(args.real_sigma),
                        "source_annotations": str(real_ann),
                    },
                )
                print(f"已生成并缓存H_real: {out_dir / H_REAL_NPY_NAME}")

    generator = RefinedGravityGenerator(device=args.device, sigma_dist=float(args.sigma_dist), blur_k=int(args.blur_k))
    generator.process_batch(
        bg_dir,
        out_dir,
        scene_info,
        num=num_arg,
        seed=int(args.seed),
        clean_output=not bool(args.no_clean),
        alpha=float(args.alpha),
        h_real=h_real,
    )


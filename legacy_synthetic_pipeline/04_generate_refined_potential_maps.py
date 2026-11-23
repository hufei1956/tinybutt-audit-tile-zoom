"""
04_generate_refined_potential_maps.py

主要功能
1) 从 2_backgroud/images 读取背景图（可随机抽样）；
2) 生成“精细势能图/潜势图”(refined potential map, phi) 并保存到 2_backgroud/Seg_phi_images；
3) 势能 = 几何引力(边缘距离场的指数衰减) × 语义权重(场景语义分割/启发式)。

语义权重来源（两种模式，自动选择）
- SegFormer 模式：若 transformers + torch 后端可用，则用 SegFormer(ADE20K) 做语义分割并映射为权重图；
- HSV 退化模式：若 SegFormer 无法加载（环境缺少 transformers/torch 版本不匹配等），则用 HSV 颜色阈值近似：
  - 绿色(草地/植被)加权；蓝色(水面)置 0；并结合场景ID做全图缩放。

场景信息（scene_ids）来源（优先级）
1) 从文件名解析：bs0305_00001.jpg -> [3, 5]（两位一组）；
2) 回退读取 2_backgroud/annotations_background.json 的 scene_annotations。

输出说明
- 输出为 8-bit 灰度 PNG（0-255），文件名为 <原图stem>_phi.png；
- 默认每次运行会清空输出目录，避免重复执行导致输出累积（可用 --no_clean 关闭）。

与论文 3.3.1（Spatial Prior Extraction）的对应关系
- S_j = SegModel(B_j)
  - SegFormer 模式：由 SegFormer 的 softmax 概率得到“可放置类”的概率和，S_j ∈ [0,1]^{H×W}
  - HSV 模式：用颜色启发式近似生成 S_j（同样约束在 0~1）
- H_real:
  - 可选从真实训练数据（例如 1_cigarette_butt_png/cigar_org/cigar_annotations.json）统计得到，
    在归一化坐标系上做高斯核密度估计后再 resize 到 H×W。
- W_j(x,y) = α·S_j(x,y) + (1-α)·H_real(x,y)
  - 若启用 real prior，则在脚本中计算/加载 H_real 并按 α 做线性融合。
  - 若未启用，则默认退化为 W_j = S_j。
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
import shutil
from typing import Dict, List, Optional, Tuple
try:
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
except Exception:
    SegformerForSemanticSegmentation = None
    SegformerImageProcessor = None

DEFAULT_NUM = 10000
DEFAULT_ALPHA = 0.85
H_REAL_NPY_NAME = "H_real.npy"
H_REAL_PNG_NAME = "H_real.png"
H_REAL_META_NAME = "H_real_meta.json"

class RefinedGravityGenerator:
    def __init__(self, device: Optional[str] = None, sigma_dist: float = 15.0, blur_k: int = 31):
        """
        初始化精细势能图生成器。

        device:
            推理设备，默认自动选择（有CUDA用cuda，否则cpu）。
        sigma_dist:
            距离场转势能时的衰减尺度；越大表示离边缘更远也能保持一定势能。
        blur_k:
            最终势能图高斯平滑的核大小（必须为奇数）；越大越平滑。
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.sigma_dist = float(sigma_dist)
        self.blur_k = int(blur_k)
        # 1. 加载 SegFormer (ADE20K 预训练)
        # nvidia/segformer-b2 版本在 5090 上推理极快且精度足够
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

        # 2. 定义 ADE20K 到 TACO 权重映射
        # 这里定义了哪些类是“吸附区”，哪些是“禁区”
        # ADE20K 映射参考: 6:road, 12:grass, 13:earth/sand, 21:water, 94:pavement
        self.semantic_weights = {
            "pavement_like": [6, 11, 94, 121], # 道路、人行道
            "vegetation_like": [12, 17, 28, 105], # 草地、森林
            "sand_like": [13, 46, 60], # 沙地、泥土
            "forbidden": [21, 26, 61, 113] # 水、游泳池、河流
        }
        self.allowed_class_ids = sorted(
            set(self.semantic_weights["pavement_like"] + self.semantic_weights["vegetation_like"] + self.semantic_weights["sand_like"])
        )

    def _hsv_weight(self, img_bgr: np.ndarray, scene_ids: Optional[List[int]]) -> np.ndarray:
        """
        HSV 启发式语义权重（SegFormer 不可用时的退化策略）。

        - 绿色区域提升权重（更可能出现烟头，如草地/植被）
        - 蓝色区域置 0（水面禁止放置）
        - 根据 scene_ids 做全图缩放（例如含 Water 场景直接清零）
        """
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
        """
        生成 S_j ∈ [0,1]^{H×W} 的“可放置概率图”。

        - SegFormer 可用时：从 softmax 概率图中取可放置类的概率和；
        - 否则退化为 HSV 启发式（同样会裁剪到 0~1）。
        """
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
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits

        upsampled_logits = torch.nn.functional.interpolate(
            logits, size=(h, w), mode='bilinear', align_corners=False
        )
        probs = torch.softmax(upsampled_logits, dim=1)
        allowed = probs[:, self.allowed_class_ids, :, :].sum(dim=1)[0]
        s_map = allowed.detach().cpu().numpy().astype(np.float32)

        if 5 in scene_ids:
            s_map *= 1.10
        if 2 in scene_ids:
            s_map *= 1.05
        if 3 in scene_ids:
            s_map *= 1.08

        return np.clip(s_map, 0.0, 1.0)

    def get_calibrated_weight(self, seg_map: np.ndarray, scene_ids: Optional[List[int]]):
        """
        将 SegFormer 的像素级类别图(seg_map)映射为语义权重图。

        规则：
        - 根据场景ID增强某些“更可能出现烟头”的地表类型（路面/草地/泥土等）
        - 统一将 forbidden 类别（水、泳池、河流等）置 0
        - 若 scene_ids 含 6(Water)，则整图置 0
        """
        h, w = seg_map.shape
        weight_map = np.ones((h, w), dtype=np.float32)

        if scene_ids is None:
            scene_ids = []
        scene_ids = [int(x) for x in scene_ids]

        if 6 in scene_ids:
            weight_map.fill(0.0)
            return weight_map

        for scene_id in sorted(set(scene_ids)):
            if scene_id == 5:
                for cid in self.semantic_weights["vegetation_like"]:
                    m = seg_map == cid
                    weight_map[m] = np.maximum(weight_map[m], 2.0)
            elif scene_id == 2:
                for cid in self.semantic_weights["pavement_like"]:
                    m = seg_map == cid
                    weight_map[m] = np.maximum(weight_map[m], 1.5)
            elif scene_id == 3:
                for cid in self.semantic_weights["sand_like"]:
                    m = seg_map == cid
                    weight_map[m] = np.maximum(weight_map[m], 1.8)

        # 统一禁止区（无论什么场景，识别为水的区域权重降为0）
        for cid in self.semantic_weights["forbidden"]:
            weight_map[seg_map == cid] = 0.0
            
        return weight_map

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
        """
        批量处理背景图并保存势能图。

        bg_dir:
            输入图片目录（例如 2_backgroud/images）
        out_dir:
            输出势能图目录（例如 2_backgroud/Seg_phi_images）
        scene_info:
            file_name -> scene_ids 的映射（来自 annotations_background.json）
        num/seed:
            可选随机抽样数量与随机种子；num=None 表示全量
        clean_output:
            True 时清空输出目录以避免累积
        alpha / h_real:
            论文式融合：W_j = alpha*S_j + (1-alpha)*H_real
            - h_real 为 None 时，退化为 W_j = S_j
        """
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
            # A. 读取原图
            img_bgr = cv2.imread(str(img_p))
            if img_bgr is None: continue
            h, w = img_bgr.shape[:2]

            # C. 场景 ID 校准
            # 假设你的文件名是以场景ID开头的，如 bs02_xxx.jpg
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

            # D. 高分辨率几何分析 (边缘距离场)
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 100, 200)
            dist_map = cv2.distanceTransform(cv2.bitwise_not(edges), cv2.DIST_L2, 3)
            # 物理启发：指数衰减模拟短程引力
            phi_raw = np.exp(-(dist_map**2) / (2 * self.sigma_dist**2))

            # E. 融合与保存
            phi_final = phi_raw * w_map
            phi_final = cv2.normalize(phi_final, None, 0, 1, cv2.NORM_MINMAX)
            phi_final = cv2.GaussianBlur(phi_final, (self.blur_k, self.blur_k), 0)
            storage = (phi_final * 255).astype(np.uint8)
            
            # 存为无损PNG灰度图，减小体积且保留精度
            cv2.imwrite(str(save_path / f"{img_p.stem}_phi.png"), storage)


def _parse_scene_ids_from_stem(stem: str) -> Optional[List[int]]:
    """
    从文件名提取场景ID列表。

    约定：文件名形如 bs0305_00001.jpg，则返回 [3, 5]（两位一组）。
    若不符合约定则返回 None。
    """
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
    """
    从 COCO 风格的 annotations_background.json 读取场景映射。

    返回：
        key: images/xxx.jpg（与 COCO images.file_name 对齐）
        value: background_ids（场景ID列表）
    """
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


def _compute_h_real_from_cigar_org(
    cigar_ann_path: Path,
    grid_size: int = 256,
    sigma: float = 6.0,
) -> Optional[np.ndarray]:
    """
    从真实训练数据统计 H_real（归一化坐标系下的经验分布）。

    近似实现（与公式等价的卷积形式）：
    1) 在固定网格上为每个真实目标中心点打一个脉冲；
    2) 对脉冲图做 GaussianBlur，相当于对每个点加一个高斯核 K_σ；
    3) 归一化到 [0,1]。

    cigar_annotations.json 使用 split_cigarbutt.py 生成，包含：
    - images: 每张图的 width/height
    - annotations: 每个烟头目标的 bbox（用于计算中心点）
    """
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
    """
    命令行入口：生成势能图。

    默认：
    - 输入：2_backgroud/images
    - 输出：2_backgroud/Seg_phi_images
    - 场景回退：2_backgroud/annotations_background.json
    """
    parser = argparse.ArgumentParser(description="Generate refined potential maps with SegFormer")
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

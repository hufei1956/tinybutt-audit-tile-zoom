"""
04_Semantic_Gravity_Field.py

主要功能
1) 从 2_backgroud/images 随机抽取若干张背景图；
2) 对每张图生成“势能图/潜势图”(potential map, phi)：值越大表示越适合放置前景目标；
3) 将势能图保存到 2_backgroud/easy_phi_images（灰度 PNG，0-255）。

势能图生成思路（轻量版本，便于快速实验）
- 几何启发：对图像做 Canny 边缘，使用 distanceTransform 得到“离边缘的距离场”，再做指数衰减形成势能；
- 语义启发：用 HSV 颜色阈值粗略识别草地/水面，对势能加权（草地更强，水面置 0）；
- 场景先验：从文件名 bsXX 或 annotations_background.json 的 scene_annotations 获取场景 ID，并对全图再做权重缩放（Water=0）。

说明
- 该脚本不依赖深度学习模型，适合在没有 transformers/torch 的机器上直接跑通流程；
- 若后续要更精细的语义分割，可在 get_semantic_mask() 中替换为真实分割模型输出。
"""

import cv2
import numpy as np
import os
from pathlib import Path
import argparse
import json
import random
import re
import shutil
from typing import Any, Dict, List, Optional, Tuple

class GravityFieldGenerator:
    def __init__(self, blur_k=15, sigma_dist=10, scene_weights: Optional[Dict[int, float]] = None):
        """
        初始化势能图生成器。

        blur_k:
            最终势能图高斯平滑的核大小（必须是奇数）；越大越“平滑/扩散”。
        sigma_dist:
            距离场转势能时的衰减尺度；越大表示离边缘更远也能保持一定势能。
        scene_weights:
            场景ID -> 全图缩放权重的映射（例如 Water=0 禁止放置）。
        """
        self.blur_k = blur_k
        self.sigma_dist = sigma_dist
        self.scene_weights = scene_weights or {}

    def get_semantic_mask(self, img, scene_ids: Optional[List[int]] = None):
        """
        生成“语义权重图”(semantic mask)，用于对几何势能进行乘性加权。

        当前实现为轻量启发式（HSV 颜色阈值）：
        - 草地/植被（绿色）权重更高；
        - 水面（蓝色）权重为 0，表示禁止放置；
        - 若提供 scene_ids，则基于 scene_weights 对整张图再做缩放。

        若需要更专业的语义分割，可将本方法替换为模型推理得到的像素级类别，再映射到权重图。
        """
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        
        # 识别绿色区域 (草地) -> 增加权重
        lower_green = np.array([35, 43, 46])
        upper_green = np.array([77, 255, 255])
        green_mask = cv2.inRange(hsv, lower_green, upper_green)
        
        # 识别蓝色区域 (水面) -> 降低权重
        lower_blue = np.array([100, 43, 46])
        upper_blue = np.array([124, 255, 255])
        blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)
        
        # 初始化权重图 (默认为1.0)
        s_mask = np.ones(img.shape[:2], dtype=np.float32)
        s_mask[green_mask > 0] *= 1.5  # 草地引力更强
        s_mask[blue_mask > 0] *= 0.0   # 水面禁止放置

        if scene_ids:
            w = 1.0
            for sid in sorted(set(int(x) for x in scene_ids)):
                w *= float(self.scene_weights.get(sid, 1.0))
            s_mask *= w
        
        return s_mask

    def generate(self, img_path, save_path=None, scene_ids: Optional[List[int]] = None):
        """
        为单张图片生成势能图（phi）。

        步骤
        1) Canny 边缘：得到几何结构线索；
        2) 距离变换：计算每个像素到“最近边缘”的距离；
        3) 指数衰减：将距离场映射为 0-1 的势能（靠近边缘更高）；
        4) 语义加权：乘以 get_semantic_mask() 的权重图；
        5) 归一化 + 高斯平滑：输出更连续的“偏移空间”。

        save_path 不为空时，会保存为 8-bit 灰度 PNG（0-255）。
        """
        img = cv2.imread(str(img_path))
        if img is None: return None
        
        # 1. 特征提取: Canny边缘
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 100, 200)
        
        # 2. 距离变换
        # 注意：distanceTransform 计算的是到 0(黑) 的距离，所以要反转 edges
        edges_inv = cv2.bitwise_not(edges)
        dist_map = cv2.distanceTransform(edges_inv, cv2.DIST_L2, 3)
        
        # 3. 势能转化 (使用指数衰减)
        phi_raw = np.exp(-(dist_map**2) / (2 * self.sigma_dist**2))
        
        # 4. 语义加权
        s_mask = self.get_semantic_mask(img, scene_ids=scene_ids)
        phi_weighted = phi_raw * s_mask
        
        # 5. 归一化与平滑
        # 归一化到 0-1
        phi_norm = cv2.normalize(phi_weighted, None, 0, 1, cv2.NORM_MINMAX)
        # 高斯模糊提供自然的“偏移空间”
        phi_final = cv2.GaussianBlur(phi_norm, (self.blur_k, self.blur_k), 0)
        
        if save_path:
            # 存为 8-bit 图像 (0-255)
            storage_map = (phi_final * 255).astype(np.uint8)
            cv2.imwrite(str(save_path), storage_map)
            
        return phi_final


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


def _load_scene_map(annotations_path: Path) -> Dict[str, List[int]]:
    """
    从 COCO 风格的 annotations_background.json 读取场景映射。

    返回：
        key: images/xxx.jpg（与 COCO images.file_name 对齐）
        value: background_ids（场景ID列表）
    """
    if not annotations_path.exists():
        return {}
    with annotations_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    scene_by_img_id: Dict[int, List[int]] = {}
    for sa in data.get("scene_annotations", []):
        img_id = int(sa.get("image_id"))
        scene_by_img_id[img_id] = [int(x) for x in sa.get("background_ids", [])]
    scene_by_file: Dict[str, List[int]] = {}
    for img in data.get("images", []):
        fn = str(img.get("file_name", "")).replace("\\", "/")
        if not fn:
            continue
        scene = scene_by_img_id.get(int(img.get("id")))
        if scene is None:
            continue
        scene_by_file[fn] = scene
    return scene_by_file


def _clean_dir(dir_path: Path) -> None:
    """
    清空并重建输出目录。

    这样每次运行都能得到“干净的结果集”，避免重复执行导致输出累积。
    """
    if dir_path.exists():
        shutil.rmtree(dir_path)
    dir_path.mkdir(parents=True, exist_ok=True)

def main():
    """
    命令行入口：随机抽取若干背景图并生成势能图。

    默认：
    - 输入：2_backgroud/images
    - 输出：2_backgroud/easy_phi_images
    - 场景回退：2_backgroud/annotations_background.json
    """
    parser = argparse.ArgumentParser(description="Generate potential maps for sampled background images")
    parser.add_argument("--bg_dir", type=str, default=None, help="背景图目录，默认2_backgroud/images")
    parser.add_argument("--out_dir", type=str, default=None, help="势能图输出目录，默认2_backgroud/easy_phi_images")
    parser.add_argument("--ann_json", type=str, default=None, help="annotations_background.json路径，默认2_backgroud/annotations_background.json")
    parser.add_argument("--num", type=int, default=3, help="随机抽取图片数量")
    parser.add_argument("--seed", type=int, default=2026, help="随机种子")
    parser.add_argument("--blur_k", type=int, default=31)
    parser.add_argument("--sigma_dist", type=float, default=15.0)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    bg_dir = Path(args.bg_dir) if args.bg_dir else (repo_root / "2_backgroud" / "images")
    out_dir = Path(args.out_dir) if args.out_dir else (repo_root / "2_backgroud" / "easy_phi_images")
    ann_json = Path(args.ann_json) if args.ann_json else (repo_root / "2_backgroud" / "annotations_background.json")

    scene_by_file = _load_scene_map(ann_json)
    scene_weights = {
        0: 0.8,
        1: 1.0,
        2: 1.2,
        3: 1.0,
        4: 1.3,
        5: 1.15,
        6: 0.0,
        7: 1.0,
    }

    _clean_dir(out_dir)
    gen = GravityFieldGenerator(blur_k=int(args.blur_k), sigma_dist=float(args.sigma_dist), scene_weights=scene_weights)

    if not bg_dir.exists():
        raise FileNotFoundError(f"找不到背景图目录: {bg_dir}")

    img_files = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
        img_files.extend(list(bg_dir.glob(ext)))
    img_files = sorted(set(img_files))
    if not img_files:
        raise FileNotFoundError(f"背景图目录下没有可用图片: {bg_dir}")

    num = int(args.num)
    if num < 1:
        num = 1
    if num > len(img_files):
        num = len(img_files)
    rng = random.Random(int(args.seed))
    chosen = rng.sample(img_files, k=num)

    for img_file in chosen:
        scene_ids = _parse_scene_ids_from_stem(img_file.stem)
        if scene_ids is None:
            key = f"images/{img_file.name}".replace("\\", "/")
            scene_ids = scene_by_file.get(key)

        save_file = out_dir / f"{img_file.stem}_phi.png"
        phi = gen.generate(img_file, save_file, scene_ids=scene_ids)
        if phi is None:
            continue
        print(json.dumps({"img": img_file.name, "scene_ids": scene_ids, "phi": str(save_file)}, ensure_ascii=False))

if __name__ == "__main__":
    main()

"""
05_advanced_thomas_synthesis.py

主要功能
- 基于 2_backgroud/Seg_phi_images 下的势能图（空间先验 W_j），使用 Thomas cluster process（Thomas 簇过程）在背景图上生成烟头聚类分布；
- 从 1_cigarette_butt_png/cigar_butt_material 随机抽取烟头 PNG（带 alpha），按采样点位置进行旋转、缩放并 alpha 融合；
- 生成合成图片保存到 3_Synthesis/image；
- 同步生成 COCO 风格标注文件 3_Synthesis/annotations_synthe.json，包含每张合成图的 bbox 与 polygon segmentation。

输入/输出约定（当前实现）
- 背景图：2_backgroud/images/<bg_stem>.(jpg/png/...)
- 势能图：2_backgroud/Seg_phi_images/<bg_stem>_phi.png（排除 H_real.*）
- 烟头素材：1_cigarette_butt_png/cigar_butt_material/*.png（RGBA）
- 输出图片：3_Synthesis/image/<bg_stem>_synth_###.png
- 输出标注：3_Synthesis/annotations_synthe.json

与论文 3.3.2 Thomas Cluster Process 的对应关系（离散化实现）
- 强度函数：λ(x,y)=λ0·W_j(x,y)
- 父点数：N_p ~ Poisson(∑_x∑_y λ(x,y))（将积分用像素网格求和近似）
- 父点位置：P_i ~ λ/∑λ（实现为对 W_j 归一化后采样）
- 子点数：C_i ~ Poisson(μ)
- 子点位置：O_ij ~ N(P_i, σ_cluster^2 I)
"""

import cv2
import numpy as np
import os
import random
import json
from pathlib import Path
from tqdm import tqdm

DEFAULT_N = 2  # 当 DEFAULT_POOL_SIZE=0 时：每张势能图生成 DEFAULT_N 张合成图（总数≈势能图数量×DEFAULT_N）
DEFAULT_MIN_BUTTS = 1  # 每张合成图最少放置烟头个数
DEFAULT_MAX_BUTTS = 3  # 每张合成图最多放置烟头个数
DEFAULT_POOL_SIZE = 8000  # 总生成张数（候选池大小）。>0 时严格按该数量生成；=0 时走“势能图数量×DEFAULT_N”的模式
DEFAULT_SHARD_SIZE = 1000  # 分包输出：每个 shard 目录存放的图片数量（例如 8000 张约分成 8 个 shard）
DEFAULT_ENABLE_POISSON_BLENDING = False  # 泊松融合开关（seamlessClone）；更自然但更慢
DEFAULT_ENABLE_PHOTOMETRIC_ALIGNMENT = False  # 光度对齐开关（gain/beta 亮度匹配）；默认关闭
DEFAULT_IOU_THRESH = 0.1  # 碰撞检测阈值：新目标与已放置目标 bbox 的 IoU 超过该值则丢弃
DEFAULT_MIN_INTER_AREA = 50.0  # 碰撞检测阈值：重叠像素面积超过该值也判为碰撞（辅助 IoU）
DEFAULT_BG_PATCH_SIZE = 50  # 光度对齐时使用的背景邻域边长（像素），例如 50 表示取 50×50 邻域
DEFAULT_BETA_RANGE = (-10.0, 10.0)  # 光度对齐的亮度偏移噪声范围（beta）
DEFAULT_SIZE_MIN = 32  # 烟头目标最小尺寸（像素，原图尺度下）
DEFAULT_SIZE_MAX = 96  # 烟头目标最大尺寸（像素，原图尺度下）

DEFAULT_REAL_ANN_PATH = "1_cigarette_butt_png/cigar_org/cigar_annotations.json"


class ThomasProcessSynthesizer:
    """
    Thomas 簇过程驱动的烟头合成器。

    负责：
    - 从势能图采样聚类点（父点/子点）；
    - 将烟头素材叠加到背景图；
    - 输出合成图与 COCO 标注。
    """
    def __init__(self, cig_dir, bg_dir, phi_dir, out_dir):
        """
        初始化合成器并设置 Thomas 过程与输出路径。

        参数：
        - cig_dir: 烟头 RGBA PNG 素材目录
        - bg_dir: 背景图目录
        - phi_dir: 势能图目录（W_j 或其离散表示）
        - out_dir: 输出目录（包含 image/ 与 annotations_synthe.json）

        关键超参（对应论文 3.3.2）：
        - threshold/temperature: 对势能图做阈值与温度重标定，得到更“尖锐”的 W_j
        - mu_children: 每个簇的期望子点数 μ
        - sigma_base: 子点扩散尺度 σ_cluster（实现中会随 y 做尺度变化）
        - expected_parents: 控制父点数量的整体密度（近似对应 λ0 的作用）
        """
        self.cig_paths = list(Path(cig_dir).glob("*.png"))
        self.bg_dir = Path(bg_dir)
        self.phi_dir = Path(phi_dir)
        self.out_dir = Path(out_dir)

        self.threshold = 40
        self.temperature = 0.8
        self.mu_children = 4
        self.sigma_base = 30
        self.expected_parents = 1.2
        self.max_candidates = 200

        out_img_dir = self.out_dir / "image"
        out_img_dir.mkdir(parents=True, exist_ok=True)

        self._cig_index = self._build_cig_size_index(self.cig_paths)
        self._size_mu, self._size_sigma = self._estimate_size_distribution(Path(DEFAULT_REAL_ANN_PATH))

    def get_refined_phi(self, phi_img):
        """
        将势能图转换为可采样的离散概率分布 W_j(x,y)。

        步骤：
        1) 阈值化：过滤低势能噪声区；
        2) 温度缩放：T<1 时使分布更集中（更偏向高势能区）；
        3) 归一化：返回 sum=1 的概率分布，用于后续父点位置采样。
        """
        phi = phi_img.astype(np.float32)
        # 1. 阈值化：低于此值的区域不产生父点（物理禁区）
        phi[phi < self.threshold] = 0
        
        # 2. 温度调节：P = exp(log(phi)/T)，增强高势能区的吸引力
        if self.temperature != 1.0:
            phi = np.power(phi + 1e-6, 1.0 / self.temperature)
        
        s = float(phi.sum())
        if s <= 0:
            return np.full_like(phi, 1.0 / float(phi.size), dtype=np.float32)
        return (phi / s).astype(np.float32)

    def _build_cig_size_index(self, cig_paths):
        items = []
        for p in cig_paths:
            img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if img is None or img.ndim != 3 or img.shape[2] != 4:
                continue
            h, w = img.shape[:2]
            base = int(max(h, w))
            if base <= 0:
                continue
            items.append({"path": p, "base_size": base})
        items.sort(key=lambda x: x["base_size"])
        return items

    def _estimate_size_distribution(self, ann_path: Path):
        if not ann_path.exists():
            return 24.0, 10.0
        try:
            data = json.load(ann_path.open("r", encoding="utf-8"))
        except Exception:
            return 24.0, 10.0
        sizes = []
        for ann in data.get("annotations", []):
            bbox = ann.get("bbox")
            if not isinstance(bbox, list) or len(bbox) < 4:
                continue
            bw = float(bbox[2])
            bh = float(bbox[3])
            s = float(max(bw, bh))
            if s > 1:
                sizes.append(s)
        if not sizes:
            return 24.0, 10.0
        mu = float(np.mean(sizes))
        sigma = float(np.std(sizes))
        sigma = max(1.0, sigma)
        return mu, sigma

    def _sample_target_size(self, rel_y: float) -> int:
        rel = float(np.clip(rel_y, 0.0, 1.0))
        mean_s = float(DEFAULT_SIZE_MIN + rel * (DEFAULT_SIZE_MAX - DEFAULT_SIZE_MIN))
        sigma_s = max(2.0, 0.08 * mean_s)
        s = float(np.random.normal(mean_s, sigma_s))
        s = float(np.clip(s, DEFAULT_SIZE_MIN, DEFAULT_SIZE_MAX))
        return int(round(s))

    def _pick_cig_by_size(self, target_size: int):
        if not self._cig_index:
            return random.choice(self.cig_paths)
        sizes = [it["base_size"] for it in self._cig_index]
        import bisect

        pos = bisect.bisect_left(sizes, int(target_size))
        cand = []
        if 0 <= pos < len(self._cig_index):
            cand.append(self._cig_index[pos])
        if 0 <= pos - 1 < len(self._cig_index):
            cand.append(self._cig_index[pos - 1])
        best = min(cand, key=lambda x: abs(int(x["base_size"]) - int(target_size)))
        return best["path"]

    def sample_thomas_points(self, phi_img, desired_points: int):
        """
        Thomas Cluster Process 采样，得到用于放置烟头的坐标点（像素坐标）。

        论文对应（离散近似）：
        - W_j: 由 get_refined_phi 得到的离散概率分布
        - λ(x,y)=λ0·W_j(x,y)
        - N_p ~ Poisson(∑λ)：父点数量
        - P_i ~ W_j：父点位置（按概率采样）
        - C_i ~ Poisson(μ)：子点个数
        - O_ij ~ N(P_i, σ_cluster^2 I)：子点位置

        实现细节：
        - 子点扩散尺度会随 y 改变（模拟透视：远处扩散更小/近处更大）
        - 额外加入局部爬坡：在小窗口内移动到更高势能点，模拟“滑入缝隙/落在更合理位置”
        """
        h, w = phi_img.shape
        w_map = self.get_refined_phi(phi_img)

        w_sum = float(w_map.sum())
        lam0 = float(self.expected_parents) / max(w_sum, 1e-9)
        lam = lam0 * w_map
        expected_np = float(lam.sum())
        num_parents = int(np.random.poisson(expected_np))
        num_parents = max(1, min(num_parents, 5))

        candidates = []

        indices = np.random.choice(h * w, size=num_parents, p=w_map.flatten())
        for idx in indices:
            py, px = divmod(idx, w)
            num_children = np.random.poisson(self.mu_children)
            depth_scale = (py / h)
            sigma = float(self.sigma_base * (0.5 + 0.5 * depth_scale))

            for _ in range(int(num_children)):
                child = self._sample_child_point(phi_img, parent_x=int(px), parent_y=int(py), sigma=sigma)
                if child is None:
                    continue
                cx, cy = child
                candidates.append({"parent": (int(px), int(py)), "sigma": sigma, "x": int(cx), "y": int(cy)})

                if len(candidates) >= self.max_candidates:
                    break
            if len(candidates) >= self.max_candidates:
                break

        if not candidates:
            idx = int(np.random.choice(h * w, size=1, p=w_map.flatten())[0])
            py, px = divmod(idx, w)
            candidates = [{"parent": (int(px), int(py)), "sigma": float(self.sigma_base), "x": int(px), "y": int(py)}]

        random.shuffle(candidates)
        return candidates

    def _sample_child_point(self, phi_img, parent_x: int, parent_y: int, sigma: float):
        h, w = phi_img.shape
        cx = int(np.random.normal(parent_x, float(sigma)))
        cy = int(np.random.normal(parent_y, float(sigma)))
        cx, cy = int(np.clip(cx, 0, w - 1)), int(np.clip(cy, 0, h - 1))

        win = 5
        y_min, y_max = max(0, cy - win), min(h, cy + win + 1)
        x_min, x_max = max(0, cx - win), min(w, cx + win + 1)
        local_phi = phi_img[y_min:y_max, x_min:x_max]
        if local_phi.size <= 0:
            return None
        rel_y, rel_x = np.unravel_index(int(np.argmax(local_phi)), local_phi.shape)
        refined_x, refined_y = x_min + int(rel_x), y_min + int(rel_y)
        return int(refined_x), int(refined_y)

    def _bbox_from_center(self, cx: int, cy: int, size: int, w: int, h: int):
        half = max(1, int(round(size / 2)))
        x1 = int(cx - half)
        y1 = int(cy - half)
        x2 = int(cx + half)
        y2 = int(cy + half)
        if x1 < 0 or y1 < 0 or x2 >= w or y2 >= h:
            return None
        return [x1, y1, x2, y2]

    def _iou_xyxy(self, a, b) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)
        iw = max(0, ix2 - ix1)
        ih = max(0, iy2 - iy1)
        inter = float(iw * ih)
        if inter <= 0:
            return 0.0
        area_a = float(max(0, ax2 - ax1) * max(0, ay2 - ay1))
        area_b = float(max(0, bx2 - bx1) * max(0, by2 - by1))
        union = max(1e-6, area_a + area_b - inter)
        return float(inter / union)

    def _collides(self, box, occupied, iou_thresh: float, min_inter_area: float) -> bool:
        for ob in occupied:
            ax1, ay1, ax2, ay2 = box
            bx1, by1, bx2, by2 = ob
            ix1 = max(ax1, bx1)
            iy1 = max(ay1, by1)
            ix2 = min(ax2, bx2)
            iy2 = min(ay2, by2)
            iw = max(0, ix2 - ix1)
            ih = max(0, iy2 - iy1)
            inter = float(iw * ih)
            if inter > float(min_inter_area):
                return True
            if self._iou_xyxy(box, ob) > float(iou_thresh):
                return True
        return False

    def _extract_bg_patch(self, bg_img, cx: int, cy: int, size: int):
        h, w = bg_img.shape[:2]
        half = max(1, int(round(size / 2)))
        x1 = max(0, int(cx - half))
        y1 = max(0, int(cy - half))
        x2 = min(w, int(cx + half))
        y2 = min(h, int(cy + half))
        if x2 <= x1 or y2 <= y1:
            return None
        return bg_img[y1:y2, x1:x2]

    def _adjust_lighting(self, bg_patch, cig_rgba):
        if bg_patch is None:
            return cig_rgba, 1.0, 0.0
        bg_gray = cv2.cvtColor(bg_patch, cv2.COLOR_BGR2GRAY)
        bg_mean = float(np.mean(bg_gray))

        alpha = cig_rgba[:, :, 3] > 0
        if not np.any(alpha):
            return cig_rgba, 1.0, 0.0
        cig_rgb = cig_rgba[:, :, :3]
        cig_mean = float(np.mean(cig_rgb[alpha]))

        gain = bg_mean / (cig_mean + 1e-6)
        beta = float(random.uniform(float(DEFAULT_BETA_RANGE[0]), float(DEFAULT_BETA_RANGE[1])))

        adj = cig_rgba.astype(np.float32)
        adj[:, :, :3] *= float(gain)
        adj[:, :, :3] += float(beta)
        adj = np.clip(adj, 0, 255).astype(np.uint8)
        return adj, float(gain), float(beta)

    def apply_advanced_blending(self, bg_img, cig_img, x, y, size):
        """
        将单个烟头 RGBA 素材叠加到背景图，并返回标注信息。

        功能：
        - 对烟头做随机旋转；
        - 按 size 控制缩放（使用 INTER_AREA 以保留小目标细节）；
        - 使用 alpha 通道进行融合；
        - 从 alpha mask 提取外轮廓，生成 polygon segmentation；
        - 同时生成 bbox（COCO xywh）与面积 area。

        返回：
        - None：表示放置失败（越界或太小）
        - dict：包含 bbox_xyxy / bbox_xywh / segmentation / area
        """
        h_orig, w_orig = cig_img.shape[:2]
        
        angle = random.uniform(0, 360)
        M = cv2.getRotationMatrix2D((w_orig/2, h_orig/2), angle, 1.0)
        cig_rotated = cv2.warpAffine(cig_img, M, (w_orig, h_orig), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0,0))

        # 亚像素缩放：使用 INTER_AREA 保持小目标的边缘特征
        scale = size / max(h_orig, w_orig)
        new_w, new_h = int(w_orig * scale), int(h_orig * scale)
        if new_w < 4 or new_h < 4: return None # 太小则舍弃
        
        cig_final = cv2.resize(cig_rotated, (new_w, new_h), interpolation=cv2.INTER_AREA)

        # 叠合坐标
        x1, y1 = int(x - new_w/2), int(y - new_h/2)
        x2, y2 = x1 + new_w, y1 + new_h
        
        if x1 < 0 or y1 < 0 or x2 >= bg_img.shape[1] or y2 >= bg_img.shape[0]:
            return None

        overlay_rgb = cig_final[:, :, :3]
        alpha = cig_final[:, :, 3]
        alpha_f = (alpha.astype(np.float32) / 255.0)[:, :, None]
        bg_img[y1:y2, x1:x2] = (1.0 - alpha_f) * bg_img[y1:y2, x1:x2] + alpha_f * overlay_rgb

        if bool(DEFAULT_ENABLE_POISSON_BLENDING):
            merged = self.seamless_merge(bg_img, cig_final, x_center=int(x), y_center=int(y))
            if merged is not None:
                bg_img[:, :, :] = merged
        
        mask = (alpha > 0).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        segmentation = []
        area = 0.0
        for cnt in contours:
            if cnt is None or len(cnt) < 3:
                continue
            a = float(cv2.contourArea(cnt))
            if a <= 1.0:
                continue
            area += a
            pts = cnt.reshape(-1, 2).astype(float)
            pts[:, 0] += float(x1)
            pts[:, 1] += float(y1)
            poly = pts.reshape(-1).tolist()
            if len(poly) >= 6:
                segmentation.append(poly)

        bbox_xywh = [float(x1), float(y1), float(new_w), float(new_h)]
        if not segmentation:
            segmentation = [[float(x1), float(y1), float(x2), float(y1), float(x2), float(y2), float(x1), float(y2)]]
            area = float(new_w * new_h)

        return {
            "bbox_xyxy": [int(x1), int(y1), int(x2), int(y2)],
            "bbox_xywh": bbox_xywh,
            "segmentation": segmentation,
            "area": float(area),
            "meta": {
                "angle": float(angle),
            },
        }

    def seamless_merge(self, bg_img, cig_rgba, x_center: int, y_center: int):
        mask = cig_rgba[:, :, 3]
        src = cig_rgba[:, :, :3]
        center = (int(x_center), int(y_center))
        try:
            merged = cv2.seamlessClone(src, bg_img, mask, center, cv2.MIXED_CLONE)
            return merged
        except Exception:
            return None

    def _find_background_for_phi(self, phi_path: Path) -> Path:
        """
        根据势能图文件名反查对应背景图路径。

        约定：
        - 势能图：<stem>_phi.png
        - 背景图：<stem>.jpg/.png/...（自动尝试多种后缀）
        """
        stem = phi_path.stem
        if stem.endswith("_phi"):
            stem = stem[: -len("_phi")]
        for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
            p = self.bg_dir / f"{stem}{ext}"
            if p.exists():
                return p
        return self.bg_dir / f"{stem}.jpg"

    def run(self):
        """
        主流程：遍历 phi_dir 下所有势能图，为每张背景生成 DEFAULT_N 张合成图。

        流程：
        1) 扫描势能图（排除 H_real.*）；
        2) 对每张势能图找到对应背景图；
        3) 每张背景生成 DEFAULT_N 张合成图，每张随机放置 1~3 个烟头；
        4) 保存图片到 3_Synthesis/image；
        5) 聚合并写出 3_Synthesis/annotations_synthe.json（COCO 格式：images/annotations/categories）。
        """
        if not self.cig_paths:
            raise FileNotFoundError(f"找不到烟头素材PNG: {self.cig_paths}")

        phi_files = sorted([p for p in self.phi_dir.glob("*_phi.png") if p.is_file() and not p.name.startswith("H_real")])
        if not phi_files:
            raise FileNotFoundError(f"找不到势能图: {self.phi_dir}")

        out_img_dir = self.out_dir / "image"
        if out_img_dir.exists():
            for p in out_img_dir.rglob("*"):
                if not p.is_file():
                    continue
                try:
                    p.unlink()
                except Exception:
                    pass
        ann_out_path = self.out_dir / "annotations_synthe.json"
        if ann_out_path.exists():
            try:
                ann_out_path.unlink()
            except Exception:
                pass

        images = []
        annotations = []
        img_id = 1
        ann_id = 1

        total_images = int(DEFAULT_POOL_SIZE) if int(DEFAULT_POOL_SIZE) > 0 else (len(phi_files) * int(DEFAULT_N))
        pbar = tqdm(total=total_images, desc="Thomas Process Synthesis")

        per_bg_counter: Dict[str, int] = {}
        tries = 0
        max_tries = max(20, total_images * 5)

        while img_id <= total_images and tries < max_tries:
            tries += 1
            phi_p = random.choice(phi_files)
            bg_p = self._find_background_for_phi(phi_p)
            img_phi = cv2.imread(str(phi_p), cv2.IMREAD_GRAYSCALE)
            img_bg_org = cv2.imread(str(bg_p))
            if img_phi is None or img_bg_org is None:
                continue

            img_bg = img_bg_org.copy()
            h_bg, w_bg = img_bg.shape[:2]

            bg_stem = bg_p.stem
            per_bg_counter[bg_stem] = per_bg_counter.get(bg_stem, 0) + 1
            synth_idx = per_bg_counter[bg_stem]

            num_butts = random.randint(int(DEFAULT_MIN_BUTTS), int(DEFAULT_MAX_BUTTS))
            candidates = self.sample_thomas_points(img_phi, desired_points=num_butts)

            occupied_bboxes = []
            selected_points = []

            for cand in candidates:
                if len(selected_points) >= num_butts:
                    break
                cx = int(cand["x"])
                cy = int(cand["y"])
                parent_x, parent_y = cand["parent"]
                sigma = float(cand["sigma"])

                attempts = [(cx, cy)] + [
                    self._sample_child_point(img_phi, parent_x=int(parent_x), parent_y=int(parent_y), sigma=sigma) for _ in range(3)
                ]
                for pt in attempts:
                    if pt is None:
                        continue
                    tx, ty = int(pt[0]), int(pt[1])
                    target_size = self._sample_target_size(rel_y=float(ty) / float(h_bg))
                    est_box = self._bbox_from_center(tx, ty, target_size, w=w_bg, h=h_bg)
                    if est_box is None:
                        continue
                    if self._collides(est_box, occupied_bboxes, iou_thresh=float(DEFAULT_IOU_THRESH), min_inter_area=float(DEFAULT_MIN_INTER_AREA)):
                        continue
                    occupied_bboxes.append(est_box)
                    selected_points.append((tx, ty, target_size))
                    break

            placed_items = []
            for px, py, target_size in selected_points:
                cig_p = self._pick_cig_by_size(target_size)
                cig_img = cv2.imread(str(cig_p), cv2.IMREAD_UNCHANGED)
                if cig_img is None or cig_img.ndim != 3 or cig_img.shape[2] != 4:
                    continue

                base = cig_img
                if bool(DEFAULT_ENABLE_PHOTOMETRIC_ALIGNMENT):
                    patch = self._extract_bg_patch(img_bg, px, py, int(DEFAULT_BG_PATCH_SIZE))
                    adjusted, gain, beta = self._adjust_lighting(patch, base)
                else:
                    adjusted, gain, beta = base, 1.0, 0.0

                placed = self.apply_advanced_blending(img_bg, adjusted, px, py, target_size)
                if placed:
                    placed.setdefault("meta", {})
                    placed["meta"]["cig_file"] = str(Path(cig_p).name)
                    placed["meta"]["gain"] = float(gain)
                    placed["meta"]["beta"] = float(beta)
                    placed["meta"]["target_size"] = int(target_size)
                    placed_items.append(placed)

            if not placed_items:
                continue

            shard_idx = int((img_id - 1) // int(DEFAULT_SHARD_SIZE))
            shard_dir = out_img_dir / f"shard_{shard_idx:03d}"
            shard_dir.mkdir(parents=True, exist_ok=True)

            out_name = f"{bg_stem}_synth_{synth_idx:06d}.png"
            out_path = shard_dir / out_name
            cv2.imwrite(str(out_path), img_bg)

            rel_path = f"image/{shard_dir.name}/{out_name}".replace("\\", "/")
            images.append(
                {
                    "id": int(img_id),
                    "file_name": out_name,
                    "relative_path": rel_path,
                    "width": int(w_bg),
                    "height": int(h_bg),
                    "source_background": str(bg_p.name),
                    "source_phi": str(phi_p.name),
                }
            )

            for it in placed_items:
                x, y, bw, bh = it["bbox_xywh"]
                annotations.append(
                    {
                        "id": int(ann_id),
                        "image_id": int(img_id),
                        "category_id": 1,
                        "bbox": [float(x), float(y), float(bw), float(bh)],
                        "segmentation": it["segmentation"],
                        "area": float(it["area"]),
                        "iscrowd": 0,
                        "meta": it.get("meta"),
                    }
                )
                ann_id += 1

            img_id += 1
            pbar.update(1)

        pbar.close()

        payload = {
            "images": images,
            "annotations": annotations,
            "categories": [{"id": 1, "name": "cigarette_butt"}],
        }
        with ann_out_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

if __name__ == "__main__":
    synth = ThomasProcessSynthesizer(
        cig_dir="1_cigarette_butt_png/cigar_butt_material",
        bg_dir="2_backgroud/images",
        phi_dir="2_backgroud/Seg_phi_images",
        out_dir="3_Synthesis"
    )
    synth.run()

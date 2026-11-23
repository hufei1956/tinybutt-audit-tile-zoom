#特征提取主要是对标注信息的统计（如 bbox 面积、分布密度）

import json
import numpy as np
import os
from pathlib import Path
from tqdm import tqdm

class FeatureExtractor:
    def __init__(self, ann_path, image_root=None, num_bg_classes=8, grid_size=8):
        self.ann_path = Path(ann_path)
        self.dataset_dir = self.ann_path.parent
        self.image_root = Path(image_root) if image_root else (self.dataset_dir / "image")
        self.num_bg_classes = int(num_bg_classes)
        self.grid_size = int(grid_size)

        with open(self.ann_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)

        self.images = self.data.get('images', [])
        # 建立 image_id 到 annotations 的映射
        self.img_to_anns = {}
        for ann in self.data.get('annotations', []):
            iid = ann['image_id']
            if iid not in self.img_to_anns:
                self.img_to_anns[iid] = []
            self.img_to_anns[iid].append(ann)

    def _resolve_image_path(self, img_info):
        rel = img_info.get("relative_path")
        if isinstance(rel, str) and rel.strip():
            rel = rel.replace("\\", "/")
            return self.dataset_dir.joinpath(*rel.split("/"))
        fn = img_info.get("file_name")
        if isinstance(fn, str) and fn.strip():
            return self.image_root / fn
        return None

    def _scene_onehot(self, img_info):
        vec = np.zeros(self.num_bg_classes, dtype=np.float32)
        candidates = []
        for k in ("source_background", "file_name"):
            v = img_info.get(k)
            if isinstance(v, str) and v:
                candidates.append(v)
        scene_id = None
        for s in candidates:
            if s.startswith("bs") and len(s) >= 4:
                try:
                    scene_id = int(s[2:4])
                    break
                except Exception:
                    pass
        if scene_id is not None and 0 <= scene_id < self.num_bg_classes:
            vec[int(scene_id)] = 1.0
        return vec

    def _safe_float(self, v, default=0.0):
        try:
            return float(v)
        except Exception:
            return float(default)

    def extract(self):
        all_features = []
        all_q = []
        img_ids = []

        for img_info in tqdm(self.images, desc="提取样本特征"):
            img_id = img_info['id']
            anns = self.img_to_anns.get(img_id, [])
            if not anns:
                continue

            img_path = self._resolve_image_path(img_info)
            if img_path is not None and not img_path.exists():
                continue

            W, H = img_info['width'], img_info['height']
            Wf = float(W)
            Hf = float(H)
            if Wf <= 0 or Hf <= 0:
                continue
            
            n = len(anns)

            centers = np.zeros((n, 2), dtype=np.float32)
            sizes = np.zeros((n,), dtype=np.float32)
            areas = np.zeros((n,), dtype=np.float32)
            compacts = np.zeros((n,), dtype=np.float32)
            edge_hits = 0

            margin_x = 0.05 * Wf
            margin_y = 0.05 * Hf

            for i, ann in enumerate(anns):
                bbox = ann.get("bbox")
                if not isinstance(bbox, list) or len(bbox) < 4:
                    continue
                x, y, w, h = self._safe_float(bbox[0]), self._safe_float(bbox[1]), self._safe_float(bbox[2]), self._safe_float(bbox[3])
                cx = x + w * 0.5
                cy = y + h * 0.5
                centers[i, 0] = cx / Wf
                centers[i, 1] = cy / Hf
                sizes[i] = float(max(w, h))
                bbox_area = float(max(0.0, w) * max(0.0, h))
                areas[i] = bbox_area
                ann_area = ann.get("area")
                a = self._safe_float(ann_area, default=bbox_area)
                compacts[i] = float(a / (bbox_area + 1e-6))
                if x < margin_x or y < margin_y or (x + w) > (Wf - margin_x) or (y + h) > (Hf - margin_y):
                    edge_hits += 1

            g = self.grid_size
            grid = np.zeros((g, g), dtype=np.float32)
            for i in range(n):
                gx = int(np.clip(centers[i, 0] * g, 0, g - 1))
                gy = int(np.clip(centers[i, 1] * g, 0, g - 1))
                grid[gy, gx] += 1.0
            phi_spatial = (grid / max(1, n)).reshape(-1)

            bin_edges = np.array([0, 32, 48, 64, 80, 1e9], dtype=np.float32)
            hist = np.histogram(sizes, bins=bin_edges)[0].astype(np.float32)
            phi_size = hist / max(1, n)

            mean_size = float(np.mean(sizes)) if n > 0 else 0.0
            std_size = float(np.std(sizes)) if n > 1 else 0.0
            mean_comp = float(np.mean(compacts)) if n > 0 else 0.0
            std_comp = float(np.std(compacts)) if n > 1 else 0.0
            edge_frac = float(edge_hits / max(1, n))

            density = float(n) / max(1.0, (Wf * Hf) / float(1280 * 1280))

            nn_mean = 0.0
            nn_std = 0.0
            if n >= 2:
                diff = centers[:, None, :] - centers[None, :, :]
                dist = np.sqrt(np.sum(diff * diff, axis=2) + 1e-12)
                dist += np.eye(n, dtype=np.float32) * 1e6
                nn = np.min(dist, axis=1)
                nn_mean = float(np.mean(nn))
                nn_std = float(np.std(nn)) if n > 2 else 0.0

            phi_bg = self._scene_onehot(img_info)

            stats = np.array(
                [
                    float(n),
                    density,
                    mean_size / max(Wf, Hf),
                    std_size / max(Wf, Hf),
                    mean_comp,
                    std_comp,
                    edge_frac,
                    nn_mean,
                    nn_std,
                ],
                dtype=np.float32,
            )

            feature_vec = np.concatenate([phi_spatial, phi_size, phi_bg.astype(np.float32), stats], axis=0)
            all_features.append(feature_vec)

            metas = [a.get("meta") for a in anns if isinstance(a.get("meta"), dict)]
            if metas:
                gains = [self._safe_float(m.get("gain"), 1.0) for m in metas]
                betas = [abs(self._safe_float(m.get("beta"), 0.0)) for m in metas]
                gain_dev = float(np.mean(np.abs(np.asarray(gains, dtype=np.float32) - 1.0)))
                beta_dev = float(np.mean(np.asarray(betas, dtype=np.float32)))
                q_real = float(np.exp(-gain_dev) * np.exp(-beta_dev / 10.0))
            else:
                q_real = 0.5

            q_size = 1.0 - float(np.clip(abs(mean_size - 48.0) / 48.0, 0.0, 1.0))
            q_cluster = float(np.clip(1.0 - nn_mean / 0.25, 0.0, 1.0)) if n >= 2 else 0.5
            q_edge = 1.0 - edge_frac
            q_i = 0.35 * q_real + 0.25 * q_size + 0.25 * q_cluster + 0.15 * q_edge
            all_q.append(float(q_i))
            img_ids.append(img_id)

        return np.array(all_features, dtype=np.float32), np.array(all_q, dtype=np.float32), img_ids

def save_results(features, q_scores, img_ids, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, 'features.npy'), features)
    np.save(os.path.join(out_dir, 'q.npy'), q_scores)
    np.save(os.path.join(out_dir, 'scores.npy'), q_scores)
    with open(os.path.join(out_dir, 'image_ids.json'), 'w') as f:
        json.dump(img_ids, f)
    print(f"特征提取完成。向量维度: {features.shape}")

if __name__ == "__main__":
    extractor = FeatureExtractor('3_Synthesis/annotations_synthe.json', image_root='3_Synthesis/image')
    features, q_scores, img_ids = extractor.extract()
    save_results(features, q_scores, img_ids, '4_Selection')

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
20_kfold_for_train.py

功能：
    - 对4_Selection/selected_images和4_Selection/selected_images_annoations.json确定的数据集进行K-Fold划分
    - 为YOLO训练准备所需的文件，存放在5_train_model文件夹下
    - 生成训练和验证的路径列表文件（.txt），避免拷贝图片浪费磁盘空间
    - 为每张图片生成YOLO格式的标签文件（cls cx cy w h）
    - 生成data.yaml配置文件，指向训练和验证的路径列表文件

实现细节：
    - 图片保持在4_Selection/selected_images目录，不拷贝多份
    - 使用sklearn的KFold进行数据集划分
    - 为每一折生成训练和验证的路径列表文件
    - 为每张图片生成对应的YOLO格式标签文件
    - 在每一折目录下创建output文件夹，用于存放训练后的模型和过程文件
"""

import os
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold

# 配置参数
K = 5  # K-Fold的折数
RANDOM_SEED = 2026
CACHE_GLOBS = ("*.cache", "*.cache.npy")

REPO_ROOT = Path(__file__).resolve().parent
SELECTED_DIR = REPO_ROOT / "4_Selection"
IMAGES_DIR = SELECTED_DIR / "selected_images"
ANNOTATIONS_PATH = SELECTED_DIR / "selected_images_annoations.json"
TRAIN_DIR = REPO_ROOT / "5_train_model"


def _clear_yolo_cache(root: Path) -> None:
    for pat in CACHE_GLOBS:
        for p in root.rglob(pat):
            if not p.is_file():
                continue
            try:
                p.unlink()
            except Exception:
                pass


def _remove_path(p: Path) -> None:
    if not p.exists() and not p.is_symlink():
        return
    try:
        if p.is_symlink():
            p.unlink()
            return
    except Exception:
        pass
    if p.is_dir():
        shutil.rmtree(p, ignore_errors=True)
    else:
        try:
            p.unlink()
        except Exception:
            pass


def _create_dir_link(link_path: Path, target_dir: Path) -> None:
    _remove_path(link_path)
    link_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        os.symlink(str(target_dir), str(link_path), target_is_directory=True)
        return
    except Exception:
        pass

    if os.name == "nt":
        try:
            subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(link_path), str(target_dir)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return
        except Exception as e:
            raise RuntimeError(
                "无法创建images目录的软链接/目录联接。请在Windows开启开发者模式或使用管理员权限运行。"
            ) from e

    raise RuntimeError("无法创建images目录的软链接。")

TRAIN_DIR.mkdir(parents=True, exist_ok=True)

if not ANNOTATIONS_PATH.exists():
    raise FileNotFoundError(f"找不到标注文件: {ANNOTATIONS_PATH}")
if not IMAGES_DIR.exists():
    raise FileNotFoundError(f"找不到图片目录: {IMAGES_DIR}")

with ANNOTATIONS_PATH.open("r", encoding="utf-8") as f:
    data = json.load(f)

# 构建图片ID到图片信息的映射
image_id_to_info = {int(image["id"]): image for image in data.get("images", []) if "id" in image}

# 构建图片ID到标注的映射
image_id_to_annotations = {}
for annotation in data.get("annotations", []):
    image_id = int(annotation["image_id"])
    if image_id not in image_id_to_annotations:
        image_id_to_annotations[image_id] = []
    image_id_to_annotations[image_id].append(annotation)

# 获取所有图片的ID列表
image_ids = list(image_id_to_info.keys())

# 打乱图片顺序
rng = np.random.default_rng(int(RANDOM_SEED))
rng.shuffle(image_ids)

# 创建K-Fold划分
kf = KFold(n_splits=int(K), shuffle=False)

_clear_yolo_cache(SELECTED_DIR)
_clear_yolo_cache(TRAIN_DIR)

# 为每一折生成训练和验证文件
for fold_idx, (train_indices, val_indices) in enumerate(kf.split(image_ids)):
    fold_dir = TRAIN_DIR / f"fold_{fold_idx}"
    labels_dir = fold_dir / "labels"
    output_dir = fold_dir / "output"
    labels_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建指向原始图片目录的软链接
    images_link = fold_dir / "images"
    _create_dir_link(images_link, IMAGES_DIR)
    
    # 获取当前折的训练和验证图片ID
    train_image_ids = [image_ids[i] for i in train_indices]
    val_image_ids = [image_ids[i] for i in val_indices]
    
    # 生成训练和验证的路径列表文件
    train_txt_path = fold_dir / f"fold_{fold_idx}_train.txt"
    val_txt_path = fold_dir / f"fold_{fold_idx}_val.txt"
    
    # 写入训练路径列表（使用绝对路径，避免YOLO在不同cwd下解析失败；路径中包含/images/以满足labels映射）
    with train_txt_path.open("w", encoding="utf-8") as f:
        for image_id in train_image_ids:
            image_info = image_id_to_info[image_id]
            img_path = fold_dir / "images" / str(image_info["file_name"])
            if not img_path.exists():
                continue
            f.write(f"{img_path.as_posix()}\n")
    
    # 写入验证路径列表（同上）
    with val_txt_path.open("w", encoding="utf-8") as f:
        for image_id in val_image_ids:
            image_info = image_id_to_info[image_id]
            img_path = fold_dir / "images" / str(image_info["file_name"])
            if not img_path.exists():
                continue
            f.write(f"{img_path.as_posix()}\n")
    
    # 生成YOLO格式的标签文件
    fold_image_ids = set(train_image_ids + val_image_ids)
    for image_id in fold_image_ids:
        image_info = image_id_to_info[image_id]
        label_path = labels_dir / (Path(image_info["file_name"]).stem + ".txt")
        
        # 获取图片的宽高
        img_width = image_info['width']
        img_height = image_info['height']
        
        # 写入标签文件
        with label_path.open("w", encoding="utf-8") as f:
            if image_id in image_id_to_annotations:
                annotations = image_id_to_annotations[image_id]
                for ann in annotations:
                    # 获取bbox信息
                    bbox = ann['bbox']  # [x, y, width, height]
                    x, y, w, h = bbox
                    
                    # 转换为YOLO格式：cls cx cy w h
                    cls = 0  # 假设只有烟头一个类别
                    cx = (x + w/2) / img_width  # 中心点x坐标归一化
                    cy = (y + h/2) / img_height  # 中心点y坐标归一化
                    w_norm = w / img_width  # 宽度归一化
                    h_norm = h / img_height  # 高度归一化
                    
                    # 写入标签
                    f.write(f'{cls} {cx} {cy} {w_norm} {h_norm}\n')
    
    # 生成data.yaml文件
    data_yaml_path = fold_dir / "data.yaml"
    with data_yaml_path.open("w", encoding="utf-8") as f:
        f.write('# YOLOv8 Dataset Configuration\n')
        f.write(f'path: {fold_dir.as_posix()}\n')
        f.write(f'train: fold_{fold_idx}_train.txt\n')
        f.write(f'val: fold_{fold_idx}_val.txt\n')
        f.write('nc: 1\n')
        f.write('names: ["cigarette"]\n')

print(f'K-Fold划分完成，共生成{K}折数据集')
print(f'数据集文件存放在{TRAIN_DIR}目录下')

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
21_train_5090_kfold.py

功能：
    - 训练烟头检测模型，使用YOLO算法
    - 根据FOLD参数选择对应的折数据进行训练
    - 支持在指定GPU上进行训练
    - 生成训练结果和预测文件

数据集：
    - 数据集存放在5_train_model/fold_0-fold_4目录下
    - 每个fold目录包含data.yaml配置文件和labels标签文件
    - 图片保持在4_Selection/selected_images目录，通过路径列表文件引用

使用说明：
    - 修改FOLD参数选择要训练的折（0-4）
    - 修改MODEL_VARIANT选择YOLO模型变体
    - 修改DEVICE选择要使用的GPU
"""

from ultralytics import YOLO

import os
from pathlib import Path
from typing import Iterable, Optional, Tuple

# 配置参数
FOLD = 0  # 选择要训练的折（0-4）
MODEL_VARIANT = 'yolo11s.pt'  # YOLO模型变体
# PROJECT_DIR不再使用，改为使用每折的output文件夹
DEVICE = 0
EPOCHS = 100
IMGSZ = 640
BATCH = 16
WORKERS = 8 if os.name != "nt" else 0
CONF = 0.25
IOU = 0.6
EXIST_OK = True

def _find_predictions_json(run_dir: Path) -> Optional[Path]:
    """
    查找最新的predictions.json文件
    
    Args:
        run_dir: 运行目录路径
    
    Returns:
        最新的predictions.json文件路径，如果没有找到返回None
    """
    candidates = list(run_dir.rglob("predictions*.json"))
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]

def _clear_cache_files(root: Path) -> None:
    for pat in ("*.cache", "*.cache.npy"):
        for p in root.rglob(pat):
            if not p.is_file():
                continue
            try:
                p.unlink()
            except Exception:
                pass


def _pick_best_weights(run_dir: Path) -> Tuple[Optional[Path], Optional[Path]]:
    best = run_dir / "weights" / "best.pt"
    last = run_dir / "weights" / "last.pt"
    return (best if best.exists() else None), (last if last.exists() else None)


def train_fold(fold: int, device: int):
    """
    训练指定折的数据集
    
    Args:
        fold: 折数（0-4）
    """
    # 路径检查
    data_yaml = Path("5_train_model") / f"fold_{fold}" / "data.yaml"
    if not data_yaml.is_file():
        print(f"Error: {data_yaml.as_posix()} not found!")
        return

    # 设置输出目录为每折对应的output文件夹（使用绝对路径）
    output_dir = Path(os.path.abspath("5_train_model")) / f"fold_{fold}" / "output"
    if not output_dir.is_dir():
        output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir.as_posix()}")
    _clear_cache_files(data_yaml.parent)

    # 加载模型
    model = YOLO(MODEL_VARIANT)

    # --- 2. 训练执行 ---
    # 既然只有一张 5090，我们依然保持 1280 分辨率以保证小目标精度
    # 32GB 显存跑 imgsz=1280，batch=32 是非常安全的
    model.train(
        data=data_yaml.as_posix(),
        epochs=int(EPOCHS),
        imgsz=int(IMGSZ),
        batch=int(BATCH),
        device=int(device),
        workers=int(WORKERS),
        project=output_dir.as_posix(),
        name=f'fold_{fold}_single_gpu1_img1280',
        
        # 优化策略
        save_json=True,       # 生成 predictions.json 用于分桶分析
        mosaic=1.0,
        close_mosaic=10,      # 最后 10 轮关闭增强
        box=7.5,              # 提高定位损失权重
        optimizer='SGD',
        cos_lr=True,
        cache=False,
        exist_ok=bool(EXIST_OK),
    )

    trainer = getattr(model, "trainer", None)
    run_dir = Path(getattr(trainer, "save_dir", output_dir / f'fold_{fold}_single_gpu1_img1280'))
    run_dir = run_dir if run_dir.is_absolute() else (Path.cwd() / run_dir)

    best_pt, last_pt = _pick_best_weights(run_dir)
    eval_pt = best_pt or last_pt
    if eval_pt is None:
        print(f"Fold {fold}: 未找到weights/best.pt或weights/last.pt，跳过val。")
    else:
        eval_model = YOLO(eval_pt.as_posix())
        eval_model.val(
            data=data_yaml.as_posix(),
            save_json=True,
            conf=float(CONF),
            iou=float(IOU),
            split="val",
            batch=int(BATCH),
            workers=int(WORKERS),
            device=int(device),
            project=output_dir.as_posix(),
            name=run_dir.name,
            exist_ok=True,
        )
    
    # 查找生成的predictions.json文件
    predictions_json = _find_predictions_json(run_dir)
    if predictions_json is None:
        print(f"Fold {fold}: predictions.json 未找到（请检查 {run_dir.as_posix()} 下是否生成）。")
    else:
        print(f"Fold {fold}: predictions.json 路径：{predictions_json.as_posix()}")

if __name__ == "__main__":
    """
    主函数，执行训练过程
    """
    try:
        import torch

        props = torch.cuda.get_device_properties(int(DEVICE))
        print(props.name)
        print(props.total_memory / 1024**3)
    except Exception as e:
        print(f"CUDA 显存读取失败: {e}")
    if not (0 <= int(FOLD) <= 4):
        raise SystemExit(f"FOLD 必须是 0-4 之间的整数，当前值：{FOLD}")
    train_fold(int(FOLD), device=int(DEVICE))

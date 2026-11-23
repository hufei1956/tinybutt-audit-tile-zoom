import os as _os, sys as _sys
_d=_os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d,'config.py')): _d=_os.path.dirname(_d)
_sys.path.insert(0,_d); from config import *  # paths: see config.py / README
import json
import numpy as np
import os
from pathlib import Path

# ================= 1. 配置：修改这里即可切换不同折 =================
# G 是 Ground Truth 的缩写，表示真实标注数据
# D 是 Detection 的缩写，表示模型检测结果数据
GT_FILE = 'output/fold_1_val.json'  # 验证集的真实标注数据
DT_FILE = 'runs/detect/runs/detect/fold_1_training/predictions.json'  # 模型的预测结果runs\detect\runs\detect\fold_1_training\predictions.json

def calculate_iou(box1, box2):
    """计算两个框 [x, y, w, h] 的 IoU"""
    b1 = [box1[0], box1[1], box1[0] + box1[2], box1[1] + box1[3]]
    b2 = [box2[0], box2[1], box2[0] + box2[2], box2[1] + box2[3]]
    xi1, yi1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    xi2, yi2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    union = box1[2] * box1[3] + box2[2] * box2[3] - inter
    return inter / union if union > 0 else 0

def get_bin_ap(gt_data, dt_data, area_min, area_max):
    """计算指定面积范围内的 AP"""
    # 建立文件名到 ID 的映射，处理 YOLO 可能使用文件名作为 ID 的情况
    fn_to_id = {os.path.splitext(img['file_name'])[0]: img['id'] for img in gt_data['images']}
    
    # 统计该范围内的真实目标总数
    target_gts = [a for a in gt_data['annotations'] if area_min <= a['area'] < area_max]
    if not target_gts: return 0.0

    # 准备按图片组织的 GT 和 DT
    gt_by_img = {img['id']: [] for img in gt_data['images']}
    for a in gt_data['annotations']:
        gt_by_img[a['image_id']].append({
            'bbox': a['bbox'], 'id': a['id'], 
            'ignore': not (area_min <= a['area'] < area_max)
        })
    
    dt_by_img = {img['id']: [] for img in gt_data['images']}
    for d in dt_data:
        iid = d['image_id']
        if isinstance(iid, str): iid = fn_to_id.get(iid, iid)
        if iid in dt_by_img: dt_by_img[iid].append(d)

    all_scores, all_tp, all_fp = [], [], []
    for img_id in gt_by_img:
        dts = sorted(dt_by_img[img_id], key=lambda x: x['score'], reverse=True)
        gts = gt_by_img[img_id]
        matched_gt_ids = set()
        for dt in dts:
            best_iou, best_gi = -1, -1
            for i, gt in enumerate(gts):
                iou = calculate_iou(dt['bbox'], gt['bbox'])
                if iou > best_iou: best_iou, best_gi = iou, i
            
            if best_iou >= 0.5:
                gt = gts[best_gi]
                if not gt['ignore']:
                    if gt['id'] not in matched_gt_ids:
                        all_tp.append(1); all_fp.append(0); matched_gt_ids.add(gt['id'])
                    else:
                        all_tp.append(0); all_fp.append(1)
                    all_scores.append(dt['score'])
                # 如果匹配到了 ignore 的目标，通常在 AP 计算中不计入 TP 或 FP
            else:
                all_tp.append(0); all_fp.append(1); all_scores.append(dt['score'])

    if not all_scores: return 0.0
    indices = np.argsort(all_scores)[::-1]
    tp_sum = np.cumsum(np.array(all_tp)[indices])
    fp_sum = np.cumsum(np.array(all_fp)[indices])
    rc = tp_sum / len(target_gts)
    pr = tp_sum / (tp_sum + fp_sum)
    # 计算 AUC (面积)
    mrec = np.concatenate(([0.0], rc, [1.0]))
    mpre = np.concatenate(([1.0], pr, [0.0]))
    for i in range(mpre.size - 1, 0, -1): mpre[i-1] = np.maximum(mpre[i-1], mpre[i])
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return np.sum((mrec[i+1] - mrec[i]) * mpre[i+1])

# ================= 4. 执行统计 =================
if __name__ == "__main__":
    with open(GT_FILE, 'r') as f: gt = json.load(f)
    with open(DT_FILE, 'r') as f: dt = json.load(f)

    # 统计漏检信息
    # 建立文件名到 ID 的映射
    fn_to_id = {os.path.splitext(img['file_name'])[0]: img['id'] for img in gt['images']}
    
    # 收集所有预测结果中的 image_id
    dt_image_ids = set()
    for d in dt:
        iid = d['image_id']
        if isinstance(iid, str): iid = fn_to_id.get(iid, iid)
        dt_image_ids.add(iid)
    
    # 统计漏检的图片数量
    all_image_ids = {img['id'] for img in gt['images']}
    missed_image_ids = all_image_ids - dt_image_ids
    missed_image_count = len(missed_image_ids)
    
    # 统计漏检的cigarette实例数量
    missed_instance_count = 0
    for a in gt['annotations']:
        if a['image_id'] in missed_image_ids:
            missed_instance_count += 1
    
    # 打印漏检信息
    print(f"--- 漏检分析报告 ---")
    print(f"漏检图片数量: {missed_image_count}张")
    print(f"漏检cigarette实例数量: {missed_instance_count}个")
    
    # 打印评估结果报告
    print(f"\n--- 评估结果报告 ({GT_FILE}) ---")
    print(f"Tiny AP   (< 256px):  {get_bin_ap(gt, dt, 0, 16**2):.4f}")
    print(f"Small AP  (256-1024): {get_bin_ap(gt, dt, 16**2, 32**2):.4f}")
    print(f"Medium AP (1024-9216):{get_bin_ap(gt, dt, 32**2, 96**2):.4f}")
    print(f"Large AP  (> 9216):   {get_bin_ap(gt, dt, 96**2, 1e10):.4f}")
    print(f"Overall mAP50:        {get_bin_ap(gt, dt, 0, 1e10):.4f}")
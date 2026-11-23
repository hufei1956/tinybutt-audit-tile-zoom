#该脚本根据筛选出的 ID，从 3_Synthesis 的“候选池”中提取图片和对应的标注，并生成符合 YOLO 或 COCO 格式的最终训练集。
#
import json
import os
import shutil
from pathlib import Path
from tqdm import tqdm

DEFAULT_FINAL_IMAGE_COUNT = 0


def finalize_dataset(selected_images_json_path, raw_ann_path, synth_root_dir, output_dir, final_image_count):
    """
    根据 selected_images.json 提取图片和标注，构建最终数据子集
    """
    selected_images_json_path = Path(selected_images_json_path)
    raw_ann_path = Path(raw_ann_path)
    synth_root_dir = Path(synth_root_dir)
    output_dir = Path(output_dir)

    with selected_images_json_path.open("r", encoding="utf-8") as f:
        selected_images = json.load(f)
    if not isinstance(selected_images, list):
        raise ValueError("selected_images.json 格式错误：期望为 images 列表")

    selected_total = len(selected_images)
    target_count = int(final_image_count)
    if target_count <= 0:
        target_count = selected_total

    if target_count > selected_total:
        print(f"所需复制数量({target_count})大于07筛选数量({selected_total})，不执行复制。")
        return

    selected_images = selected_images[:target_count]

    with raw_ann_path.open("r", encoding="utf-8") as f:
        raw_data = json.load(f)

    out_img_dir = output_dir / "selected_images"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    for p in out_img_dir.glob("*"):
        if not p.is_file():
            continue
        try:
            p.unlink()
        except Exception:
            pass

    selected_image_ids = set()
    final_images = []
    for img_info in selected_images:
        if not isinstance(img_info, dict):
            continue
        img_id = img_info.get("id")
        if img_id is None:
            continue
        img_id = int(img_id)
        file_name = str(img_info.get("file_name", ""))
        if not file_name:
            continue
        selected_image_ids.add(img_id)

        rel = img_info.get("relative_path")
        if isinstance(rel, str) and rel.strip():
            rel = rel.replace("\\", "/")
            src_path = synth_root_dir.joinpath(*rel.split("/"))
        else:
            src_path = synth_root_dir / "image" / file_name

        dst_path = out_img_dir / file_name
        if src_path.exists():
            shutil.copy2(src_path, dst_path)
        else:
            print(f"Warning: 找不到图片 {src_path}")
            continue

        final_images.append(
            {
                "id": img_id,
                "file_name": file_name,
                "relative_path": f"selected_images/{file_name}".replace("\\", "/"),
                "width": img_info.get("width"),
                "height": img_info.get("height"),
                "source_background": img_info.get("source_background"),
                "source_phi": img_info.get("source_phi"),
            }
        )

    final_annotations = [
        ann
        for ann in raw_data.get("annotations", [])
        if isinstance(ann, dict) and int(ann.get("image_id", -1)) in selected_image_ids
    ]

    out_coco = {
        "images": final_images,
        "annotations": final_annotations,
        "categories": raw_data.get("categories", [{"id": 1, "name": "cigarette_butt"}]),
    }

    out_json = output_dir / "selected_images_annoations.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(out_coco, f, ensure_ascii=False)

    print("数据集重组完成！")
    print(f"最终图片数: {len(final_images)}")
    print(f"最终标注数: {len(final_annotations)}")
    print(f"图片目录: {out_img_dir}")
    print(f"标注文件: {out_json}")

if __name__ == "__main__":
    finalize_dataset(
        selected_images_json_path='4_Selection/selected_images.json',
        raw_ann_path='3_Synthesis/annotations_synthe.json',
        synth_root_dir='3_Synthesis',
        output_dir='4_Selection',
        final_image_count=DEFAULT_FINAL_IMAGE_COUNT,
    )

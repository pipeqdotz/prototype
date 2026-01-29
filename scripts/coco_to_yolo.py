"""
COCO to YOLO Format Converter

Converts COCO JSON annotations to YOLO txt format:
- One .txt per image
- Each line: class_id cx cy w h (normalized 0-1)
- Class IDs are zero-based
"""
import json
import os
import shutil
import random
import urllib.parse
from pathlib import Path

# === CONFIG ===
COCO_JSON = r"D:\srinithi\prototype\dataset\annotations.json"
IMG_SRC_DIR = r"D:\srinithi\prototype\dataset\RENAMED_COMBINED_ANNOTATABLE"
OUTPUT_DIR = r"D:\srinithi\prototype\dataset"
VAL_SPLIT = 0.1  # 10% for validation
SEED = 42

random.seed(SEED)

def main():
    with open(COCO_JSON, "r") as f:
        coco = json.load(f)

    images = {img["id"]: img for img in coco["images"]}
    
    # Group annotations by image_id
    img_to_anns = {}
    for ann in coco["annotations"]:
        img_id = ann["image_id"]
        img_to_anns.setdefault(img_id, []).append(ann)

    # Find min category_id to determine if 0-based or 1-based
    all_cat_ids = [ann["category_id"] for ann in coco["annotations"]]
    min_cat = min(all_cat_ids)
    max_cat = max(all_cat_ids)
    print(f"Category ID range: {min_cat} - {max_cat}")
    
    # Shuffle and split
    img_ids = list(images.keys())
    random.shuffle(img_ids)
    
    val_count = int(len(img_ids) * VAL_SPLIT)
    val_ids = set(img_ids[:val_count])
    train_ids = set(img_ids[val_count:])
    
    print(f"Total images: {len(img_ids)}")
    print(f"Train: {len(train_ids)}, Val: {len(val_ids)}")
    
    # Output dirs
    for split in ["train", "val"]:
        os.makedirs(os.path.join(OUTPUT_DIR, "images", split), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, "labels", split), exist_ok=True)
    
    # Process each image
    for img_id, img_info in images.items():
        split = "val" if img_id in val_ids else "train"
        
        # Robust filename extraction
        raw_fname = img_info.get("file_name", "")
        decoded_name = urllib.parse.unquote(raw_fname)
        basename = os.path.basename(decoded_name.replace("\\", "/"))
        
        src_path = os.path.join(IMG_SRC_DIR, basename)
        if not os.path.exists(src_path):
            print(f"WARNING: Image not found: {src_path}")
            continue
        
        # Copy image to split folder
        dst_img_path = os.path.join(OUTPUT_DIR, "images", split, basename)
        if not os.path.exists(dst_img_path):
            shutil.copy2(src_path, dst_img_path)
        
        # Create YOLO label file
        img_w = img_info["width"]
        img_h = img_info["height"]
        
        label_name = Path(basename).stem + ".txt"
        label_path = os.path.join(OUTPUT_DIR, "labels", split, label_name)
        
        lines = []
        for ann in img_to_anns.get(img_id, []):
            cat_id = ann["category_id"] - min_cat  # Zero-base it
            x, y, w, h = ann["bbox"]  # COCO: top-left x, y, width, height
            
            # Convert to YOLO: center-x, center-y, width, height (normalized)
            cx = (x + w / 2) / img_w
            cy = (y + h / 2) / img_h
            nw = w / img_w
            nh = h / img_h
            
            # Clamp to [0, 1]
            cx = max(0.0, min(1.0, cx))
            cy = max(0.0, min(1.0, cy))
            nw = max(0.0, min(1.0, nw))
            nh = max(0.0, min(1.0, nh))
            
            lines.append(f"{cat_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
        
        with open(label_path, "w") as f:
            f.write("\n".join(lines))
    
    print("Conversion complete!")
    print(f"Images: {OUTPUT_DIR}/images/{{train,val}}")
    print(f"Labels: {OUTPUT_DIR}/labels/{{train,val}}")

if __name__ == "__main__":
    main()

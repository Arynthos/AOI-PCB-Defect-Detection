import os
import shutil
import random
import glob
import xml.etree.ElementTree as ET
import cv2

# --- Configuration ---
BASE = os.path.dirname(os.path.abspath(__file__))
PKU_DIR = os.path.join(BASE, "PCB_DATASET")
DEEPPCB_DIR = os.path.join(BASE, "DeepPCB", "PCBData")
OUTPUT_DIR = os.path.join(BASE, "data")

# Classes
PKU_CLASSES = ['missing_hole', 'mouse_bite', 'open_circuit', 'short', 'spur', 'spurious_copper']
DEEPPCB_CLASSES = ['open', 'short_deeppcb', 'mousebite', 'spur_deeppcb', 'copper', 'pin_hole']
ALL_CLASSES = PKU_CLASSES + DEEPPCB_CLASSES

random.seed(42)

def create_dirs():
    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(OUTPUT_DIR, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, 'labels', split), exist_ok=True)

def process_pku():
    print("Processing PKU Dataset...")
    img_dir_base = os.path.join(PKU_DIR, "images")
    ann_dir_base = os.path.join(PKU_DIR, "Annotations")
    
    dataset = []
    
    if not os.path.exists(ann_dir_base) or not os.path.exists(img_dir_base):
        print(f"Warning: PKU dataset dirs not found at {PKU_DIR}")
        return dataset
        
    for defect_type in os.listdir(ann_dir_base):
        ann_dir = os.path.join(ann_dir_base, defect_type)
        img_dir = os.path.join(img_dir_base, defect_type)
        
        if not os.path.isdir(ann_dir):
            continue
            
        for xml_name in os.listdir(ann_dir):
            if not xml_name.endswith('.xml'):
                continue
            
            base_name = os.path.splitext(xml_name)[0]
            img_path = os.path.join(img_dir, base_name + ".jpg")
            xml_path = os.path.join(ann_dir, xml_name)
            
            if not os.path.exists(img_path):
                continue
                
            img = cv2.imread(img_path)
            if img is None:
                continue
            img_h, img_w = img.shape[:2]
            
            tree = ET.parse(xml_path)
            root = tree.getroot()
            
            labels = []
            for obj in root.findall('object'):
                cls = obj.find('name').text
                # sometimes capitalization varies
                cls_lower = cls.lower()
                matched_cls = next((c for c in PKU_CLASSES if c.lower() == cls_lower), None)
                if not matched_cls:
                    continue
                cls_id = PKU_CLASSES.index(matched_cls)
                
                bbox = obj.find('bndbox')
                xmin = float(bbox.find('xmin').text)
                ymin = float(bbox.find('ymin').text)
                xmax = float(bbox.find('xmax').text)
                ymax = float(bbox.find('ymax').text)
                
                x_center = ((xmin + xmax) / 2) / img_w
                y_center = ((ymin + ymax) / 2) / img_h
                width = (xmax - xmin) / img_w
                height = (ymax - ymin) / img_h
                
                labels.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
                
            dataset.append((img_path, labels))
    return dataset

def process_deeppcb():
    print("Processing DeepPCB Dataset...")
    dataset = []
    
    if not os.path.exists(DEEPPCB_DIR):
        print(f"Warning: DeepPCB dir not found at {DEEPPCB_DIR}")
        return dataset
    
    for group in os.listdir(DEEPPCB_DIR):
        group_path = os.path.join(DEEPPCB_DIR, group)
        if not os.path.isdir(group_path):
            continue
            
        # Group name is like group00041
        group_num = group.replace("group", "") # 00041
        
        img_dir = os.path.join(group_path, group_num)
        ann_dir = os.path.join(group_path, f"{group_num}_not")
        
        if not os.path.exists(img_dir) or not os.path.exists(ann_dir):
            continue
            
        img_pattern = os.path.join(img_dir, "*_test.jpg")
        for img_path in glob.glob(img_pattern):
            base_name = os.path.basename(img_path).replace("_test.jpg", "") # e.g. 00041000
            txt_path = os.path.join(ann_dir, base_name + ".txt")
            
            if not os.path.exists(txt_path):
                continue
                
            img = cv2.imread(img_path)
            if img is None:
                continue
            img_h, img_w = img.shape[:2]
            
            labels = []
            with open(txt_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    x1, y1, x2, y2, cls_id = map(int, parts)
                    
                    x_center = ((x1 + x2) / 2) / img_w
                    y_center = ((y1 + y2) / 2) / img_h
                    width = abs(x2 - x1) / img_w
                    height = abs(y2 - y1) / img_h
                    
                    # Offset class ID by 6 for DeepPCB classes
                    cls_id_offset = (cls_id - 1) + 6
                    
                    labels.append(f"{cls_id_offset} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
                    
            dataset.append((img_path, labels))
    return dataset

def write_dataset(dataset, split_name):
    img_out_dir = os.path.join(OUTPUT_DIR, 'images', split_name)
    lbl_out_dir = os.path.join(OUTPUT_DIR, 'labels', split_name)
    
    for idx, (img_path, labels) in enumerate(dataset):
        ext = os.path.splitext(img_path)[1]
        new_name = f"{split_name}_{idx:05d}"
        
        shutil.copy(img_path, os.path.join(img_out_dir, new_name + ext))
        
        with open(os.path.join(lbl_out_dir, new_name + ".txt"), 'w') as f:
            f.write("\n".join(labels))

def main():
    create_dirs()
    
    pku_data = process_pku()
    deep_data = process_deeppcb()
    
    all_data = pku_data + deep_data
    if not all_data:
        print("Error: No data found. Check your paths.")
        return
        
    random.shuffle(all_data)
    
    total = len(all_data)
    train_end = int(0.7 * total)
    val_end = int(0.9 * total)
    
    train_data = all_data[:train_end]
    val_data = all_data[train_end:val_end]
    test_data = all_data[val_end:]
    
    print(f"Total images: {total}")
    print(f"Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")
    
    print("Writing train split...")
    write_dataset(train_data, 'train')
    print("Writing val split...")
    write_dataset(val_data, 'val')
    print("Writing test split...")
    write_dataset(test_data, 'test')
    
    yaml_content = f"""path: data
train: images/train
val: images/val
test: images/test
nc: {len(ALL_CLASSES)}
names: {ALL_CLASSES}
"""
    with open(os.path.join(OUTPUT_DIR, 'data.yaml'), 'w') as f:
        f.write(yaml_content)
        
    print("Dataset preparation complete! data.yaml is ready.")

if __name__ == "__main__":
    main()

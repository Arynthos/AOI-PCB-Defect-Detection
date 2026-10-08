import time
from ultralytics import YOLO
import glob
import os

def main():
    pt_model_path = r"K:\tmp\Project\runs\detect\runs/aoi\train_yolov8m-3\weights\best.pt"
    engine_model_path = r"K:\tmp\Project\runs\detect\runs/aoi\train_yolov8m-3\weights\best.engine"
    test_images_dir = r"K:\tmp\Project\data\data\images\val"
    
    # Get a list of up to 100 test images
    image_paths = glob.glob(os.path.join(test_images_dir, "*.jpg"))[:100]
    
    if not image_paths:
        print("No images found for benchmarking.")
        return
        
    print(f"Benchmarking on {len(image_paths)} images...")
    
    # Benchmark PyTorch
    print("\n--- PyTorch (.pt) ---")
    model_pt = YOLO(pt_model_path, task='detect')
    # Warmup
    model_pt(image_paths[0], verbose=False)
    
    start_time = time.time()
    for img in image_paths:
        model_pt(img, verbose=False)
    end_time = time.time()
    
    pt_avg_time = (end_time - start_time) / len(image_paths) * 1000
    print(f"PyTorch Average Inference Time: {pt_avg_time:.2f} ms per image")
    
    # Benchmark TensorRT
    print("\n--- TensorRT (.engine) ---")
    model_engine = YOLO(engine_model_path, task='detect')
    # Warmup
    model_engine(image_paths[0], verbose=False)
    
    start_time = time.time()
    for img in image_paths:
        model_engine(img, verbose=False)
    end_time = time.time()
    
    engine_avg_time = (end_time - start_time) / len(image_paths) * 1000
    print(f"TensorRT Average Inference Time: {engine_avg_time:.2f} ms per image")
    
    speedup = pt_avg_time / engine_avg_time
    print(f"\n🚀 TensorRT is {speedup:.2f}x faster than standard PyTorch on the RTX 4070!")
    
if __name__ == "__main__":
    main()

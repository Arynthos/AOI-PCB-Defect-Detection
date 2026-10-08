from ultralytics import YOLO

def main():
    print("Loading the best PyTorch model...")
    # Load the trained model
    model_path = r"K:\tmp\Project\runs\detect\runs/aoi\train_yolov8m-3\weights\best.pt"
    model = YOLO(model_path)
    
    print("Exporting model to TensorRT engine. This might take a few minutes...")
    # Export to TensorRT (this will create best.engine)
    # Note: On first run, it might try to download TensorRT pip dependencies if missing.
    try:
        model.export(format="engine", device=0)
        print("Export complete!")
    except Exception as e:
        print(f"Export failed: {e}")

if __name__ == "__main__":
    main()

from ultralytics import YOLO

def main():
    print("Loading YOLOv8m model...")
    # Load a pretrained model
    model = YOLO("yolov8m.pt")
    
    print("Starting training on AOI Dataset...")
    # Train the model
    results = model.train(
        data=r"K:\tmp\Project\data\data\data.yaml",
        epochs=150,
        imgsz=640,
        batch=8,           # Strictly 8 for 8GB VRAM constraint
        project="runs/aoi",
        name="train_yolov8m",
        device=0,          # Force GPU 0
        plots=True         # Generate result plots automatically
    )
    
    print("Training finished successfully!")

if __name__ == "__main__":
    main()

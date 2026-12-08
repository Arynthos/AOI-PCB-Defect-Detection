import os
from ultralytics import YOLO

def main():
    model_path = "model/best.pt"
    data_yaml = "data/data.yaml"

    print("=" * 60)
    print("Evaluating Model:", model_path)
    print("=" * 60)

    model = YOLO(model_path)

    # Validate on validation split
    print("\n>>> Running Validation on Validation Split ('val')...")
    metrics_val = model.val(
        data=data_yaml,
        split='val',
        imgsz=640,
        batch=8,
        device=0,
        plots=False,
        save_json=False,
        verbose=True
    )

    print("\n" + "=" * 60)
    print("OVERALL METRICS (Validation Set):")
    print("=" * 60)
    print(f"Precision (P):       {metrics_val.results_dict.get('metrics/precision(B)', 0):.4f}")
    print(f"Recall (R):          {metrics_val.results_dict.get('metrics/recall(B)', 0):.4f}")
    print(f"mAP@50:              {metrics_val.results_dict.get('metrics/mAP50(B)', 0):.4f}")
    print(f"mAP@50-95:           {metrics_val.results_dict.get('metrics/mAP50-95(B)', 0):.4f}")
    print(f"Fitness:             {metrics_val.fitness:.4f}")

    # Also compute on test split if available
    test_img_dir = "data/images/test"
    if os.path.exists(test_img_dir) and len(os.listdir(test_img_dir)) > 0:
        print("\n>>> Running Validation on Test Split ('test')...")
        metrics_test = model.val(
            data=data_yaml,
            split='test',
            imgsz=640,
            batch=8,
            device=0,
            plots=False,
            save_json=False,
            verbose=True
        )

        print("\n" + "=" * 60)
        print("OVERALL METRICS (Test Set):")
        print("=" * 60)
        print(f"Precision (P):       {metrics_test.results_dict.get('metrics/precision(B)', 0):.4f}")
        print(f"Recall (R):          {metrics_test.results_dict.get('metrics/recall(B)', 0):.4f}")
        print(f"mAP@50:              {metrics_test.results_dict.get('metrics/mAP50(B)', 0):.4f}")
        print(f"mAP@50-95:           {metrics_test.results_dict.get('metrics/mAP50-95(B)', 0):.4f}")
        print(f"Fitness:             {metrics_test.fitness:.4f}")

if __name__ == "__main__":
    main()

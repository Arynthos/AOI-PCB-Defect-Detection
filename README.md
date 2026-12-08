# AOI PCB Defect Detection

Automated Optical Inspection (AOI) for printed circuit boards. A YOLOv8m detector finds 12 defect classes and is served through a Streamlit web app.

## Results

Evaluated with `eval_metrics.py` on an RTX 4070 Laptop GPU (8 GB), 640 px input, PyTorch.

| Split | Images | Instances | Precision | Recall | mAP@50 | mAP@50-95 |
|-------|-------:|----------:|----------:|-------:|-------:|----------:|
| Validation | 438 | 2565 | 0.970 | 0.957 | 0.969 | 0.591 |
| **Test (held out)** | 220 | 1274 | **0.977** | **0.943** | **0.960** | **0.597** |

Inference speed: about 12 ms per image (about 1.3 ms pre/post-processing included), roughly 80 FPS.

End-to-end latency per image (file read to detections, 100 val images, `benchmark.py`):

| Backend | ms / image |
|---------|-----------:|
| PyTorch (`best.pt`) | 23.7 |
| TensorRT FP32 (`best.engine`) | 17.2 (1.37x faster) |

The checkpoint was picked on the validation split, so the test row is the unbiased figure.

### Per-class (test split)

| Class | Source | P | R | mAP@50 | mAP@50-95 |
|-------|--------|--:|--:|-------:|----------:|
| missing_hole | PKU | 0.978 | 0.979 | 0.970 | 0.548 |
| mouse_bite | PKU | 0.957 | 0.778 | 0.854 | 0.414 |
| open_circuit | PKU | 0.942 | 1.000 | 0.994 | 0.551 |
| short | PKU | 0.973 | 0.966 | 0.966 | 0.458 |
| spur | PKU | 0.975 | 0.808 | 0.863 | 0.443 |
| spurious_copper | PKU | 0.990 | 0.966 | 0.989 | 0.487 |
| open | DeepPCB | 0.995 | 0.995 | 1.000 | 0.704 |
| short_deeppcb | DeepPCB | 0.963 | 0.934 | 0.951 | 0.653 |
| mousebite | DeepPCB | 0.986 | 0.968 | 0.980 | 0.672 |
| spur_deeppcb | DeepPCB | 0.994 | 0.958 | 0.970 | 0.680 |
| copper | DeepPCB | 1.000 | 0.983 | 0.990 | 0.796 |
| pin_hole | DeepPCB | 0.970 | 0.978 | 0.998 | 0.754 |

The weakest classes are the small PKU `mouse_bite` and `spur` defects (recall about 0.8). The test split has only 49 to 54 instances of each, so those numbers are noisy.

## Setup

- **Dataset:** [PKU-Market-PCB](https://robotics.pkusz.edu.cn/resources/dataset/) and [DeepPCB](https://github.com/tangsanli5201/DeepPCB), merged into 12 classes (the two datasets' labels are kept separate; duplicate names get a `_deeppcb` suffix) and split 70/20/10 (1535 / 438 / 220 images, seed 42).
- **Model:** YOLOv8m fine-tuned from COCO weights, 150 epochs, 640 px, batch 8.

## Usage

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt        # install a CUDA build of torch first for GPU

python prepare_data.py   # build data/ from PCB_DATASET/ and DeepPCB/ (place them in the repo root)
python train.py          # train
python eval_metrics.py   # val + test metrics (uses model/best.pt)
python export_model.py   # optional TensorRT export
python benchmark.py      # optional PyTorch vs TensorRT timing (needs the export)
streamlit run app.py     # web app
```

Run all scripts from the repository root. The trained weights are in `model/best.pt`.

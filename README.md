# Experiment 8: Mixed Precision Model Training

## Objective
Compare FP32 training and Automatic Mixed Precision (AMP) using a CNN trained on the CIFAR-10 dataset.

## Hardware and Software
- GPU: NVIDIA GeForce RTX 5060 Ti (16 GB)
- Python: 3.12
- PyTorch: 2.15.0+cu132
- CUDA: 13.2
- Dataset: CIFAR-10
- Training epochs: 5

## Implementation
| File | Description |
|---|---|
| `step0_check.py` | Checks GPU and CUDA availability |
| `lab_common.py` | Dataset loading, CNN model, training and evaluation |
| `step2_fp32.py` | FP32 training |
| `step3_amp.py` | AMP training |
| `step4_batch_sweep.py` | Tests batch sizes 32, 64, 128 and 256 |
| `step5_compare.py` | Generates comparison tables and graphs |
| `results.csv` | Stores experimental results |

## Results

At batch size 128:

| Metric | FP32 | AMP |
|---|---:|---:|
| Average epoch time | 5.79 s | 3.61 s |
| Test accuracy | 61.62% | 63.09% |
| Additional GPU memory | 1018 MB | 769 MB |

AMP achieved approximately **1.60x speedup** and reduced additional GPU memory usage by approximately **24.5%**.

All tested batch sizes completed successfully without an out-of-memory error. The largest tested batch size was 256.

## Comparison Graph

![Mixed Precision Comparison](screenshots/05_comparison_graph.png)

## Screenshots

See the `screenshots` folder for GPU configuration, FP32 training, AMP training, batch-size sweep and comparison graph.

## How to Run

Install dependencies:

```bash
pip install torch torchvision matplotlib
```

Download and extract the CIFAR-10 Python dataset into the `data` folder.

Run:

```bash
python step0_check.py
python step2_fp32.py
python step3_amp.py
python step4_batch_sweep.py
python step5_compare.py
```

## Conclusion

AMP improved training speed and reduced GPU memory usage in most tested batch sizes. The experiment demonstrates the benefits of mixed precision training on a compatible NVIDIA GPU.
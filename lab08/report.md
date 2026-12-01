Lab 8: Quantization, ONNX Export, and Combined Model Compression

Objective

This lab evaluated several techniques for reducing model size and inference cost on Fashion-MNIST. The experiments covered manual 8-bit, 4-bit, and 2-bit symmetric quantization, dynamic and static INT8 quantization, ONNX export and runtime verification, 50% unstructured pruning, a distilled student model, and combinations of pruning or distillation with quantization.

Experimental setup

The baseline was a quantization-ready CNN with two convolutional blocks followed by two fully connected layers. It was trained for four epochs on Fashion-MNIST using a batch size of 128 and the Adam optimizer. The CPU quantization backend detected for this run was FBGEMM. Static quantization used 500 randomly selected training images for calibration. The student used two convolutional blocks with 16 and 32 channels and a 64-unit hidden layer. It was trained for four epochs with temperature 4 and equal weighting of the label loss and teacher-matching loss.

Manual quantization

Manual symmetric quantization was applied to the weights of the baseline's second convolutional layer. Both per-tensor and per-channel scales were tested.

| Precision | Per-tensor MSE | Per-channel MSE |
|---:|---:|---:|
| 8-bit | 6.3778e-7 | 2.3552e-7 |
| 4-bit | 2.0890e-4 | 7.6444e-5 |
| 2-bit | 3.8470e-3 | 2.8369e-3 |

Per-channel quantization consistently produced lower reconstruction error than per-tensor quantization. The difference became substantial at 4 bits and 2 bits, showing that channel-specific scales preserve the weight distribution more accurately. As expected, reducing the precision from 8 to 2 bits greatly increased quantization error.

Quantization, pruning, and distillation results

| Variant | Test accuracy | Model size | CPU latency |
|---|---:|---:|---:|
| Baseline (FP32) | 91.11% | 3.148 MB | 0.526 ms |
| Dynamic Quant (INT8) | 91.03% | 0.845 MB | 0.678 ms |
| Static Quant (INT8) | 91.14% | 0.801 MB | 0.475 ms |
| Pruned (50%) | 92.20% | 3.148 MB | 0.557 ms |
| Pruned + Quant | 92.20% | 0.845 MB | 0.726 ms |
| Distilled Student | 89.38% | 0.407 MB | 0.429 ms |
| Distilled + Quant | 89.31% | 0.119 MB | 0.639 ms |

The baseline was 3.148 MB and reached 91.11% test accuracy. Dynamic quantization reduced the checkpoint to 0.845 MB, a 73.15% reduction, while accuracy decreased only slightly to 91.03%. However, its measured latency increased to 0.678 ms.

Static quantization produced the best INT8 result: accuracy increased to 91.14%, size decreased to 0.801 MB, and latency decreased to 0.475 ms. Compared with the baseline, it reduced size by 74.58% and latency by 9.81% while preserving essentially the same accuracy.

The 50% unstructured-pruned model reached 92.20% accuracy, which was 1.09 percentage points above the baseline. Because pruning zeroed weights but retained the dense tensor dimensions, the checkpoint remained nearly baseline-sized at 3.148 MB. Latency was 0.557 ms, slightly slower than the baseline. Combining pruning with dynamic quantization preserved the 92.20% accuracy and reduced size to 0.845 MB, but latency increased to 0.726 ms.

Knowledge distillation produced a substantially smaller student: 0.407 MB versus 3.148 MB, an 87.07% size reduction. Its test accuracy was 89.38%, 1.73 percentage points below the baseline, and its latency was 0.429 ms, 18.57% lower. After dynamic quantization, the student became only 0.119 MB, a 96.21% reduction relative to the baseline, but accuracy decreased slightly further to 89.31% and latency increased to 0.639 ms.

ONNX export

The baseline was exported to ONNX and executed with ONNX Runtime using the CPU provider. The exported model was 3.147 MB, very close to the 3.148 MB PyTorch checkpoint. The maximum absolute difference between a PyTorch output and the ONNX Runtime output was 1.4305e-6, and all outputs matched within the required 1e-4 tolerance.

ONNX Runtime inference measured 0.147 ms per image in this run, substantially lower than the 0.526 ms measured for direct PyTorch CPU inference. This comparison demonstrates numerical agreement and a fast ONNX deployment path, although the values use different execution runtimes and should not be treated as a direct PyTorch-versus-ONNX implementation benchmark.

Conclusion

Static quantization provided the strongest overall quantized-variant trade-off: the smallest tested INT8 baseline variant, essentially unchanged accuracy, and the lowest quantized latency. Dynamic quantization and pruning-plus-quantization produced large size reductions, but their measured latencies were slower than the baseline.

Pruning alone gave the highest accuracy in the experiment, 92.20%, without changing the dense checkpoint size. Distillation offered the largest architectural size and inference-cost reductions, while accepting a roughly 1.7–1.8 percentage-point accuracy reduction. Quantizing the distilled student achieved the smallest artifact at 0.119 MB, at the cost of additional runtime overhead.

Overall, the results show that compression methods do not optimize every metric at once. Static quantization was the best balanced baseline replacement, pruning was best for accuracy, and the distilled-plus-quantized student was best for absolute model size. ONNX export preserved numerical behavior within the specified tolerance and provided an efficient CPU runtime in this environment.

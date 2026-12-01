import os
import time
import json
import copy
import platform
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.prune as prune
import torch.ao.quantization as quant
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import matplotlib.pyplot as plt
import onnxruntime as ort

os.makedirs("results", exist_ok=True)
torch.manual_seed(42)
np.random.seed(42)


arch = platform.machine().lower()
backend = "qnnpack" if ("arm" in arch or "aarch64" in arch) else "fbgemm"
torch.backends.quantized.engine = backend
print(f"Using Quantization Backend: {backend}")


transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,))
])

train_dataset = datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)
test_dataset = datasets.FashionMNIST(root="./data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

# 500 random training images for static quantization calibration
calib_indices = torch.randperm(len(train_dataset))[:500]
calib_loader = DataLoader(Subset(train_dataset, calib_indices), batch_size=64, shuffle=False)


class QuantizableBaselineCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.quant = quant.QuantStub()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)
        
        self.fc1 = nn.Linear(64 * 7 * 7, 256)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(256, 10)
        self.dequant = quant.DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = x.reshape(x.size(0), -1)
        x = self.relu3(self.fc1(x))
        x = self.fc2(x)
        x = self.dequant(x)
        return x

    def fuse_model(self):
        quant.fuse_modules(self, [["conv1", "relu1"], ["conv2", "relu2"], ["fc1", "relu3"]], inplace=True)

class StudentCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.quant = quant.QuantStub()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 7 * 7, 64)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(64, 10)
        self.dequant = quant.DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = x.reshape(x.size(0), -1)
        x = self.relu3(self.fc1(x))
        x = self.fc2(x)
        x = self.dequant(x)
        return x


def train_model(model, epochs=4, lr=1e-3):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
    return model

def evaluate_accuracy(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            preds = model(x).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return 100.0 * correct / total

def measure_cpu_latency(model, runs=150):
    model.eval()
    dummy = torch.randn(1, 1, 28, 28)
    for _ in range(15):
        _ = model(dummy)
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(runs):
            _ = model(dummy)
    return ((time.perf_counter() - t0) / runs) * 1000.0

def get_size_mb(model, filename):
    path = os.path.join("results", filename)
    torch.save(model.state_dict(), path)
    return os.path.getsize(path) / (1024 * 1024)


def manual_quantization_experiment(weight_tensor):
    print("\n--- Step 1: Manual Symmetric Quantization ---")
    w = weight_tensor.detach().cpu()
    manual_results = {}

    for bits in [8, 4, 2]:
        qmax = (2 ** (bits - 1)) - 1  # 127 for 8-bit, 7 for 4-bit, 1 for 2-bit
        qmin = -qmax

        
        scale_tensor = w.abs().max() / qmax
        q_tensor = torch.clamp(torch.round(w / scale_tensor), qmin, qmax)
        dequant_tensor = q_tensor * scale_tensor
        mse_tensor = F.mse_loss(dequant_tensor, w).item()

        # Per-Channel Symmetric Quantization (along output channels, dim=0)
        dims = tuple(range(1, w.ndim))
        max_per_ch = w.abs().amax(dim=dims, keepdim=True)
        scale_ch = torch.clamp(max_per_ch / qmax, min=1e-8)
        q_ch = torch.clamp(torch.round(w / scale_ch), qmin, qmax)
        dequant_ch = q_ch * scale_ch
        mse_ch = F.mse_loss(dequant_ch, w).item()

        manual_results[f"{bits}_bit"] = {"per_tensor_mse": mse_tensor, "per_channel_mse": mse_ch}
        print(f"{bits}-bit | Per-Tensor MSE: {mse_tensor:.6e} | Per-Channel MSE: {mse_ch:.6e}")

    return manual_results


if __name__ == "__main__":
    all_metrics = {"backend": backend}

    # Train Baseline FP32
    print("Training Baseline FP32 Model...")
    baseline = train_model(QuantizableBaselineCNN(), epochs=4)
    all_metrics["manual_quant"] = manual_quantization_experiment(baseline.conv2.weight)

    variants = {}
    variants["Baseline (FP32)"] = {
        "acc": evaluate_accuracy(baseline, test_loader),
        "size_mb": get_size_mb(baseline, "baseline_fp32.pt"),
        "latency_ms": measure_cpu_latency(baseline)
    }

    
    print("\n--- Step 2: Post-Training Dynamic Quantization ---")
    dyn_quant = quant.quantize_dynamic(copy.deepcopy(baseline), {nn.Linear}, dtype=torch.qint8)
    variants["Dynamic Quant (INT8)"] = {
        "acc": evaluate_accuracy(dyn_quant, test_loader),
        "size_mb": get_size_mb(dyn_quant, "dynamic_quant.pt"),
        "latency_ms": measure_cpu_latency(dyn_quant)
    }

    
    print("--- Step 3: Post-Training Static Quantization ---")
    stat_prep = copy.deepcopy(baseline).eval()
    stat_prep.fuse_model()
    stat_prep.qconfig = quant.get_default_qconfig(backend)
    quant.prepare(stat_prep, inplace=True)
    with torch.no_grad():
        for x, _ in calib_loader:
            stat_prep(x)
    stat_quant = quant.convert(stat_prep, inplace=False)
    variants["Static Quant (INT8)"] = {
        "acc": evaluate_accuracy(stat_quant, test_loader),
        "size_mb": get_size_mb(stat_quant, "static_quant.pt"),
        "latency_ms": measure_cpu_latency(stat_quant)
    }

    
    print("\n--- Step 4: ONNX Export & Runtime Verification ---")
    baseline.eval()
    dummy_input = torch.randn(1, 1, 28, 28)
    onnx_path = "results/model.onnx"
    torch.onnx.export(
        baseline, dummy_input, onnx_path,
        input_names=["input"], output_names=["output"],
        opset_version=14
    )
    with torch.no_grad():
        pt_out = baseline(dummy_input).numpy()

    ort_session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ort_out = ort_session.run(None, {"input": dummy_input.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    matches = bool(np.allclose(pt_out, ort_out, atol=1e-4))

    for _ in range(15):
        ort_session.run(None, {"input": dummy_input.numpy()})
    t0 = time.perf_counter()
    for _ in range(150):
        ort_session.run(None, {"input": dummy_input.numpy()})
    onnx_latency = ((time.perf_counter() - t0) / 150) * 1000.0

    all_metrics["onnx"] = {
        "max_abs_diff": max_diff,
        "within_1e_4": matches,
        "onnx_latency_ms": onnx_latency,
        "onnx_size_mb": os.path.getsize(onnx_path) / (1024 * 1024)
    }
    print(f"ONNX Max Diff: {max_diff:.2e} | Matches (<1e-4): {matches} | ORT Latency: {onnx_latency:.3f} ms")

    
    print("\n--- Step 5: Combined Compression + Quantization ---")
    # Pruned (50% L1)
    pruned = copy.deepcopy(baseline)
    for mod in [pruned.conv1, pruned.conv2, pruned.fc1]:
        prune.l1_unstructured(mod, name="weight", amount=0.5)
    train_model(pruned, epochs=2, lr=5e-4)
    for mod in [pruned.conv1, pruned.conv2, pruned.fc1]:
        prune.remove(mod, "weight")
    variants["Pruned (50%)"] = {
        "acc": evaluate_accuracy(pruned, test_loader),
        "size_mb": get_size_mb(pruned, "pruned.pt"),
        "latency_ms": measure_cpu_latency(pruned)
    }

    
    pruned_quant = quant.quantize_dynamic(copy.deepcopy(pruned), {nn.Linear}, dtype=torch.qint8)
    variants["Pruned + Quant"] = {
        "acc": evaluate_accuracy(pruned_quant, test_loader),
        "size_mb": get_size_mb(pruned_quant, "pruned_quant.pt"),
        "latency_ms": measure_cpu_latency(pruned_quant)
    }

    
    student = StudentCNN()
    opt = torch.optim.Adam(student.parameters(), lr=1e-3)
    T, alpha = 4.0, 0.5
    baseline.eval()
    for _ in range(4):
        student.train()
        for x, y in train_loader:
            opt.zero_grad()
            s_out = student(x)
            with torch.no_grad():
                t_out = baseline(x)
            loss = alpha * F.cross_entropy(s_out, y) + (1 - alpha) * (T ** 2) * F.kl_div(
                F.log_softmax(s_out / T, dim=1), F.softmax(t_out / T, dim=1), reduction="batchmean"
            )
            loss.backward()
            opt.step()
    variants["Distilled Student"] = {
        "acc": evaluate_accuracy(student, test_loader),
        "size_mb": get_size_mb(student, "distilled.pt"),
        "latency_ms": measure_cpu_latency(student)
    }

    
    distilled_quant = quant.quantize_dynamic(copy.deepcopy(student), {nn.Linear}, dtype=torch.qint8)
    variants["Distilled + Quant"] = {
        "acc": evaluate_accuracy(distilled_quant, test_loader),
        "size_mb": get_size_mb(distilled_quant, "distilled_quant.pt"),
        "latency_ms": measure_cpu_latency(distilled_quant)
    }

    all_metrics["variants"] = variants
    for name, m in variants.items():
        print(f"{name:<22} | Acc: {m['acc']:.2f}% | Size: {m['size_mb']:.3f} MB | Latency: {m['latency_ms']:.3f} ms")


    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    names = list(variants.keys())
    accs = [variants[n]["acc"] for n in names]
    lats = [variants[n]["latency_ms"] for n in names]
    sizes = [variants[n]["size_mb"] for n in names]

    ax1.scatter(lats, accs, color="royalblue", s=80)
    for i, txt in enumerate(names):
        ax1.annotate(txt, (lats[i], accs[i]), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax1.set_xlabel("CPU Latency (ms / image)")
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.set_title("Accuracy vs. Latency")
    ax1.grid(True)

    ax2.scatter(sizes, accs, color="darkorange", s=80)
    for i, txt in enumerate(names):
        ax2.annotate(txt, (sizes[i], accs[i]), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax2.set_xlabel("Model Size (MB)")
    ax2.set_ylabel("Test Accuracy (%)")
    ax2.set_title("Accuracy vs. Model Size")
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig("results/variant_tradeoffs.png")
    plt.close()

    with open("results/metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=4)
    print("\nSaved all Lab 8 outputs to results/ directory.")
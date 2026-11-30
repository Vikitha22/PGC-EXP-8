
import csv
import matplotlib.pyplot as plt

# Read results and keep the latest measured run
latest = {}

with open("results.csv", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        key = (row["mode"], int(row["batch_size"]))
        latest[key] = row

batch_sizes = [32, 64, 128, 256]

fp32 = [latest[("FP32", b)] for b in batch_sizes]
amp = [latest[("AMP", b)] for b in batch_sizes]

print("\nFINAL COMPARISON")
print("-" * 85)
print(
    f"{'Batch':<10}{'FP32 Time':<14}{'AMP Time':<14}"
    f"{'FP32 Acc':<14}{'AMP Acc':<14}"
)
print("-" * 85)

for f, a in zip(fp32, amp):
    print(
        f"{int(f['batch_size']):<10}"
        f"{float(f['avg_epoch_s']):<14.2f}"
        f"{float(a['avg_epoch_s']):<14.2f}"
        f"{float(f['final_acc']):<14.2f}"
        f"{float(a['final_acc']):<14.2f}"
    )

print("\nMEMORY COMPARISON")
for f, a in zip(fp32, amp):
    print(
        f"Batch {f['batch_size']}: "
        f"FP32={f['peak_mem_mb']} MB, "
        f"AMP={a['peak_mem_mb']} MB"
    )

# Calculate overall improvements at batch size 128
f128 = latest[("FP32", 128)]
a128 = latest[("AMP", 128)]

speedup = float(f128["avg_epoch_s"]) / float(a128["avg_epoch_s"])
memory_saving = (
    (int(f128["peak_mem_mb"]) - int(a128["peak_mem_mb"]))
    / int(f128["peak_mem_mb"])
) * 100

print(f"\nBatch 128 speedup: {speedup:.2f}x")
print(f"Batch 128 memory saving: {memory_saving:.2f}%")

print("\nLargest tested batch size without OOM: 256")

# Plot comparison charts
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

width = 0.35
positions = range(len(batch_sizes))

# Training time
axes[0].bar(
    [p - width / 2 for p in positions],
    [float(r["avg_epoch_s"]) for r in fp32],
    width,
    label="FP32"
)
axes[0].bar(
    [p + width / 2 for p in positions],
    [float(r["avg_epoch_s"]) for r in amp],
    width,
    label="AMP"
)
axes[0].set_title("Average Epoch Time")
axes[0].set_ylabel("Seconds")
axes[0].set_xticks(list(positions))
axes[0].set_xticklabels(batch_sizes)
axes[0].set_xlabel("Batch Size")
axes[0].legend()

# Accuracy
axes[1].bar(
    [p - width / 2 for p in positions],
    [float(r["final_acc"]) for r in fp32],
    width,
    label="FP32"
)
axes[1].bar(
    [p + width / 2 for p in positions],
    [float(r["final_acc"]) for r in amp],
    width,
    label="AMP"
)
axes[1].set_title("Test Accuracy")
axes[1].set_ylabel("Accuracy (%)")
axes[1].set_xticks(list(positions))
axes[1].set_xticklabels(batch_sizes)
axes[1].set_xlabel("Batch Size")
axes[1].legend()

# Peak memory
axes[2].bar(
    [p - width / 2 for p in positions],
    [int(r["peak_mem_mb"]) for r in fp32],
    width,
    label="FP32"
)
axes[2].bar(
    [p + width / 2 for p in positions],
    [int(r["peak_mem_mb"]) for r in amp],
    width,
    label="AMP"
)
axes[2].set_title("Peak Additional GPU Memory")
axes[2].set_ylabel("Memory (MB)")
axes[2].set_xticks(list(positions))
axes[2].set_xticklabels(batch_sizes)
axes[2].set_xlabel("Batch Size")
axes[2].legend()

plt.tight_layout()
plt.savefig("comparison.png", dpi=300)
plt.show()

print("\nGraph saved as comparison.png")

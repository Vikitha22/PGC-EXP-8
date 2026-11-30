
import lab_common as lab

print("=" * 50)
print("FP32 BASELINE TRAINING")
print("Dataset:", lab.DATASET)
print("GPU:", lab.device)
print("Batch size: 128")
print("Epochs:", lab.EPOCHS)
print("=" * 50)

result = lab.run_experiment(
    use_amp=False,
    batch_size=128,
    epochs=lab.EPOCHS
)

lab.save_result(result)

print("\nFP32 TRAINING COMPLETED")
print("Results:", result)

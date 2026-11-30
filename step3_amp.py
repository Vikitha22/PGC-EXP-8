
import lab_common as lab

print("=" * 50)
print("AMP TRAINING")
print("Dataset:", lab.DATASET)
print("GPU:", lab.device)
print("Batch size: 128")
print("Epochs:", lab.EPOCHS)
print("Precision: FP16 + FP32")
print("=" * 50)

result = lab.run_experiment(
    use_amp=True,
    batch_size=128,
    epochs=lab.EPOCHS
)

lab.save_result(result)

print("\nAMP TRAINING COMPLETED")
print("Results:", result)

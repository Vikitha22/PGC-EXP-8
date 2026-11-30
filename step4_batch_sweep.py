
import torch
import lab_common as lab

BATCH_SIZES = [32, 64, 128, 256]
MODES = [False, True]

print("=" * 60)
print("WARMED-UP BATCH SIZE PERFORMANCE SWEEP")
print("=" * 60)

for use_amp in MODES:
    mode = "AMP" if use_amp else "FP32"

    print(f"\nPreparing {mode} mode")

    for batch_size in BATCH_SIZES:
        print(f"\nWarming up {mode}, batch={batch_size}")

        # Warm-up run: do not save its result
        lab.run_experiment(
            use_amp=use_amp,
            batch_size=batch_size,
            epochs=lab.EPOCHS
        )

        torch.cuda.empty_cache()

        print(f"Measuring {mode}, batch={batch_size}")

        # Actual measured run
        result = lab.run_experiment(
            use_amp=use_amp,
            batch_size=batch_size,
            epochs=lab.EPOCHS
        )

        lab.save_result(result)
        print("SAVED:", result)

print("\nWARMED-UP SWEEP COMPLETED")

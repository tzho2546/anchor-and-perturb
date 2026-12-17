import gc
import time
import torch
from anp_main import run_experiment


COMMON_MMM_KWARGS = {
    "map_name": "MMM",
    "total_episodes": 4500,
    "explore_stop": 1000,
    "auto_threshold": 0.09,
    "auto_pulse_duration": 200,
    "pulse_max_count": 2,
    "min_pulse_gap": 800,
    "phi": 1.8,
}

COMMON_2S3Z_KWARGS = {
    "map_name": "2s3z",
    "total_episodes": 4500,
    "explore_stop": 1000,
    "auto_pulse_duration": 200,
    "pulse_max_count": 2,
    "min_pulse_gap": 800,
    "phi": 1.8,
}

BATCH_JOBS = [
    # Seed 123: skip the Ep 950–1000 (0.90 WR, max_L ~0.10) peak, catch the Ep 1075+ regression spike
    {
        "label": "2s3z_s123_anp_auto",
        "kwargs": {
            **COMMON_2S3Z_KWARGS,
            "mode": "anp_auto",
            "seed": 123,
            "auto_borderline": 1050,
            "auto_threshold": 0.12,
        },
    },
]


def main():
    total_start = time.time()
    for idx, job in enumerate(BATCH_JOBS, start=1):
        label = job["label"]
        print(f"\n{'*' * 70}")
        print(f"[BATCH {idx}/{len(BATCH_JOBS)}] Starting {label}")
        print(f"{'*' * 70}")

        t0 = time.time()
        try:
            run_experiment(**job["kwargs"])
        except Exception as e:
            print(f"\n[BATCH ERROR] {label} failed: {e}")
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        elapsed_min = (time.time() - t0) / 60.0
        print(f"[BATCH {idx}/{len(BATCH_JOBS)}] Finished {label} in {elapsed_min:.1f} min")

    total_min = (time.time() - total_start) / 60.0
    print(f"\nAll {len(BATCH_JOBS)} batch jobs completed in {total_min:.1f} min.")


if __name__ == "__main__":
    main()
import datetime
import json
import os
import random
import subprocess
import sys

CONFIG = {
    "n_runs": 2,
    "min_explore_stop": 800,
    "max_explore_stop": 1800,
}

MAP_NAME = "2s3z"
MAIN_SCRIPT = "anp_crash_main.py"
TOTAL_EPISODES = 4500
STOP_DELAY = 350


def main():
    n_runs = CONFIG["n_runs"]
    lo = CONFIG["min_explore_stop"]
    hi = CONFIG["max_explore_stop"]
    if lo > hi:
        raise ValueError("min_explore_stop must be <= max_explore_stop")

    rng = random.SystemRandom()
    seeds = rng.sample(range(0, 100), k=n_runs)
    jobs = [(s, rng.randint(lo, hi)) for s in seeds]

    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    script_path = os.path.abspath(MAIN_SCRIPT)

    print(f"\nBATCH | {MAP_NAME} | {n_runs} runs | explore_stop in [{lo}, {hi}] | jobs={jobs}\n")

    runs_out = []
    for idx, (seed, exp_stop) in enumerate(jobs, start=1):
        run_summary = f"run_summary_{MAP_NAME}_seed{seed}_exp{exp_stop}_{ts}.json"
        cmd = [
            sys.executable,
            script_path,
            "--map", MAP_NAME,
            "--seed", str(seed),
            "--explore-stop", str(exp_stop),
            "--total-episodes", str(TOTAL_EPISODES),
            "--stop-delay", str(STOP_DELAY),
            "--summary-out", run_summary,
        ]
        print(f">>> [{idx}/{n_runs}] seed={seed}, explore_stop={exp_stop}")
        proc = subprocess.run(cmd)
        if proc.returncode != 0:
            print(f">>> [FAILED] seed={seed}, rc={proc.returncode}")
            runs_out.append({
                "map_name": MAP_NAME,
                "seed": seed,
                "explore_stop": exp_stop,
                "returncode": proc.returncode,
                "precrash_dossiers": [],
            })
            continue
        if os.path.exists(run_summary):
            with open(run_summary, "r") as f:
                runs_out.append(json.load(f))

    out_path = f"batch_precrash_summary_{MAP_NAME}_{ts}.json"
    with open(out_path, "w") as f:
        json.dump({"config": CONFIG, "jobs": jobs, "runs": runs_out}, f, indent=2)

    print(f"\n>>> Saved batch summary: {out_path}")
    for r in runs_out:
        if r.get("returncode", 0) != 0:
            print(f"  Seed {r['seed']:2d} (exp={r['explore_stop']:4d}) | FAILED rc={r['returncode']}")
            continue
        print(
            f"  Seed {r['seed']:2d} (exp={r['explore_stop']:4d}) | "
            f"Crashes={r['crash_eps']} | Anchor=Ep {r['anchor_ep']} (A{r['anchor_target']}) | "
            f"Stopped=Ep {r['stopped_ep']}"
        )


if __name__ == "__main__":
    main()
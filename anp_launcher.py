import datetime
import json
import os
import random
import subprocess
import sys
from typing import Any, Dict, List, Optional

CONFIG = {
    "n_runs": 2,
    "min_explore_stop": 800,
    "max_explore_stop": 1800,
    "detector": "mfveto",
    "skip_vanilla_if_no_pulse": False,  # True saves compute when AnP fires 0 pulses
}

MAP_NAME = "3s5z"
MAIN_SCRIPT = "anp_full_auto.py"
TOTAL_EPISODES = 4500
COEFF = 13
STOP_DELAY = int(TOTAL_EPISODES / COEFF)


def _run_one(
    cmd: List[str],
    summary_path: str,
    seed: int,
    exp_stop: int,
    variant: str,
) -> Dict[str, Any]:
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        print(f">>> [FAILED:{variant}] seed={seed}, rc={proc.returncode}")
        return {
            "map_name": MAP_NAME,
            "variant": variant,
            "seed": seed,
            "explore_stop": exp_stop,
            "returncode": proc.returncode,
            "precrash_dossiers": [],
        }

    if os.path.exists(summary_path):
        with open(summary_path, "r") as f:
            data = json.load(f)
        data["variant"] = variant
        return data

    print(f">>> [WARN:{variant}] seed={seed} finished rc=0 but missing {summary_path}")
    return {
        "map_name": MAP_NAME,
        "variant": variant,
        "seed": seed,
        "explore_stop": exp_stop,
        "summary_missing": True,
        "precrash_dossiers": [],
    }


def _fmt_run(label: str, r: Optional[Dict[str, Any]]) -> str:
    if r is None:
        return f"    {label:7s} | NONE"
    if r.get("skipped"):
        return f"    {label:7s} | SKIPPED ({r.get('reason', '')})"
    if r.get("returncode", 0) != 0:
        return f"    {label:7s} | FAILED rc={r['returncode']}"
    if r.get("summary_missing"):
        return f"    {label:7s} | SUMMARY MISSING"

    triggers = r.get("crash_eps", r.get("trigger_eps", []))
    pulses = r.get("pulses", [])
    if pulses:
        details = ", ".join(f"A{p['target']}@{p['start_ep']}..{p['end_ep']}" for p in pulses)
        pulse_str = f"{len(pulses)} ({details})"
    else:
        pulse_str = "0"

    return (
        f"    {label:7s} | Triggers={triggers} | "
        f"Anchor=Ep {r.get('anchor_ep', -1)} (A{r.get('anchor_target', -1)}) | "
        f"Pulses={pulse_str} | Stopped=Ep {r.get('stopped_ep', -1)}"
    )


def main():
    n_runs = CONFIG["n_runs"]
    lo = CONFIG["min_explore_stop"]
    hi = CONFIG["max_explore_stop"]
    detector = CONFIG["detector"]
    skip_no_pulse = CONFIG["skip_vanilla_if_no_pulse"]

    if lo > hi:
        raise ValueError("min_explore_stop must be <= max_explore_stop")

    rng = random.SystemRandom()
    seeds = rng.sample(range(0, 100), k=n_runs)
    jobs = [(s, rng.randint(lo, hi)) for s in seeds]

    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    script_path = os.path.abspath(MAIN_SCRIPT)

    print(
        f"\nPAIRED BATCH | {MAP_NAME} | det={detector} | {n_runs} pairs | "
        f"explore_stop in [{lo}, {hi}] | skip_vanilla_if_no_pulse={skip_no_pulse} | jobs={jobs}\n"
    )

    pairs_out = []
    for idx, (seed, exp_stop) in enumerate(jobs, start=1):
        base_cmd = [
            sys.executable,
            script_path,
            "--map", MAP_NAME,
            "--seed", str(seed),
            "--explore-stop", str(exp_stop),
            "--total-episodes", str(TOTAL_EPISODES),
            "--stop-delay", str(STOP_DELAY),
            "--detector", detector,
        ]

        # 1) AnP run (detector + pulse enabled)
        anp_summary = f"run_summary_{MAP_NAME}_anp_seed{seed}_exp{exp_stop}_{ts}.json"
        print(f">>> [{idx}/{n_runs} ANP] seed={seed}, explore_stop={exp_stop}")
        anp_res = _run_one(
            base_cmd + ["--summary-out", anp_summary],
            anp_summary,
            seed,
            exp_stop,
            variant="anp",
        )

        # 2) Matched vanilla run immediately after (exact same params, pulse off)
        if anp_res.get("returncode", 0) != 0:
            van_res: Dict[str, Any] = {"skipped": True, "reason": "anp_failed"}
            print(f">>> [{idx}/{n_runs} VANILLA] SKIPPED (AnP failed)")
        elif skip_no_pulse and ("pulses" in anp_res) and len(anp_res["pulses"]) == 0:
            van_res = {"skipped": True, "reason": "no_pulse_fired"}
            print(f">>> [{idx}/{n_runs} VANILLA] SKIPPED (AnP fired 0 pulses)")
        else:
            van_summary = f"run_summary_{MAP_NAME}_vanilla_seed{seed}_exp{exp_stop}_{ts}.json"
            print(f">>> [{idx}/{n_runs} VANILLA] seed={seed}, explore_stop={exp_stop}")
            van_res = _run_one(
                base_cmd + ["--detect-only", "--no-save-anchor", "--summary-out", van_summary],
                van_summary,
                seed,
                exp_stop,
                variant="vanilla",
            )

        pairs_out.append({
            "map_name": MAP_NAME,
            "seed": seed,
            "explore_stop": exp_stop,
            "detector": detector,
            "anp": anp_res,
            "vanilla": van_res,
        })

    out_path = f"batch_paired_summary_{MAP_NAME}_{ts}.json"
    with open(out_path, "w") as f:
        json.dump(
            {
                "config": CONFIG,
                "map_name": MAP_NAME,
                "total_episodes": TOTAL_EPISODES,
                "stop_delay": STOP_DELAY,
                "jobs": jobs,
                "pairs": pairs_out,
            },
            f,
            indent=2,
        )

    print(f"\n>>> Saved paired batch summary: {out_path}")
    for p in pairs_out:
        print(f"  Seed {p['seed']:2d} (exp={p['explore_stop']:4d})")
        print(_fmt_run("ANP", p["anp"]))
        print(_fmt_run("VANILLA", p["vanilla"]))


if __name__ == "__main__":
    main()
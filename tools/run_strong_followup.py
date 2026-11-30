"""Complete conditional seed expansion after the already-running seed-zero pilot."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from strong_joint_common import OUT, ROOT, write_json


def launch(arguments, log_name):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    log = (OUT / log_name).open("w", encoding="utf-8")
    process = subprocess.Popen([sys.executable, "-u", *arguments], cwd=ROOT, env=env,
                               stdout=log, stderr=subprocess.STDOUT,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return process, log


def finish(jobs):
    while any(process.poll() is None for process, _ in jobs):
        time.sleep(5)
    for process, log in jobs:
        log.close()
        if process.returncode:
            raise RuntimeError(f"Stage failed with exit code {process.returncode}; inspect its log")


def main():
    pilot = OUT / "pilot/seed-0/results.json"
    while not pilot.exists():
        time.sleep(5)
    result = json.loads(pilot.read_text(encoding="utf-8"))
    print("Pilot expansion decision:", result["expand_modes"], flush=True)
    subprocess.run([sys.executable, "tools/strong_joint_report.py"], cwd=ROOT, check=True)
    if result["expand_modes"]:
        jobs = []
        for seed in (1, 2):
            completion = OUT / f"pretrain/retrained-label-seed{seed}/training_complete.json"
            if not completion.exists():
                jobs.append(launch([
                    "tools/reproduce_team_final.py", "train", "--seed", str(seed),
                    "--pairs", str(OUT / "development/pairs.npz"), "--power", str(OUT / "development/band_power.npz"),
                    "--out", str(OUT / "pretrain")], f"pretrain-seed{seed}.log"))
        finish(jobs)
        jobs = []
        for seed in (1, 2):
            if not (OUT / f"pilot/seed-{seed}/results.json").exists():
                jobs.append(launch(["tools/strong_joint_experiment.py", "--seed", str(seed)], f"pilot-seed{seed}.log"))
        finish(jobs)
    subprocess.run([sys.executable, "tools/strong_joint_report.py"], cwd=ROOT, check=True)
    write_json(OUT / "completion.json", {"status": "complete", "pilot_expansion_modes": result["expand_modes"],
                                         "expanded_training_seeds": [0, 1, 2] if result["expand_modes"] else [0]})
    print("Inference comparison and conditional joint-learning follow-up complete", flush=True)


if __name__ == "__main__":
    main()

"""Phase 2 reproduction check: the --city generalisation leaves the default (Jilin) outputs unchanged.

Reruns the archived Jilin audit, dispatch replay and operational replays and compares each output
byte for byte with manuscript_results/. Run from this directory:
    OPENBLAS_NUM_THREADS=1 python check_phase2_reproduce.py [--csv PATH] [--scratch DIR]
"""

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "manuscript_results"
DEFAULT_CSV = HERE.parent / "pickcast" / "code" / "data_cache" / "pickup_jl.csv"
OPERATIONAL = {
    "tight": [], "wide": ["--window-minutes", "120"],
    "buffered": ["--window-minutes", "120", "--closing-buffer", "30"],
    "tight_dwell": ["--handoff-minutes", "2"],
    "buffered_dwell": ["--window-minutes", "120", "--closing-buffer", "30", "--handoff-minutes", "2"],
}


def run(command, stdout=None):
    subprocess.run([sys.executable, *command], cwd=HERE, check=True, stdout=stdout)


def main(csv, scratch):
    scratch.mkdir(parents=True, exist_ok=True)
    jobs = {}

    def audit():
        run(["run_lade_appointment_audit.py", "--csv", str(csv), "--output", str(scratch / "appointment_lade.csv")])
        return scratch / "appointment_lade.csv", RESULTS / "appointment_lade.csv"

    def dispatch():
        with (scratch / "lade_dispatch.txt").open("w") as out:
            run(["run_lade_dispatch.py", "--csv", str(csv)], stdout=out)
        return scratch / "lade_dispatch.txt", RESULTS / "lade_dispatch.txt"

    def operational(name):
        daily = scratch / f"daily_{name}.csv"
        run(["run_operational_replay.py", "--suite", "lade", "--csv", str(csv), "--output", str(daily),
             *OPERATIONAL[name]], stdout=subprocess.DEVNULL)
        summary = scratch / f"operational_lade_{name}.csv"
        run(["summarize_operational_replay.py", str(daily), str(summary)])
        return summary, RESULTS / f"operational_lade_{name}.csv"

    tasks = [audit, dispatch] + [lambda n=n: operational(n) for n in OPERATIONAL]
    ok = True
    with ThreadPoolExecutor(4) as pool:
        for new, old in pool.map(lambda f: f(), tasks):
            same = new.read_bytes() == old.read_bytes()
            ok &= same
            print(f"{'IDENTICAL' if same else 'DIFFERENT'}  {old.name}")
    print("ALL IDENTICAL" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--scratch", type=Path, default=Path("/tmp/ipr_phase2_check"))
    arguments = parser.parse_args()
    sys.exit(main(arguments.csv, arguments.scratch))

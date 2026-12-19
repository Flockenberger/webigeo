"""Copies the last screenshot of each run of the `figures` batch to <figures>/<config>.png.

    python collect_figures.py label_benchmarks/<machine>_<stamp> thesis/figures
"""

import re
import shutil
import sys
from pathlib import Path


def main():
    run_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)

    latest = {}
    for png in run_dir.glob("figures__*__t*.png"):
        match = re.fullmatch(r"figures__.+?__(.+)__t([\d.]+)\.png", png.name)
        if match:
            config, time_s = match.group(1), float(match.group(2))
            if config not in latest or time_s > latest[config][0]:
                latest[config] = (time_s, png)

    if not latest:
        sys.exit(f"no screenshots of the figures batch in {run_dir}")

    for config, (_, png) in sorted(latest.items()):
        shutil.copy(png, out_dir / f"{config}.png")
        print(f"{png.name} -> {config}.png")


if __name__ == "__main__":
    main()

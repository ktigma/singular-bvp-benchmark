"""Generate the paper's seven table bodies and six figures from local inputs."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def run(name, *args):
    subprocess.run([sys.executable, ROOT / "code" / (name + ".py"), *args], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "build")
    opts = parser.parse_args()
    data, out = opts.results.resolve(), opts.out.resolve()
    tables, figures = out / "tables", out / "figures"
    for folder in (tables, figures):
        folder.mkdir(parents=True, exist_ok=True)
    with (ROOT / "results/test_problems.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.reader(f))[1:]
    if [r[0] for r in rows] != [f"P{i}" for i in range(1, 8)] or any(len(r) != 6 for r in rows):
        raise ValueError("Invalid problem catalogue")
    (tables / "tab_problems.tex").write_text(
        "".join(" & ".join(r) + r"\\" + "\n" for r in rows), encoding="utf8")
    run("results_tables", data, tables)
    run("revision_summary", data, tables)
    run("make_figures", data, figures)
    run("make_fig5_inverse", data, figures)
    print("Outputs:", out)


if __name__ == "__main__":
    main()

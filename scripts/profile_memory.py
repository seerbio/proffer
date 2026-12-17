"""Profile real-data inference in fresh processes, independently of pytest."""

import argparse
import csv
from multiprocessing.connection import Connection, Pipe
import subprocess
from pathlib import Path
import sys
from time import monotonic

import psutil


def run_inference(conn, n, heuristic, solver):
    # Import in the child so the baseline includes normal package imports.
    import joblib
    import polars as pl

    from proffer.infer import infer

    # Match tests/conftest.py::real_precursors, including tie ordering.
    table = (
        pl.scan_parquet("data/precursors.parquet")
        .with_row_index("_source_row")
        .sort(["precursor-qvalue", "_source_row"])
        .select(
            sequence="PeptideStringWithMods",
            proteins="proteins",
            qvalue="precursor-qvalue",
            errprob="precursor-errprob",
        )
        .limit(n)
    )
    conn.send(joblib.cpu_count())
    while conn.recv():
        result = infer(
            table,
            heuristic=heuristic,
            qvalue_column="qvalue",
            errprob_column="errprob",
            parallel_kwargs=None if solver == "numba" else {},
        )
        conn.send(result.height)
        conn.recv()  # Hold the result until the final sample.
        del result
        conn.send("ready")


def sample(root, *, full):
    """Sum resident and optionally proportional memory across the tree."""
    rss = pss = 0
    children = root.children(recursive=True)
    for process in [root, *children]:
        try:
            info = (
                process.memory_full_info() if full else process.memory_info()
            )
        except psutil.NoSuchProcess:
            if process == root:
                raise
            continue
        rss += info.rss
        if full:
            pss += info.pss
    return rss / 2**20, pss / 2**20, len(children)


def profile(n, heuristic, solver, start):
    parent, child = Pipe()
    cmd = [
        sys.executable,
        "-m",
        "scripts.profile_memory",
        "--worker",
        str(child.fileno()),
        str(n),
        heuristic,
        solver,
    ]
    records = []
    with parent, child, subprocess.Popen(
        cmd, pass_fds=(child.fileno(),)
    ) as worker:
        child.close()
        try:
            cpus = parent.recv()
            root = psutil.Process(worker.pid)
            for phase in ("cold", "warm"):
                rss0, pss0, children = sample(root, full=True)
                rss, pss = rss0, pss0
                samples = 0
                next_full = monotonic()
                parent.send(True)
                while True:
                    done = parent.poll(0.005)
                    # Reading PSS walks page tables, so sample it less often.
                    full = done or monotonic() >= next_full
                    r, p, count = sample(root, full=full)
                    if full:
                        next_full = monotonic() + 0.05
                    rss = max(rss, r)
                    pss = max(pss, p)
                    children = max(children, count)
                    samples += 1
                    if done:
                        break
                rows = parent.recv()
                records.append(
                    dict(
                        n=n,
                        h=heuristic,
                        solver=solver,
                        phase=phase,
                        cpus=cpus,
                        rows=rows,
                        children=children,
                        rss0=rss0,
                        rss=rss,
                        pss0=pss0,
                        pss=pss,
                        samples=samples,
                        elapsed=monotonic() - start,
                    )
                )
                parent.send("release")
                parent.recv()
            parent.send(False)
            worker.wait()
        finally:
            if worker.poll() is None:
                worker.terminate()
            worker.wait()
    if worker.returncode:
        raise RuntimeError(f"Inference worker exited with {worker.returncode}")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New CSV file")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[1000, 8000, 32000, 64000]
    )
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("Linux is required for process-tree PSS measurements")
    if args.repeats < 1 or min(args.sizes) < 1:
        parser.error("Sizes and repeats must be positive")
    import polars as pl

    available = (
        pl.scan_parquet("data/precursors.parquet")
        .select(pl.len())
        .collect()
        .item()
    )
    if max(args.sizes) > available:
        parser.error(f"Only {available} precursors available")
    cases = [(n, "len") for n in sorted(set(args.sizes))]
    cases.extend((max(args.sizes), h) for h in ("nsp", "qvalue", "errprob"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    start = monotonic()
    with args.output.open("x", newline="") as output:
        writer = None
        solvers = ["numba", "legacy"]
        for repeat in range(args.repeats):
            for n, h in cases:
                for solver in solvers:
                    print(
                        f"{repeat + 1}/{args.repeats} {n} {h} {solver}",
                        flush=True,
                    )
                    records = profile(n, h, solver, start)
                    if writer is None:
                        writer = csv.DictWriter(
                            output, fieldnames=list(records[0])
                        )
                        writer.writeheader()
                    writer.writerows(records)
                    output.flush()
                solvers.reverse()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        _, _, fd, n, heuristic, solver = sys.argv
        with Connection(int(fd)) as conn:
            run_inference(conn, int(n), heuristic, solver)
    else:
        main()

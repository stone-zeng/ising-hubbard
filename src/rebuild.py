"""Regenerate both models' input series using C++17 and GMP.

Default: compile all solver modes and check low-order series against data/.
--full: compute the publication orders sequentially, keeping the archives intact.
"""

import argparse
import csv
import os
import shutil
import subprocess
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
CRITICAL_K = "0.32849591660423357"  # 1/g_star from the modified susceptibility ratios


def compile_mode(dest, gmp_root, name, source, *macros, exact=True):
    """Compile one specialization without modifying the source tree."""
    exe = dest / name
    cmd = [os.environ.get("CXX", "c++"), "-std=c++17", "-O3"]
    cmd.extend("-D" + m for m in macros)
    if exact:
        cmd.append("-DUSE_GMP")
        if gmp_root:
            cmd.extend(["-isystem", str(gmp_root / "include"), "-L", str(gmp_root / "lib")])
    cmd.extend([str(HERE / "cpp" / source), "-o", str(exe)])
    if exact:
        cmd.extend(["-lgmpxx", "-lgmp"])
    subprocess.run(cmd, check=True)
    return exe


# Ising calculation
def evaluate(exe, log, args):
    run = subprocess.run(
        [str(exe), *map(str, args)], stdout=subprocess.PIPE, stderr=log, text=True, check=True
    )
    return [list(map(F, row)) for row in csv.reader(run.stdout.splitlines())]


def compute(exe, out, name, args, n, angle=False):
    print(f"{name:18s} order {n}", flush=True)
    with (out / (name + ".log")).open("w") as log:
        rows = evaluate(exe, log, args)
    with (DATA / "ising" / (name + ".csv")).open() as f:
        ref = [list(map(F, row)) for row in csv.reader(f)]
    assert len(rows) == (15 if angle else n + 1)
    assert all(int(r[0]) == j for j, r in enumerate(rows))
    expected = [row[: n + 2] for row in ref] if angle else ref[: n + 1]
    if name == "critical_path":
        assert all(
            len(row) == 2 and abs(row[1] - check[1]) < F(1, 10**12)
            for row, check in zip(rows, expected)
        )
    else:
        assert rows == expected, name
    with (out / (name + ".csv")).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerows(rows)


def sample(exe, out, full):
    n, total = (8, 148) if full else (5, 3)
    with (DATA / "ising" / "interpolation.csv").open() as f:
        ref = list(csv.reader(f))[1:]
    with (
        (out / "interpolation.csv").open("w", newline="") as stream,
        (out / "interpolation.log").open("w") as log,
    ):
        w = csv.writer(stream)
        w.writerow(["k", *(f"c{i}" for i in range(1, n + 1))])
        for k in range(total):
            if not k % 10:
                print(f"interpolation     node {k + 1}/{total}", flush=True)
            rows = evaluate(exe, log, ("ising", n, 1, k, 1, 2))
            values = [k] + [row[1] for row in rows[1:]]
            assert values == list(map(F, ref[k][: n + 1]))
            w.writerow(values)


def rebuild_ising(args, out, build):
    def solver(name, source, *macros):
        return compile_mode(
            build,
            args.gmp_root,
            name,
            "ising_" + source + ".cpp",
            *macros,
            exact=name != "floating",
        )

    def order(n):
        return n if args.full else min(n, 6)

    bulk = solver("bulk", "bulk")
    for name, top, field, exchange in [
        ("rotation_g3", 8, 3, 1),
        ("path2", 10, 2, 1),
        ("path5", 10, 5, 1),
        ("threshold_left", 9, 10**7, 1348622),
        ("threshold_right", 9, 10**7, 1348623),
    ]:
        n = order(top)
        compute(bulk, out, name, ("ising", n, field, exchange, field, 2), n)
    n = order(12)
    compute(solver("floating", "bulk"), out, "critical_path", ("ising", n, 1, CRITICAL_K, 1, 2), n)
    compute(solver("weak", "bulk", "WEAK_FIELD"), out, "weak_2d_exact", (n, 2), n)
    n = order(11)
    compute(solver("angle", "bulk", "ANGLE_SERIES=14"), out, "angle_low", (n,), n, angle=True)
    for name, flags, cases in [
        ("high", (), [("high_1d", 14, 1), ("high_2d_exact", 16, 2)]),
        ("gap", ("GAP_ONLY",), [("gap_1d", 14, 1), ("gap_2d", 16, 2)]),
        ("fourth", ("FIELD_ORDER=4",), [("fourth", 14, 2)]),
        ("sixth", ("FIELD_ORDER=6",), [("sixth", 12, 2)]),
    ]:
        exe = solver(name, "highfield", *flags)
        for label, top, dim in cases:
            n = order(top)
            compute(exe, out, label, (n, dim), n)
    sample(bulk, out, args.full)
    print("All regenerated Ising inputs agree with the archived series.")


# Hubbard calculation
def generate(binary, path, u, n, dual, exact):
    from hubbard import read_coefficients

    print(f"{binary.name}   U/t={u}   order {n}", flush=True)
    with path.open("w") as f, path.with_suffix(".log").open("w") as log:
        subprocess.run([str(binary), str(n), str(u)], stdout=f, stderr=log, check=True)
    c, dc = read_coefficients(u)
    with path.open() as f:
        rows = list(csv.reader(f))
    assert [int(row[0]) for row in rows] == list(range(n + 1))
    for j, row in enumerate(rows):
        error = abs(F(row[1]) - c[j])
        assert (error == 0) if exact else (error < F(1, 10**12))
        if dual:
            assert abs(F(row[2]) - dc[j]) < F(1, 10**12)


def rebuild_hubbard(args, dest, build):
    from hubbard import COUPLINGS

    def solver(name, exact, dual):
        macros = ["DERIVATIVE"] if dual else []
        return compile_mode(build, args.gmp_root, name, "hubbard_linked.cpp", *macros, exact=exact)

    if not args.full:
        checker = solver("linked_exact_dual", True, True)
        for u in COUPLINGS:
            generate(checker, dest / f"exact6_U{u}.csv", u, 6, True, True)
    else:
        exact = solver("linked_exact", True, False)
        dual = solver("linked_dual", False, True)
        for u in COUPLINGS:
            generate(exact, dest / f"series_U{u}.csv", u, 8, False, True)
            generate(dual, dest / f"response_U{u}.csv", u, 8, True, False)
        shutil.copyfile(DATA / "hubbard" / "afqmc.csv", dest / "afqmc.csv")
    print("All regenerated inputs agree with the archived coefficients.")


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("rebuilt"))
    parser.add_argument("--gmp-root", type=Path, help="Prefix containing include/ and lib/")
    parser.add_argument("--model", choices=("ising", "hubbard", "both"), default="both")
    parser.add_argument(
        "--full", action="store_true", help="Recompute every coefficient at publication order"
    )
    args = parser.parse_args()
    dest = args.out.resolve()
    if any(
        dest == d or d in dest.parents
        for d in (DATA, HERE / "results", HERE / "cpp", HERE.parent / "docs")
    ):
        raise ValueError("Choose a separate directory for the rebuilt inputs.")
    if any(os.environ.get(k) for k in ("ISING_INPUTS", "HUBBARD_INPUTS")):
        raise ValueError("Unset input overrides to check the original archive during regeneration.")
    for model, task in (("ising", rebuild_ising), ("hubbard", rebuild_hubbard)):
        if args.model in (model, "both"):
            out = dest / model
            build = out / "build"
            build.mkdir(exist_ok=True, parents=True)
            task(args, out, build)


if __name__ == "__main__":
    main()

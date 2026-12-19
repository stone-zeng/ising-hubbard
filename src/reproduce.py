"""Recompute the two Letters. Run from any directory, with assertions enabled."""

import argparse
import csv
import math
import os
import re
import sys
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True
for setting in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[setting] = "1"

SRC = Path(__file__).resolve().parent
DOCS = SRC.parent / "docs"
EXTRA = {"ising": {"pinned", "rotation", "upper", "lower"}, "hubbard": {"plaquette"}}


def data(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


def close(a, b):
    if a == b:
        return True
    try:
        # Exact rational strings and labels must match literally. Allow for
        # differences in the sparse eigensolver and floating-point series.
        if "/" in a or "/" in b:
            return False
        return math.isclose(float(a), float(b), rel_tol=2e-9, abs_tol=2e-13)
    except ValueError:
        return False


def verify_csv(reference, path):
    ref, got = data(reference), data(path)
    if len(ref) != len(got):
        raise ValueError(f"{path.name}: row count differs from archive")
    for pos, (a, b) in enumerate(zip(ref, got), 1):
        if len(a) != len(b) or not all(close(x, y) for x, y in zip(a, b)):
            raise ValueError(f"{path.name}, row {pos}: expected {a}, found {b}")


def ising_rows(rows):
    names = [
        (r"$\beta$", "$M_+$", 4),
        (r"$\gamma$", r"$\chi$", 4),
        (r"$z\nu$", r"$\Delta$", 4),
        (r"$\eta$", r"$\chi$ vs.\ $\Delta$", 4),
        (r"$1/\delta$", "$e(k,x)$", 3),
        (r"$\alpha$", r"$\chi_{2m}$", 3),
    ]
    for (name, source, digits), (_, value, mc, bootstrap) in zip(names, rows, strict=True):
        cells = [
            name,
            source,
            f"${Decimal(value):.{digits}f}$",
            f"${Decimal(mc):.5f}$",
            f"${Decimal(bootstrap):.5f}$",
        ]
        yield " & ".join(cells) + r"\\"


def hubbard_rows(rows):
    def measured(x, err):
        sigma = Decimal(err)
        places = -sigma.as_tuple().exponent
        return f"{Decimal(x):.{places}f}({int(sigma * 10**places)})"

    for u, direct, e6, e8, em, se, d, dm, sd, m, mm, sm in rows:
        result = [
            u,
            *[f"{Decimal(v):.5f}" for v in (direct, e6, e8)],
            measured(em, se),
            f"{Decimal(d):.5f}",
            measured(dm, sd),
            f"{Decimal(m):.4f}",
            measured(mm, sm),
        ]
        yield " & ".join("$" + x + "$" for x in result) + r"\\"


# Each line specifies the output table, horizontal coordinate and y-series,
# in the same order as the plots in the Letter.
PLOTS = {
    "ising": [
        ("figure1", "n", ("g2", "gstar", "g5")),
        ("figure2", "n", ("offset_chi", "offset_gap", "offset_ratio")),
    ],
    "hubbard": [
        ("coefficients_normalized", "n", ("m8", "m6", "m4", "m2", "m0")),
        (
            "energy_errors",
            "U",
            ("direct_abs_x1000", "curvature6_abs_x1000", "curvature8_abs_x1000"),
        ),
    ],
}


def figures(model, out, tex):
    """Re-use only the typography from the source and regenerate data coordinates.

    All physical points come from the just-computed CSV files. The dashed zero
    reference line and offsets of the text labels are part of the plot layout.
    """
    templates = re.findall(r"\\begin{figure}.*?\\end{figure}", tex, re.DOTALL)
    pattern = re.compile(r"(\\addplot\[[^\]]*\]\s*coordinates\s*\{)[^}]*\};")
    for j, (template, (source, x, ys)) in enumerate(zip(templates, PLOTS[model], strict=True), 1):
        with (out / (source + ".csv")).open(newline="") as f:
            rows = list(csv.DictReader(f))
        keys = iter(ys)

        def replace(match, keys=keys, x=x, rows=rows):
            if "forget plot" in match[1]:
                return match[0]
            y = next(keys)
            points = [f"({r[x]},{Decimal(r[y]):.8f})" for r in rows]
            per_line = 5 if model == "ising" else len(points)
            blocks = ["".join(points[i : i + per_line]) for i in range(0, len(points), per_line)]
            return match[1] + "\n " + "\n ".join(blocks) + "};"

        figure = pattern.sub(replace, template)
        if next(keys, None) is not None:
            raise ValueError(f"Missing plot series in {model} Figure {j}")
        if model == "hubbard" and j == 1:
            heights = iter(ys)

            def label(match, heights=heights, rows=rows):
                return match[1] + format(Decimal(rows[-1][next(heights)]), ".7f")

            figure = re.sub(r"(axis cs:8\.21,)[.0-9]+", label, figure)
        (out / f"figure{j}.tex").write_text(figure + "\n", encoding="utf-8")


def verify_manuscript(model, out):
    formatter = ising_rows if model == "ising" else hubbard_rows
    rows = "\n".join(formatter(data(out / "table1.csv")[1:]))
    (out / "table1.tex").write_text(rows + "\n", encoding="utf-8")
    tex = (DOCS / f"{model}.tex").read_text(encoding="utf-8")
    figures(model, out, tex)
    for name in ("figure1", "figure2", "table1"):
        fragment = (out / f"{name}.tex").read_text(encoding="utf-8").strip()
        if fragment not in tex:
            raise ValueError(f"Generated {name} differs from docs/{model}.tex.")


def run(model, dest, checks):
    out = dest.resolve() / model
    if any(
        out == d or d in out.parents for d in (DOCS, SRC / "data", SRC / "results", SRC / "cpp")
    ):
        raise ValueError("Choose a destination outside the archived data and sources.")
    out.mkdir(exist_ok=True, parents=True)
    print(f"\n{model.upper()}", flush=True)
    if model == "ising":
        import ising

        ising.run(out, checks)
        if checks:
            import ising_bounds

            ising_bounds.run(out)
    else:
        import hubbard

        hubbard.run(out, checks)
    verify_manuscript(model, out)
    print("Both figures and every row of Table I match the manuscript.", flush=True)
    count = 0
    for reference in sorted((SRC / "results" / model).glob("*.csv")):
        if checks or reference.stem not in EXTRA[model]:
            verify_csv(reference, out / reference.name)
            count += 1
    if not count:
        raise FileNotFoundError(f"No reference tables for {model}")
    print(f"PASS   {count} archived tables verified.", flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled, without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, help="Save CSV files, diagnostics and PGFPlots fragments here"
    )
    parser.add_argument("--model", choices=["ising", "hubbard", "both"], default="both")
    parser.add_argument(
        "--checks", action="store_true", help="Also run independent finite-system checks"
    )
    args = parser.parse_args()
    models = ("ising", "hubbard") if args.model == "both" else (args.model,)
    with TemporaryDirectory() as tmp:
        for model in models:
            run(model, args.out or Path(tmp), args.checks)
    if args.out:
        print(f"\nGenerated results in {args.out.resolve()}")
    else:
        print("\nDone. Use --out DIRECTORY to retain generated files.")


if __name__ == "__main__":
    main()

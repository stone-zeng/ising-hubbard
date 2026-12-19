"""Recompute the two Letters. Run from any directory, with assertions enabled."""

import argparse
import csv
import math
import os
import re
import sys
from decimal import Decimal
from fractions import Fraction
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


# These results contain directed decimal bounds. Equality of the end digits
# matters even if the change is smaller than the floating-point tolerance.
EXACT_OUTPUTS = {"moment_examples", "estimator_intervals", "weak_sign", "occupancy_bounds"}


def verify_csv(reference, path):
    ref, got = data(reference), data(path)
    if len(ref) != len(got):
        raise ValueError(f"{path.name}: row count differs from archive")
    for pos, (a, b) in enumerate(zip(ref, got), 1):
        if a == b:
            continue
        if (
            reference.stem in EXACT_OUTPUTS
            or len(a) != len(b)
            or not all(close(x, y) for x, y in zip(a, b))
        ):
            raise ValueError(f"{path.name}, row {pos}: expected {a}, found {b}")


def row(cells):
    return " & ".join(cells) + r"\\"


def ising_rows(rows):
    names = {
        "beta": r"$\beta$",
        "gamma": r"$\gamma$",
        "znu": r"$z\nu$",
        "eta": r"$\eta$",
        "inv_delta_r2": r"$1/\delta$ ($r=2$)",
        "inv_delta_r3": r"$1/\delta$ ($r=3$)",
    }
    assert [r[0] for r in rows] == list(names)
    for key, direct, mapped, mc, bootstrap in rows:
        if key == "eta":
            assert not mapped
            values = [r"\multicolumn{2}{c}{$" + format(Decimal(direct), ".3f") + r"$}"]
        else:
            values = [f"${Decimal(x):.3f}$" for x in (direct, mapped)]
        yield row([names[key], *values, f"${Decimal(mc):.5f}$", f"${Decimal(bootstrap):.5f}$"])


def field_rows(out):
    groups = {}
    with (out / "field_sensitivity.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            groups.setdefault(r["field"], {})[r["quantity"]] = r
    for source, symbol in [("gap", r"g_\Delta"), ("ratio", r"g_\star"), ("chi", r"g_\chi")]:
        group = groups[source]
        cells = [f"${symbol}$", f"${Decimal(group['beta']['g']):.7f}$"]
        for key in ("beta", "gamma", "znu", "inv_delta_r2", "inv_delta_r3"):
            columns = (
                ("direct", "sqrt_transform") if key.startswith("inv_") else ("sqrt_transform",)
            )
            cells += [f"${Decimal(group[key][col]):.5f}$" for col in columns]
        yield row(cells)


def alpha_rows(out):
    for rho, n, fits, groups, alpha, lo, hi in data(out / "nonlinear_summary.csv")[1:]:
        if rho == "0.52" and int(n) >= 12:
            yield row(
                [f"${x}$" for x in (n, fits, groups)]
                + [f"${Decimal(x):.5f}$" for x in (alpha, lo, hi)]
            )


def fraction_label(value):
    v = Fraction(value)
    return str(v.numerator) if v.denominator == 1 else f"{v.numerator}/{v.denominator}"


def curvature_rows(out):
    for u, e6, e8, m6, m8, s6, s8 in data(out / "curvature.csv")[1:]:
        assert s6 == s8 and s8 in ("negative", "in_range")
        cells = [f"${fraction_label(u)}$"] + [f"${Decimal(x):.6f}$" for x in (e6, e8, m6, m8)]
        yield row(cells + ["Negative" if s8 == "negative" else "In range"])


def example_rows(out):
    for a, _, w, m, lo, hi, *_rest in data(out / "moment_examples.csv")[1:]:
        yield row(
            [
                f"${fraction_label(a)}$",
                f"${fraction_label(w)}$",
                f"${float(Fraction(m)):.2f}$",
                f"$[{lo},{hi}]$",
            ]
        )


def sign_rows(out):
    for u, slope, right, upper in data(out / "weak_sign.csv")[1:]:
        yield row(
            [f"${fraction_label(u)}$", f"${fraction_label(slope)}$", f"${right}$", f"${upper}$"]
        )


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


def verify_inputs(model, tex, out):
    """Check the standalone manuscript's machine-readable comments against the archive."""
    inputs = SRC / "data" / model
    tail = tex.split(r"\end{document}" + "\n", 1)[-1]

    def require(rows, name):
        block = "\n".join("% " + ",".join(r) for r in rows)
        if not block or block not in tail:
            raise ValueError(f"Embedded {name} differs from the archived {model} inputs.")

    if model == "hubbard":
        from hubbard import SERIES_COUPLINGS, tag_for_u

        require(
            (
                [str(u), *r]
                for u in SERIES_COUPLINGS
                for r in data(inputs / f"response_U{tag_for_u(u)}.csv")
            ),
            "c_n and derivatives",
        )
        require(data(inputs / "afqmc.csv")[1:], "AFQMC benchmarks")
        # Check the explicitly quoted enclosures in the text, too.
        lo, hi = data(out / "occupancy_bounds.csv")[1][-2:]
        assert f"{lo}<" + r"\mathcal D(4)<" + hi in tex
        rows = {r[0]: r for r in data(out / "estimator_intervals.csv")[1:]}
        lo, hi = rows["1/4"][3:5]
        assert lo + r"\ \le\ \widehat m_{\rm s}^{(8)}(U/t=1/4)\ \le\ " + hi in tex
    else:
        from ising import ROTATION_PATHS
        from itertools import zip_longest

        def column(name, index):
            return [r[index] for r in data(inputs / f"{name}.csv")]

        wide = zip_longest(
            column("high_2d_exact", 2),
            column("gap_2d", 2),
            column("weak_2d_exact", 2),
            column("critical_path", 1),
            fillvalue="",
        )
        require(([str(i), *row] for i, row in enumerate(wide)), "response coefficients")
        for source in ("gap", "chi"):
            name, k = ROTATION_PATHS[source]
            require(([source, k, *r] for r in data(inputs / f"{name}.csv")), name)
        require(data(out / "rotated_full.csv")[1:], "rotated polynomials")


def verify_manuscript(model, out):
    formatter = ising_rows if model == "ising" else hubbard_rows
    tex = (DOCS / f"{model}.tex").read_text(encoding="utf-8")
    verify_inputs(model, tex, out)
    figures(model, out, tex)
    fragments = {"table1": formatter(data(out / "table1.csv")[1:])}
    if model == "ising":
        fragments.update(fields=field_rows(out), alpha_orders=alpha_rows(out))
    else:
        fragments.update(
            curvature=curvature_rows(out),
            moment_examples=example_rows(out),
            weak_sign=sign_rows(out),
        )
    for name, rows in fragments.items():
        content = "\n".join(rows)
        if not content:
            raise ValueError(f"No rows for {model}/{name}")
        (out / f"{name}.tex").write_text(content + "\n", encoding="utf-8")
    for name in ("figure1", "figure2", *fragments):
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
    print("Embedded inputs, figures and all table rows match the manuscript.", flush=True)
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

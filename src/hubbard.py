"""Reproduce the thermodynamic-limit tables and plots in hubbard.tex.

Run with assertions enabled. See the Hubbard Supplemental Material.
The Hubbard calculation uses series coefficients. AFQMC data enter only the
comparison. Units are t=1 and the physical energies use U n_up n_down.
"""

import argparse
import csv
import os
from fractions import Fraction as F
from itertools import pairwise, product
from math import comb, isqrt
from pathlib import Path

import mpmath as mp
import numpy as np
from finite import (
    coefficients,
    field_factor,
    field_grid,
    gauss,
    hubbard,
    outward,
    pade,
    polyval,
    response_enclosure,
)
from hubbard_bounds import (
    completion_kernel,
    estimator_intervals,
    integrals,
    kernel,
    moment_examples,
    sign_certificate,
)
from scipy.linalg import eigh

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("HUBBARD_INPUTS", HERE / "data" / "hubbard"))
A = 4
COUPLINGS = (2, 4, 6, 8)  # Points with independent AFQMC data
WEAK = F(1, 4)
SERIES_COUPLINGS = (WEAK, *COUPLINGS)


def tag_for_u(u):
    """Canonical spelling of U/t, e.g. 1/4 -> 1_4."""
    return str(F(u)).replace("/", "_")


def read_coefficients(u):
    if not u:
        c = [F(-4)]
        for n in range(1, 9):
            c.append(
                4
                * a(n)
                * sum(F(comb(n, j) * comb(2 * j, j) ** 2, (-16) ** j) for j in range(n + 1))
            )
        return c, None
    label = tag_for_u(u)
    with (DATA / f"series_U{label}.csv").open() as f:
        rows = list(csv.reader(f))
    assert [int(row[0]) for row in rows] == list(range(9))
    c = [F(row[1]) for row in rows]
    b = F(2 * A + u)
    assert c[0] == -A - F(u, 4)
    assert c[1] == F(A, 2) - 4 / b
    assert c[2] == F(A, 8) + (64 / b - F(48, 4 * A + u) - F(2, A) - 4 * A) / b**2
    if u == 4:
        assert c[3] == F(288341, 1451520)
    with (DATA / f"response_U{label}.csv").open() as f:
        rows = list(csv.reader(f))
    assert [int(row[0]) for row in rows] == list(range(9))
    assert [F(row[1]) for row in rows] == c
    dc = [F(row[2]) for row in rows]
    assert dc[0] == -F(1, 4) and dc[1] == 4 / b**2
    assert dc[2] == (-64 / b**2 + F(48, (4 * A + u) ** 2)) / b**2 - 2 * (c[2] - F(A, 8)) / b
    return c, dc


def a(n):
    return F(comb(2 * n, n), 4**n * (2 * n - 1))


# Change of variable, energy and curvature continuations (S5)
# ────────────────────────────────────────────────────────────


def compose(c):
    """Coefficients in v given x=2v-v^2, through the available order."""
    return [
        sum(
            c[j] * comb(j, i - j) * (-1) ** (i - j) * 2 ** (2 * j - i)
            for j in range((i + 1) // 2, i + 1)
        )
        for i in range(len(c))
    ]


def curvature(c):
    """Taylor series of -sqrt(1-v) d^2 E/dv^2."""
    b = compose(c)
    d = [(j + 2) * (j + 1) * b[j + 2] for j in range(len(b) - 2)]
    return [-d[i] + sum(a(k) * d[i - k] for k in range(1, i + 1)) for i in range(len(d))]


def sturm(q):
    """Count zeros in the closed interval [0,1] for a nonconstant denominator."""
    q = list(q)
    if not q[0] or not sum(q):
        return 1
    while not q[-1]:
        q.pop()
    if len(q) == 1:
        return 0
    seq = [q, [j * q[j] for j in range(1, len(q))]]
    while len(seq[-1]) > 1:
        p, r = seq[-2].copy(), seq[-1]
        while len(p) >= len(r):
            value = p[-1] / r[-1]
            for j in range(1, len(r) + 1):
                p[-j] -= value * r[-j]
            while p and p[-1] == 0:
                p.pop()
        if not p:
            break
        seq.append([-x for x in p])

    def changes(a):
        s = [v > 0 for v in a if v]
        return sum(u != v for u, v in pairwise(s))

    return changes([x[0] for x in seq]) - changes([sum(x) for x in seq])


def scalar(z):
    return mp.mpf(z.numerator) / z.denominator


def poly(p):
    ar = [scalar(z) for z in p[::-1]]
    return lambda x: mp.polyval(ar, x)


def recover(c, dc, k):
    """[k/k] from N=2k+2 input orders. Integration with v=1-s^2."""
    r = curvature(c)
    if dc is None:
        p, q = pade(r, k, k)
    else:
        p, q, dp, dq = pade(r, k, k, curvature(dc))
        dP, dQ = map(poly, (dp, dq))
    if sturm(q):
        return None
    P, Q = map(poly, (p, q))

    def moment(power, derivative=False):
        def f(s):
            v = 1 - s * s
            y = P(v) / Q(v)
            if derivative:
                y = (dP(v) - y * dQ(v)) / Q(v)
            return 2 * s**power * y

        return mp.quad(f, [0, mp.mpf("0.25"), mp.mpf("0.65"), 1])

    b = scalar(2 * c[1])
    E = -A + b - moment(2)
    D = None if dc is None else scalar(2 * dc[1]) - moment(2, True)
    m = (b - moment(0)) / (2 * A)
    return E, D, m


def direct(c, u):
    """Direct [4/4] in v. Prespecified [4/3] fallback for a pole."""
    b = compose(c)
    for l, h in ((4, 4), (4, 3), (3, 3), (3, 2), (2, 2)):
        p, q = pade(b, l, h)
        if not sturm(q):
            return f"[{l}/{h}]", scalar(sum(p) / sum(q) + F(u, 4))
    raise ArithmeticError("All Padé fits have poles.")


# Certified energy bounds (S6)
# ─────────────────────────────


def lower_energy(c, steps=512):
    """Rational midpoint lower sum for the integrated Gaussian rule.
    The derivative Padé has type [m-1/m], m=len(c[1:])/2.
    The bound is in the conventional (uncentered) energy convention.
    """
    m = (len(c) - 1) // 2
    moments = [j * c[j] for j in range(1, 2 * m + 1)]
    p, q = pade(moments, m - 1, m)
    if m == 4:
        # Positive Hankel pencils also check the four-node rule in S6.
        assert kernel(moments)[:2] == (p, q)
    assert not sturm(q)
    z0, result = F(0), -A
    for j in range(1, steps + 1):
        z1 = 1 - F((steps - j) ** 2, steps**2)
        z = (z1 + z0) / 2
        term = (z1 - z0) * polyval(p, z) / polyval(q, z)
        result += F((10**16 * term) // 1, 10**16)
        z0 = z1
    return result


def trial(n=80):
    """U=4. Slater trial energy upper bound with rational tail control."""
    h = F(7, 5)
    R = 16 + h * h
    rho = 16 / R
    norm = F(isqrt(int(R * 10**36)), 10**18)
    s = F(1)
    for k in range(1, n + 1):
        moment = sum(
            comb(k, j) * (-1) ** j * 16 ** (k - j) * comb(2 * j, j) ** 2 for j in range(k + 1)
        )
        s -= a(k) * moment / R**k
    s -= a(n + 1) * rho ** (n + 1) / (1 - rho)
    assert s > 0 and norm * norm <= R
    return -norm * s + h * h / 4 + 1


def occupancy_bounds(c8, upper4):
    """Concavity at U=4 using the free band, the trial state, and G_8 at U=8."""
    # Machin's formula with alternating bounds on the two arctangents.
    pi_lower = 16 * sum(F((-1) ** j, (2 * j + 1) * 5 ** (2 * j + 1)) for j in range(4)) - F(4, 239)
    assert pi_lower > F("3.14159")
    lower0 = -16 / F("3.14159") ** 2
    lower8 = lower_energy(c8)
    lo, hi = (lower8 - upper4) / 4, (upper4 - lower0) / 4
    assert lo > F("0.00052") and hi < F("0.20605")
    return (
        4,
        outward((lower0, lower0), 12)[0],
        outward((upper4, upper4), 12)[1],
        outward((lower8, lower8), 12)[0],
        *outward((lo, hi), 12),
        *outward((lo, hi), 5),
    )


# Bulk observables, comparison data and diagnostics
# ──────────────────────────────────────────────────


def save(dest, filename, head, rows):
    with (dest / filename).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head.split(","))
        for row in rows:
            w.writerow([mp.nstr(x, 18) if isinstance(x, mp.mpf) else x for x in row])


def examples_at_energy(c, examples, target):
    """Plot two S8 mixtures. Only their display uses numerical quadrature."""
    curves = []
    b = F(1, 10)
    for a in (F(0), F(56, 25)):
        pair = []
        for a0, b0, w, _, _, _, low, high, *_ in examples:
            if a != a0:
                continue
            assert b == b0
            P, Q, _ = completion_kernel(c, a, b, w)
            num, den = poly(P), poly(Q)
            energy = scalar(-4 + a + b / 2) + mp.quad(
                lambda x: num(x) / den(x), [0, mp.mpf(".9"), mp.mpf(".99"), 1]
            )
            assert mp.mpf(low) < energy < mp.mpf(high)
            pair.append((energy, num, den))
        (e0, n0, d0), (e1, n1, d1) = pair
        weight = (target - e0) / (e1 - e0)
        assert 0 < weight < 1
        curves.append((scalar(a), scalar(b), weight, n0, d0, n1, d1))

    def slopes(p):
        s, x = mp.sqrt(p), 1 - p**2
        for a, b, w, n0, d0, n1, d1 in curves:
            regular = (1 - w) * n0(x) / d0(x) + w * n1(x) / d1(x)
            yield a / 8 + b * s * (3 + 2 * s) / (16 * (1 + s) ** 2) + p * regular / 4

    return slopes


def field_response(dest, c, examples):
    """U=A=4, t=1. The spin bounds use only c[1:9] at this coupling."""
    bounds = response_enclosure(c, A)
    slopes = examples_at_energy(c[1:], examples, mp.mpf("-0.860"))
    N = len(c) - 1
    P, Q, _ = kernel([j * c[j] for j in range(1, N + 1)])
    rows = []
    for label, p in field_grid(4000):
        lo, hi = (z / 2 for z in bounds(p))
        x = 1 - p**2
        # E=e+U/4. The integrated relative error up to x is bounded by
        # A/N times (1-tanh(N atanh(p))). The two sums enclose the quadrature.
        gl, gu = integrals(P, Q, 96, upper=x)
        el = gl - A
        eh = gu - A + F(A, N) * (1 - field_factor(p, N))
        # s = x S - p E/(2A) + alpha D, 0 <= D <= 1/2 - s.
        alpha = p / 2  # U=A
        spin_lo = max(lo, x * lo - p * eh / (2 * A))
        spin_hi = min(F(1, 2), (x * hi - p * el / (2 * A) + alpha / 2) / (1 + alpha))
        assert lo <= spin_lo <= spin_hi <= F(1, 2)
        curves = tuple(slopes(scalar(p)))
        assert all(scalar(lo) <= v <= scalar(hi) for v in curves)
        rows.append(
            [
                label,
                *outward((lo, hi), 10),
                *outward((spin_lo, spin_hi), 10),
                *outward((el, eh), 10),
                *(mp.nstr(v, 12) for v in curves),
            ]
        )
    save(
        dest,
        "field_response.csv",
        "p,S_lo,S_hi,spin_lo,spin_hi,E_lo,E_hi,example_0,example_028",
        rows,
    )


def run(dest, checks=False):
    mp.mp.dps = 52
    dest.mkdir(exist_ok=True, parents=True)
    energies, shifts, poles, comparison = [], [], [], []
    bounds, sensitivity, enclosures, signs = [], [], [], []
    upper4 = trial()
    ratio = [[j] for j in range(1, 9)]
    with (DATA / "afqmc.csv").open() as f:
        benchmark = {int(row["U"]): row for row in csv.DictReader(f)}
    for u in (0, *SERIES_COUPLINGS):
        c, dc = read_coefficients(u)
        if u != WEAK:
            for j in range(1, 9):
                ratio[j - 1].append(scalar(c[j] / (2 * A * a(j))))
        jobs = [("curvature", curvature(c), k, k) for k in (2, 3)]
        if u in COUPLINGS:
            jobs = [("energy", compose(c), 4, h) for h in (4, 3)] + jobs
        for typ, series, l, h in jobs:
            _, q = pade(series, l, h)
            zeros = mp.polyroots([scalar(t) for t in q[::-1]], maxsteps=500, extraprec=120)
            poles.append([u, typ, l, h, sturm(q), *[mp.nstr(z, 13) for z in zeros]])
        low, high = recover(c, dc, 2), recover(c, dc, 3)
        assert low is not None and high is not None

        def spin_check(m):
            if m < 0:
                return "negative"
            return "above_half" if m > mp.mpf("0.5") else "in_range"

        sensitivity.append(
            (u, low[0], high[0], low[2], high[2], spin_check(low[2]), spin_check(high[2]))
        )
        enclosures.append(estimator_intervals(u, c[1:], dc[1:] if dc else None, high))
        if u in (0, WEAK):
            signs.append(sign_certificate(u, c[1:]))
            assert low[2] < 0 and high[2] < 0
            print(
                f"U/t={u}   no curvature pole, negative m6 and m8: {float(low[2]):.8f}, {float(high[2]):.8f}"
            )
            continue
        assert all(spin_check(v[2]) == "in_range" for v in (low, high))
        tag, value = direct(c, u)
        energies.append([u, tag, value, *low, *high])
        print(
            f"U/t={u}  direct {tag} {float(value): .8f}   E, D, m from R[3/3]  ",
            "  ".join(f"{float(x): .8f}" for x in high),
        )
        ref = mp.mpf(benchmark[u]["E"])
        comparison.append(
            [
                u,
                value,
                low[0],
                high[0],
                benchmark[u]["E"],
                benchmark[u]["sigma_E"],
                high[1],
                benchmark[u]["D"],
                benchmark[u]["sigma_D"],
                high[2],
                benchmark[u]["m"],
                benchmark[u]["sigma_m"],
            ]
        )
        shifts.append([u] + [1000 * abs(v - ref) for v in (value, low[0], high[0])])
        if u == 4:
            examples = list(moment_examples(c[1:]))
            field_response(dest, c, examples)
            assert mp.mpf("-0.8718") <= high[0] <= mp.mpf("-0.8590")
            save(
                dest,
                "moment_examples.csv",
                "a,b,w,m_s,E_lower_6,E_upper_6,E_lower,E_upper,minor_lower,Bernstein_lower",
                examples,
            )
            e_min = lower_energy(c)
            assert F(-1069835, 10**6) < e_min < upper4 < F(-79697, 10**5)
            print("U=4  lower/upper (outward rounding in the Letter)", float(e_min), float(upper4))
            for N in [4, 6, 8]:
                s = sum(c[: N + 1]) + 1
                g = gauss(c[: N + 1]) + 1
                lower = e_min if N == 8 else lower_energy(c[: N + 1])
                free = read_coefficients(0)[0][: N + 1]
                exact = -16 / mp.pi**2
                free_sum = exact - scalar(sum(free))
                free_gauss = exact - gauss(free)
                assert 0 < free_gauss < free_sum and free_gauss <= A / N
                bounds.append(
                    [N, scalar(s), g, scalar(lower), scalar(upper4), free_sum, free_gauss]
                )
                print(f"  N={N}    partial {float(s): .9f}     Gauss {float(g): .9f}")
    d_bounds = occupancy_bounds(read_coefficients(8)[0], upper4)
    save(
        dest,
        "occupancy_bounds.csv",
        "U,E_at_0_lower,E_at_4_upper,E_at_8_lower,D_lower,D_upper,D_lower_5,D_upper_5",
        [d_bounds],
    )
    print(f"U/t=4   physical double occupancy between {d_bounds[-2]} and {d_bounds[-1]}")
    save(dest, "curvature.csv", "U,E6,E8,m6,m8,spin6,spin8", sensitivity)
    save(
        dest,
        "estimator_intervals.csv",
        "U,E8_lower,E8_upper,m8_lower,m8_upper,D8_lower,D8_upper",
        enclosures,
    )
    save(dest, "weak_sign.csv", "U,twice_c1,integral_lower,m8_upper", signs)
    save(
        dest,
        "bounds.csv",
        "N,partial,Gaussian,certified_lower,Slater_upper,free_sum_error,free_gauss_error",
        bounds,
    )
    save(dest, "coefficients_normalized.csv", "n,m0,m2,m4,m6,m8", ratio)
    save(
        dest,
        "table1.csv",
        "U,E_direct,E6,E8,E_AFQMC,E_error_AFQMC,D8,D_AFQMC,D_error_AFQMC,m8,m_AFQMC,m_error_AFQMC",
        comparison,
    )
    save(dest, "bulk.csv", "U,direct_type,E_direct,E6,D6,m6,E8,D8,m8", energies)
    save(
        dest,
        "energy_errors.csv",
        "U,direct_abs_x1000,curvature6_abs_x1000,curvature8_abs_x1000",
        shifts,
    )
    save(
        dest,
        "poles.csv",
        "U,target,L,M,count_in_0_1,root1,root2,root3,root4",
        [row + [""] * (9 - len(row)) for row in poles],
    )

    if checks:
        for u in (0, *SERIES_COUPLINGS):
            bulk(5, u)
        save(dest, "plaquette.csv", "order,E0_ED,E0_Gauss,error", plaquette(256))


# Independent open rectangles and plaquette diagonalization (S3 and S6)
# ──────────────────────────────────────────────────────────────────────

I = np.eye(2)
Z = np.diag([1.0, -1.0])


def tensor(ops):
    out = 1.0
    for a in ops:
        out = np.kron(out, a)
    return out


def lattice(a, b, periodic):
    # Independent construction by a Manhattan metric.
    xy = list(product(range(b), range(a)))
    edges = []
    for i, (y, x) in enumerate(xy):
        for j, (v, u) in enumerate(xy[:i]):
            l, r = abs(u - x), abs(v - y)
            if periodic:
                l, r = min(l, a - l), min(r, b - r)
            if l + r == 1:
                edges.append((i, j))
    return edges, np.array([(-1) ** (x + y) for y, x in xy])


def fermion_blocks(a, b, U, t):
    """All N_up, N_down sectors. Jordan-Wigner strings are constructed explicitly."""
    n = a * b
    bonds, _ = lattice(a, b, False)
    annih = np.array([[0.0, 1.0], [0.0, 0.0]])
    c = [tensor([Z] * j + [annih] + [I] * (n - j - 1)) for j in range(n)]
    hop = -t * sum((c[i].T @ c[j] + c[j].T @ c[i] for i, j in bonds), np.zeros((2**n, 2**n)))
    occ = np.array([(op.T @ op).diagonal() for op in c]).T
    for nu, nd in product(range(n + 1), repeat=2):
        u = np.flatnonzero(occ.sum(axis=1) == nu)
        v = np.flatnonzero(occ.sum(axis=1) == nd)
        d = U * ((occ[u] - 0.5) @ (occ[v] - 0.5).T).ravel()
        k = np.kron(hop[np.ix_(u, u)], np.eye(len(v))) + np.kron(np.eye(len(u)), hop[np.ix_(v, v)])
        yield d, k


def exact_ground(blocks, n):
    """Find the ground block and diagonalize it at arbitrary precision."""
    vals = []
    for d, v in blocks:
        h = np.diag(d) + v
        vals.append((eigh(h, eigvals_only=True, subset_by_index=(0, 0))[0], h))
    selected = min(vals, key=lambda p: p[0])[1]
    return mp.eigsy(mp.matrix(selected.tolist()), eigvals_only=True)[0] / n


def bulk(n, u):
    """Recover bulk coefficients by rectangular inclusion/exclusion.
    Every contributing walk fits in a by b with a+b <= n+2. The count
    (a-i+1)(b-j+1) for a smaller rectangle has two free translations.
    The third difference in total perimeter removes both multiplicities.
    """
    out = [F(0)] * (n + 1)
    # Integer recursion in the common energy unit t/denominator.
    U, t = F(u).numerator, F(u).denominator
    for a in range(1, (n + 2) // 2 + 1):
        for b in range(a, n + 3 - a):
            d = n + 2 - a - b
            if not 0 <= d <= 3:
                continue
            w = (-1) ** d * comb(3, d) * a * b * (1 if a == b else 2)
            for k, c in enumerate(coefficients(hubbard(a, b, U, t, 4 * t), n)):
                out[k] += w * c / t
    assert out == read_coefficients(u)[0][: n + 1]
    print(f"Square lattice  U/t = {u}  exact agreement through x^{n}")


def plaquette(n):
    """Compare exact finite series with a separate Fock-space diagonalization."""
    with mp.workdps(65):
        ref = exact_ground(fermion_blocks(2, 2, 4, 1), 4)
    print("Open plaquette E0/t per site in the conventional normalization", mp.nstr(ref + 1, 22))
    assert abs(ref - mp.mpf("-1.5256871208655185444568")) < mp.mpf("1e-21")
    c = coefficients(hubbard(2, 2, 4, 1, 2), n)
    rows = []
    for j in (8, 16, 32, 64, 128, 256):
        if j > n:
            break
        with mp.workdps(60 + j):
            err = ref - gauss(c[: j + 1])
            rows.append([j, ref + 1, ref + 1 - err, err])
            print("order", j, "ED - Gaussian", mp.nstr(err, 12))
            assert 0 < err < ref - mp.mpf(float(sum(c[: j + 1])))
            if j == 256:
                assert abs(err - mp.mpf("5.83e-9")) < mp.mpf("1e-11")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reproduced/hubbard"))
    parser.add_argument("--checks", action="store_true")
    opts = parser.parse_args()
    run(opts.out, opts.checks)

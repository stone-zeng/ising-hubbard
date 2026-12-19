"""Reproduce the thermodynamic-limit tables and plots in hubbard.tex.

Run with assertions enabled. See Hubbard Supplemental Material S1–S6.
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
from finite import coefficients, gauss, hubbard
from scipy.linalg import eigh

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("HUBBARD_INPUTS", HERE / "data" / "hubbard"))
A = 4
COUPLINGS = (2, 4, 6, 8)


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
    with (DATA / f"series_U{u}.csv").open() as f:
        rows = list(csv.reader(f))
    assert [int(row[0]) for row in rows] == list(range(9))
    c = [F(row[1]) for row in rows]
    b = F(2 * A + u)
    assert c[0] == -A - F(u, 4)
    assert c[1] == F(A, 2) - 4 / b
    assert c[2] == F(A, 8) + (64 / b - F(48, 4 * A + u) - F(2, A) - 4 * A) / b**2
    if u == 4:
        assert c[3] == F(288341, 1451520)
    with (DATA / f"response_U{u}.csv").open() as f:
        rows = list(csv.reader(f))
    assert [int(row[0]) for row in rows] == list(range(9))
    assert max(abs(F(row[1]) - c[j]) for j, row in enumerate(rows)) < F(1, 10**12)
    dc = [F(row[2]) for row in rows]
    assert dc[0] == -F(1, 4) and abs(dc[1] - 4 / b**2) < F(1, 10**13)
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


def solve(M, y):
    """Small exact linear solve, entries in Q."""
    n = len(y)
    z = [row[:] + [v] for row, v in zip(M, y)]
    for i in range(n):
        j = next(j for j in range(i, n) if z[j][i])
        z[i], z[j] = z[j], z[i]
        z[i] = [v / z[i][i] for v in z[i]]
        for j in range(n):
            if i != j:
                z[j] = [v - z[j][i] * w for v, w in zip(z[j], z[i])]
    return [row[-1] for row in z]


def coeff(p, q, k):
    return sum(p[k - j] * q[j] for j in range(max(0, k + 1 - len(p)), min(k + 1, len(q))))


def pade(c, L, M, dc=None):
    """P/Q and (optionally) dP/dU and dQ/dU. Q(0)=1."""
    ks = list(range(L + 1, L + M + 1))
    mat = [[c[k - j] if k >= j else F(0) for j in range(1, M + 1)] for k in ks]
    q = [F(1)] + solve(mat, [-c[k] for k in ks])
    p = [coeff(c, q, k) for k in range(L + 1)]
    assert all(coeff(c, q, k) == 0 for k in ks)
    if dc is None:
        return p, q
    dq = [F(0)] + solve(mat, [-coeff(dc, q, k) for k in ks])
    dp = [coeff(dc, q, k) + coeff(c, dq, k) for k in range(L + 1)]
    assert all(coeff(dc, q, k) + coeff(c, dq, k) == 0 for k in ks)
    return p, q, dp, dq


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
    p, q, dp, dq = pade(r, k, k, curvature(dc))
    if sturm(q):
        return None
    P, Q, dP, dQ = map(poly, (p, q, dp, dq))

    def moment(power, derivative=False):
        def f(s):
            v = 1 - s * s
            y = P(v) / Q(v)
            if derivative:
                y = (dP(v) - y * dQ(v)) / Q(v)
            return 2 * s**power * y

        return mp.quad(f, [0, mp.mpf("0.25"), mp.mpf("0.65"), 1])

    b, db = scalar(2 * c[1]), scalar(2 * dc[1])
    E = -A + b - moment(2)
    D = db - moment(2, True)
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


def evaluate(p, z):
    y = F(0)
    for a0 in p[::-1]:
        y = y * z + a0
    return y


# Certified energy bounds (S6)
# ─────────────────────────────


def lower_energy(c, steps=512):
    """Rational midpoint lower sum for the integrated Gaussian rule.
    The derivative Padé has type [m-1/m], m=len(c[1:])/2.
    The bound is in the conventional (uncentered) energy convention.
    """
    m = (len(c) - 1) // 2
    p, q = pade([j * c[j] for j in range(1, 2 * m + 1)], m - 1, m)
    assert not sturm(q)
    z0, result = F(0), -A
    for j in range(1, steps + 1):
        z1 = 1 - F((steps - j) ** 2, steps**2)
        z = (z1 + z0) / 2
        term = (z1 - z0) * evaluate(p, z) / evaluate(q, z)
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


# Bulk observables, comparison data and diagnostics
# ──────────────────────────────────────────────────


def save(dest, filename, head, rows):
    with (dest / filename).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head.split(","))
        for row in rows:
            w.writerow([mp.nstr(x, 18) if isinstance(x, mp.mpf) else x for x in row])


def run(dest, checks=False):
    mp.mp.dps = 52
    dest.mkdir(exist_ok=True, parents=True)
    energies, shifts, poles, comparison = [], [], [], []
    bounds = []
    ratio = [[j] for j in range(1, 9)]
    with (DATA / "afqmc.csv").open() as f:
        benchmark = {int(row["U"]): row for row in csv.DictReader(f)}
    for u in (0,) + COUPLINGS:
        c, dc = read_coefficients(u)
        for j in range(1, 9):
            ratio[j - 1].append(scalar(c[j] / (2 * A * a(j))))
        if u == 0:
            continue
        for typ, series, l, h in [
            ("energy", compose(c), 4, 4),
            ("energy", compose(c), 4, 3),
            ("curvature", curvature(c), 2, 2),
            ("curvature", curvature(c), 3, 3),
        ]:
            _, q = pade(series, l, h)
            zeros = mp.polyroots([scalar(t) for t in q[::-1]], maxsteps=500, extraprec=120)
            poles.append([u, typ, l, h, sturm(q), *[mp.nstr(z, 13) for z in zeros]])
        tag, value = direct(c, u)
        low, high = recover(c, dc, 2), recover(c, dc, 3)
        assert low is not None and high is not None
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
            e_min, e_max = lower_energy(c), trial()
            assert F(-106984, 10**5) < e_min < e_max < F(-79697, 10**5)
            print("U=4  lower/upper (outward rounding in the Letter)", float(e_min), float(e_max))
            for N in [4, 6, 8]:
                s = sum(c[: N + 1]) + 1
                g = gauss(c[: N + 1]) + 1
                bounds.append([N, scalar(s), g, scalar(lower_energy(c[: N + 1])), scalar(e_max)])
                print(f"  N={N}    partial {float(s): .9f}     Gauss {float(g): .9f}")
    save(dest, "bounds.csv", "N,partial,Gaussian,certified_lower,Slater_upper", bounds)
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
        for u in (0,) + COUPLINGS:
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
    for a in range(1, (n + 2) // 2 + 1):
        for b in range(a, n + 3 - a):
            d = n + 2 - a - b
            if not 0 <= d <= 3:
                continue
            w = (-1) ** d * comb(3, d) * a * b * (1 if a == b else 2)
            for k, c in enumerate(coefficients(hubbard(a, b, u, 1, 4), n)):
                out[k] += w * c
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

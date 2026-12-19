"""Critical parameters of the square-lattice transverse-field Ising model.

The Padé reversion, direct exponent estimates and nonlinear-response analysis
below use the same archived coefficients. Published benchmarks enter at the
comparison stage. See the Ising Supplemental Material, Sections S1–S6 and S10.
"""

import argparse
import csv
from fractions import Fraction as F
from itertools import pairwise
from math import comb, factorial
from pathlib import Path
from statistics import median

import mpmath as mp
import numpy as np
from finite import coefficients, gauss, ising, real, rectangle, taylor
from finite import field_grid, outward, response_enclosure, root_bound
from ising_cn import DATA, c, independent_checks, interpolate
from ising_cn import a as binomial_weight


# Inputs rounded once to 17 decimal places for the floating rotation solver.
# The analysis recomputes and checks the three fields from high-field data.
ROTATION_PATHS = {
    "ratio": ("critical_path", "0.32849591660423357"),
    "gap": ("critical_gap", "0.32852612712358844"),
    "chi": ("critical_chi", "0.32847916972054040"),
}


def table(name):
    with (DATA / (name + ".csv")).open() as f:
        return [list(map(F, row)) for row in csv.reader(f)]


def save(out, name, header, rows):
    if not out:
        return
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    with (out / (name + ".csv")).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header.split(","))
        for row in rows:
            w.writerow(mp.nstr(x, 24) if isinstance(x, mp.mpf) else x for x in row)


# Formal series arithmetic
# ─────────────────────────


def mul(x, y):
    return [sum(x[j] * y[n - j] for j in range(n + 1)) for n in range(len(x))]


def divide(x, y):
    a = []
    for n, t in enumerate(x):
        a.append((t - sum(v * y[n - j] for j, v in enumerate(a))) / y[0])
    return a


def derivative(y):
    return [(i + 1) * v for i, v in enumerate(y[1:])]


def log_derivative(y):
    return divide(derivative(y), y)


# Modified ratios and logarithmic derivatives (S4–S5)
# ────────────────────────────────────────────────────


def modified_ratio(c):
    def s(n):
        return (
            1 / mp.log(c[n - 2] ** 2 / (c[n] * c[n - 4]))
            + 1 / mp.log(c[n - 3] ** 2 / (c[n - 1] * c[n - 5]))
        ) / 2

    def R(n):
        a, b = s(n), s(n - 2)
        return (c[n - 2] * c[n - 3] / (c[n] * c[n - 1])) ** mp.mpf(".25") * mp.exp(
            (a + b) / (2 * a * (a - b))
        )

    def extrapolate(n, theta):
        ratio = (mp.mpf(n + 1) / (n - 1)) ** (1 + theta)
        return (ratio - 1) / (ratio * R(n) - R(n - 2))

    for n in range(7, len(c)):
        yield (
            n,
            1 / R(n),
            *(
                [extrapolate(n, mp.mpf(a)) for a in (".504", ".45", ".55")]
                if n >= 9
                else ["", "", ""]
            ),
        )


def approximants(n):
    # Use all near diagonal entries, no selection by numerical agreement.
    for j in range(1, n):
        i = n - 1 - j
        if abs(i - j) <= 2:
            yield i, j


def positive_poles(p, q):
    # Double precision serves only for seeds. Then refine with the
    # high-precision polynomial; sorted in the actual series variable.
    approx = np.roots([float(v) for v in q[::-1]])

    def Q(z):
        return mp.polyval(q[::-1], z)

    for seed in sorted(u.real for u in approx if u.real > 0 and abs(u.imag) < 1.0e-7):
        z = mp.findroot(Q, mp.mpf(float(seed)), solver="newton", verify=False)
        assert abs(Q(z)) < mp.mpf("1.e-48") * max(mp.mpf(1), abs(z) ** (len(q) - 1))
        yield z, mp.polyval(p[::-1], z) / mp.polyval(q[::-1], z, derivative=True)[1]


def all_poles(c, strong):
    d = log_derivative(c)
    for n in range(5, len(d) + 1):
        for i, j in approximants(n):
            p, q = mp.pade(d, i, j)
            poles = list(positive_poles(p, q))
            if not poles:
                yield n, i, j, 0, "", "", "no_positive_root"
            for r, (z, res) in enumerate(poles, 1):
                g = 1 / z if strong else mp.sqrt(z)
                value = -res if strong else res
                yield n, i, j, r, g, value, "small_residue" if abs(res) < mp.mpf(".001") else "raw"


def exponents(c, scale, sign, change):
    # F=(1-x)d log f/dx, optionally composed with x=2u-u^2.
    # Treat the printed decimal inputs as rationals for the pole test.
    a = log_derivative([v * scale**i for i, v in enumerate(c)])
    f = [v - w for v, w in zip(a, [0] + a)]
    if change:
        f = reexpand(f)
    for n in range(len(f) - 2, len(f) + 1):
        for i, j in approximants(n):
            pq = pade(f[:n], i, j)
            if pq is None:
                continue
            p, q = pq
            if not sum(q) or pole_count(q):
                continue
            yield n - 1, i, j, sign * sum(p) / sum(q)


def reexpand(c):
    """Composition x=2u-u^2: the square root is p=1-u on the real branch."""
    return [c[0]] + [
        sum(
            c[n] * (-1) ** (j - n) * 2 ** (2 * n - j) * comb(n, j - n)
            for n in range((j + 1) // 2, j + 1)
        )
        for j in range(1, len(c))
    ]


# Series reversion, exact Padé approximants and Sturm tests (S4)
# ───────────────────────────────────────────────────────────────


def compose(y, k):
    v = [F(0)] * len(y)
    for a in y[::-1]:
        v = mul(v, k)
        v[0] += a
    return v


def inverse(w):
    n = len(w)
    k = [F(0)] * n
    assert w[0] == 0 and w[1] != 0
    for j in range(1, n):
        k[j] = (int(j == 1) - compose(w[: j + 1], k[: j + 1])[j]) / w[1]
    assert compose(w, k) == compose(k, w) == [0, 1] + [0] * (n - 2)
    return k


def weighted(y):
    return [v - u for v, u in zip(y, [0] + y)]


def reciprocal(y):
    return divide([F(1)] + [F(0)] * (len(y) - 1), y)


def lagrange(obs, w):
    """Compute obs(K) without first constructing the inverse K of w."""
    assert w[0] == 0 and w[1] != 0 and len(obs) <= len(w)
    n = len(obs) - 1
    ratio = reciprocal(w[1 : n + 1])
    power = [F(1)] + [F(0)] * (n - 1)
    d = derivative(obs)
    out = [obs[0]]
    for i in range(1, n + 1):
        power = mul(power, ratio)
        out.append(sum(d[j] * power[i - 1 - j] for j in range(i)) / i)
    return out


def estimator(w, f):
    # w = 1 - (f/f0)^a. p tends to the inverse singular exponent in w.
    r = inverse(w)
    p = [int(j == 0) - v for j, v in enumerate(weighted(log_derivative(derivative(r))))]
    corr = divide(weighted(derivative(r))[:-1], p)
    g = [a + b for a, b in zip(r, corr)]
    # Independently, k + (log f)'/(log f)'' eliminates the leading singular term.
    d = log_derivative(f)
    test = divide(d[:-1], derivative(d))
    test[1] += 1
    assert lagrange(test, w) == g
    return r, p, g


def trim(y):
    v = y[:]
    while v and v[-1] == 0:
        v.pop()
    return v


def remainder(a, b):
    t = trim(a)
    while len(t) >= len(b):
        h = t[-1] / b[-1]
        i = len(t) - len(b)
        for j, v in enumerate(b):
            t[i + j] -= h * v
        t = trim(t)
    return t


def pole_count(q):
    # Distinct denominator zeros on (0,1] by the exact Sturm chain.
    q = trim(q)
    assert q[0] != 0
    if len(q) == 1:
        return 0
    seq = [q, derivative(q)]
    while rem := remainder(*seq[-2:]):
        seq.append([-v / abs(rem[-1]) for v in rem])

    def changes(v):
        s = [z > 0 for z in v if z]
        return sum(a != b for a, b in pairwise(s))

    return changes([t[0] for t in seq]) - changes([sum(t) for t in seq])


def pade(y, a, b):
    # P/Q = y mod w^(a+b+1). A singular system is not used.
    assert len(y) == a + b + 1
    A = [
        [y[i - j] if i >= j else F(0) for j in range(1, b + 1)] + [-y[i]]
        for i in range(a + 1, len(y))
    ]
    for j in range(b):
        pivot = next((i for i in range(j, b) if A[i][j]), None)
        if pivot is None:
            return None
        A[j], A[pivot] = A[pivot], A[j]
        A[j] = [z / A[j][j] for z in A[j]]
        for i in range(b):
            if i != j:
                A[i] = [v - A[i][j] * z for v, z in zip(A[i], A[j])]
    q = [F(1)] + [u[-1] for u in A]
    p = mul(y, q + [F(0)] * a)
    assert all(v == 0 for v in p[a + 1 :])
    return p[: a + 1], q


def inverse_analysis(out):
    mp.mp.dps = 100
    assert pole_count([F(1), F(-2), F(1)]) == 1
    assert pole_count([F(1), F(-5), F(6)]) == 2
    assert pole_count([F(1), F(0), F(1)]) == 0
    logs = []
    summary = []
    series = []

    def trial(lattice, label, arr, back=lambda x: x, offset=2):
        for j, a in enumerate(arr):
            series.append((lattice, label, j, a))
        for n in range(6, len(arr) + 1):
            xs = []
            for i, j in approximants(n):
                pq = pade(arr[:n], i, j)
                if pq is None:
                    logs.append(
                        (lattice, label, n - 1 + offset, n - 1, i, j, "singular", "", "", "")
                    )
                    continue
                p, q = pq
                poles = pole_count(q)
                raw = sum(p) / sum(q) if sum(q) else ""
                keep = not poles and sum(q) != 0
                if keep:
                    xs.append(back(real(raw)))
                logs.append(
                    (
                        lattice,
                        label,
                        n - 1 + offset,
                        n - 1,
                        i,
                        j,
                        "pass" if keep else "pole",
                        poles,
                        raw,
                        back(real(raw)) if keep else "",
                    )
                )
            if xs:
                summary.append(
                    (lattice, label, n - 1 + offset, n - 1, len(xs), median(xs), min(xs), max(xs))
                )

    for label, suff in [("square", "2d_exact"), ("chain", "1d")]:
        h = [v[2] for v in table("high_" + suff)]
        gap = [v[2] for v in table("gap_" + suff[:2])]
        one = lambda v: [int(j == 0) - a for j, a in enumerate(v)]
        wc = one(reciprocal(h))
        wg = one([v / gap[0] for v in gap])
        rc, pc, kc = estimator(wc, h)
        rg, pg, kg = estimator(wg, gap)
        assert len(h) == len(gap)
        rest = weighted(log_derivative(compose(h, rg)))
        # The ratio identity uses d/dk before reversion instead of d/dw after.
        assert lagrange([-v for v in divide(log_derivative(h), log_derivative(gap))], wg) == rest
        trial(label, "g_chi", kc, lambda x: 1 / x)
        trial(label, "gamma_inv", pc)
        trial(label, "gamma_over_znu", rest, offset=1)
        if label == "chain":
            assert rg == wg == [0, 1] + [0] * (len(gap) - 2)
            assert kg == pg == [1] + [0] * (len(kg) - 1)
        else:
            trial(label, "g_gap", kg, lambda x: 1 / x)
            trial(label, "znu_inv", pg)
            trial(label, "g_chi_direct", rc, lambda x: 1 / x, offset=0)
            trial(label, "g_gap_direct", rg, lambda x: 1 / x, offset=0)
        # Sensitivity to a natural alternate parametrization, exponent doubled.
        for key, w, y in (("chi", wc, h), ("gap", wg, gap)):
            w2 = [2 * x - t for x, t in zip(w, mul(w, w))]
            _, _, est = estimator(w2, y)
            trial(label, "g_" + key + "_power2", est, lambda x: 1 / x)
        if label == "square":
            mag = [v[2] for v in table("weak_2d_exact")]
            for power, mm in [(1, mag), (2, mul(mag, mag))]:
                _, _, km = estimator(one(mm), mag)
                trial(label, "g_mag_power" + str(power), km, mp.sqrt)
    save(out, "inverse_series", "lattice,observable,w_order,coefficient", series)
    save(
        out,
        "inverse_pade",
        "lattice,observable,input_order,w_order,L,M,status,pole_count,raw_fraction,estimate",
        logs,
    )
    save(
        out,
        "inverse_summary",
        "lattice,observable,input_order,w_order,kept,median,min,max",
        summary,
    )
    return {(lattice, label, n): med for lattice, label, n, _, _, med, _, _ in summary}


# Nonlinear responses and differential approximants (S6)
# ───────────────────────────────────────────────────────


def choose(t, n):
    c = F(1)
    for j in range(n):
        c = c * (t - j) / (j + 1)
    return c


def weight(j, s, m):
    return -factorial(2 * m) * choose(F(1 - j, 2) - s, m)


def response(j, p, m):
    return sum(v * weight(j, s, m) for s, v in enumerate(p))


def solve(a):
    for j in range(len(a)):
        assert a[j][j] != 0
        a[j] = [v / a[j][j] for v in a[j]]
        for i in range(len(a)):
            if i != j:
                a[i] = [v - a[i][j] * w for v, w in zip(a[i], a[j])]
    return [r[-1] for r in a]


def angles(low, high):
    # [k^j]e(k,h)=(1+h^2)^((1-j)/2) P_j(1/(1+h^2)).
    # Increasing field derivatives give a triangular polynomial basis in s.
    p = []
    for j, row in enumerate(low):
        assert row[0] == high[j][0] == j and all(v == 0 for v in row[2 + j :])
        q = row[1 : 2 + j]
        d = j + 1 - len(q)
        target = [-high[j][1]] + high[j][2:]
        assert 0 <= d <= len(target)
        if d:
            M = [
                [weight(j, s, m) for s in range(len(q), j + 1)] + [target[m] - response(j, q, m)]
                for m in range(d)
            ]
            q += solve(M)
        assert all(response(j, q, m) == v for m, v in enumerate(target))
        p.append(q)
    return p


def quotients(p, M=11):
    chi2 = [response(j, v, 1) for j, v in enumerate(p)]
    power = chi2
    for m in range(2, M + 1):
        power = mul(power, chi2)
        chi = [response(j, v, m) for j, v in enumerate(p)]
        assert all(power)
        q = [x / (chi[0] * b) for x, b in zip(chi, power)]
        assert q[0] == 1
        yield m, chi, q


def change(q, a, rho):
    # Exact power series composition for x=(1-t)/(1+a*t), t=(1-u)^(1/rho).
    t = [(-1) ** r * choose(1 / rho, r) for r in range(len(q))]
    x = divide(
        [int(i == 0) - v for i, v in enumerate(t)], [int(i == 0) + a * v for i, v in enumerate(t)]
    )
    f = [F(0)] * len(q)
    for v in q[::-1]:
        f = mul(f, x)
        f[0] += v
    return [real(v) for v in f]


def approximant(f, p, q, d, rho):
    n = len(f) - 1
    assert p + q == n - 1 - d
    D = [i * v for i, v in enumerate(f)]
    D = [v - u for v, u in zip(D, [0] + D)]
    M = [
        [D[r - j] if r >= j else 0 for j in range(1, p + 1)]
        + [f[r - j] if r >= j else 0 for j in range(q + 1)]
        for r in range(d + 1, n + 1)
    ]
    try:
        co = list(mp.lu_solve(mp.matrix(M), mp.matrix([-D[r] for r in range(d + 1, n + 1)])))
    except ZeroDivisionError:
        return None, None
    A = [1] + co[:p]
    B = co[p:]
    if not mp.fsum(A):
        return None, None
    roots = np.roots([float(v) for v in A[::-1]])
    dist = min((abs(w - min(1, max(0, w.real))) for w in roots), default=100)
    lam = -real(rho) * mp.fsum(B) / mp.fsum(A)
    return lam, float(dist)


def nonlinear_fits(p, out):
    mp.mp.dps = 100
    save(
        out,
        "rotated_full",
        "k_order,coefficients_ascending_in_x",
        [(j, " ".join(map(str, r))) for j, r in enumerate(p)],
    )
    allq = list(quotients(p))
    save(
        out,
        "nonlinear_coefficients",
        "m,order,chi_2m,quotient",
        [(m, j, u, v) for m, chi, q in allq for j, (u, v) in enumerate(zip(chi, q))],
    )
    records = []
    by_m = []
    summary = []
    for rho in (F(49, 100), F(52, 100), F(55, 100)):
        for n in range(9, len(p)):
            mb = []
            counts = 0
            for m, chi, q in allq:
                if m < 4:
                    continue
                over_a = []
                m_count = 0
                for a in (F(0), F(1, 2), F(1)):
                    f = change(q[: n + 1], a, rho)
                    ab = []
                    for d in (3, 5, 7):
                        for i in range(n - d):
                            j = n - 1 - d - i
                            if min(i, j) < 1 or abs(i - j) > 2:
                                continue
                            lam, dist = approximant(f, i, j, d, rho)
                            if lam is None:
                                continue
                            alpha = 2 - (lam - 1) / (m - 1)
                            ok = lam > 0 and dist >= 0.03
                            records.append(
                                (float(rho), n, m, float(a), i, j, d, lam, dist, alpha, int(ok))
                            )
                            if ok:
                                ab.append(alpha)
                    counts += len(ab)
                    m_count += len(ab)
                    if ab:
                        over_a.append(median(ab))
                if over_a:
                    mb.append(median(over_a))
                if rho == F(52, 100) and n >= 12:
                    by_m.append((n, m, m_count, len(over_a), median(over_a) if over_a else ""))
            assert mb
            summary.append((float(rho), n, counts, len(mb), median(mb), min(mb), max(mb)))

    save(out, "alpha_by_m", "order,m,kept,coordinates,median_alpha", by_m)
    save(
        out, "nonlinear_fits", "rho,order,m,a,deg_A,deg_B,deg_D,lambda,distance,alpha,kept", records
    )
    save(
        out,
        "nonlinear_summary",
        "rho,order,kept,m_count,median_alpha,min_over_m,max_over_m",
        summary,
    )

    return next(row[4] for row in summary if row[0] == 0.52 and row[1] == 14)


def nonlinear_analysis(out):
    low = table("angle_low")
    high = table("fourth")
    assert all(a[:3] == b for a, b in zip(high, table("high_2d_exact")))
    p = angles(low, high)
    six = table("sixth")
    assert [r[:4] for r in six] == high[: len(six)]
    assert angles(low[: len(six)], six) == p[: len(six)]
    assert angles([r[:11] for r in low[: len(six)]], high) == p[: len(six)]
    return nonlinear_fits(p, out), p


# Observables, plaquette and ninth-order threshold test
# ──────────────────────────────────────────────────────


def plaquette(out):
    # Independent 16-state Hamiltonian in the Z basis. Four distinct open bonds.
    bonds = rectangle(2, 2)
    h = mp.matrix(16)
    for s in range(16):
        h[s, s] = sum(2 * (((s >> i) ^ (s >> j)) & 1) - 1 for i, j in bonds)
        for i in range(4):
            h[s, s ^ (1 << i)] = -3
    ed = mp.eigsy(h, eigvals_only=True)[0] / 4
    energy = coefficients(ising(4, bonds, 1, 3), 32)
    raw, quad = taylor(energy), gauss(energy)
    save(
        out,
        "plaquette",
        "g,n,ED,Taylor,Gauss,abs_Taylor_error,abs_Gauss_error",
        [(3, 32, ed, raw, quad, abs(raw - ed), abs(quad - ed))],
    )


def threshold(out):
    # Locate a crossing, without assuming this is the smallest positive root.
    rows = []
    for label, j, sign in (("left", 1348622, -1), ("right", 1348623, 1)):
        k = F(j, 10**7)
        series = table("threshold_" + label)
        assert len(series) == 10 and series[0][1] == -2 * j - 10**7
        for n in range(1, 9):
            assert series[n][1] / 10**7 == c(n, k)
        z = 4 * sum(n * b for n, b in series) / 10**7
        assert z > 0 and sign * (z * z - 3) > 0
        rows.append((9, k, real(1 / k), real(z), real(z) - mp.sqrt(3), sign))
    save(out, "threshold", "n,k,g,four_Y_n,minus_sqrt3,exact_sign", rows)


def torque(out):
    """Torque and longitudinal polarization at fixed total field, N=10."""
    curves = [response_enclosure([v / g for _, v in table(f"path{g}")], 1) for g in (2, 5)]
    rows = []
    for label, p in field_grid(5000):
        row = [label]
        for curve in curves:
            lo, hi = curve(p)
            # T/q = m_z - (p/q)m_x and m_z^2 + m_x^2 <= 1.
            x = 1 - p**2
            mz_hi = min(F(1), x * hi + p * root_bound(1 - x * hi**2, True))
            # Work per angle is q B. Round the square roots outwards.
            band = (root_bound((1 - p**2) * lo**2, False), root_bound((1 - p**2) * hi**2, True))
            row.extend((*outward(band, 10), *outward((lo, mz_hi), 10)))
        rows.append(row)
    save(out, "figure1", "p,T2_lo,T2_hi,mz2_lo,mz2_hi,T5_lo,T5_hi,mz5_lo,mz5_hi", rows)


def inputs(out, gstar):
    columns = []
    for label, units in (("path2", 2), ("critical_path", 1), ("path5", 5)):
        energy = [r[1] / units for r in table(label)]
        if label == "critical_path":
            assert abs(real(energy[0]) + 1 + 2 / gstar) < mp.mpf("1e-14")
        else:
            assert all(c(n, F(1, units)) == energy[n] for n in range(1, 9))
        columns.append([real(energy[n] / binomial_weight(n)) for n in range(1, 11)])
    save(out, "figureS1", "n,g2,gstar,g5", [(n, *r) for n, r in enumerate(zip(*columns), 1)])
    assert all(b == 3 * c(int(j), "1/3") for j, b in table("rotation_g3")[1:])


def field_sensitivity(out, fields):
    """Hold the analysis protocol fixed while changing the estimated field."""
    chi, gap, mag = (
        [row[2] for row in table(name)] for name in ("high_2d_exact", "gap_2d", "weak_2d_exact")
    )
    fits, summary, main = [], [], {}
    for origin, (path, decimal_k) in ROTATION_PATHS.items():
        k = F(decimal_k)
        field = fields[origin]
        assert abs(real(k) - 1 / field) < mp.mpf("5.1e-18")
        rows = table(path)
        assert [row[0] for row in rows] == list(range(13))
        rot = [r[1] for r in rows]
        assert abs(rot[0] + 1 + 2 * k) < F(1, 10**14)
        assert all(abs(rot[n] - c(n, k)) < F(1, 10**13) for n in range(1, 9))
        for label, y, scale, sign, r in (
            ("beta", mag, 1 / k**2, -1, 0),
            ("gamma", chi, k, 1, 0),
            ("znu", gap, k, -1, 0),
            ("inv_delta_r2", rot, F(1), 1, 2),
            ("inv_delta_r3", rot, F(1), 1, 3),
        ):
            for _ in range(r):
                y = derivative(y)
            values = []
            for transform in (0, 1):
                sample = []
                for degree, l, m, b in exponents(y, scale, sign, transform):
                    value = 2 * r - 1 - 2 * b if r else b
                    fits.append((origin, label, transform, degree, l, m, real(value)))
                    sample.append(value)
                if not sample:
                    raise ValueError(f"No admissible fit for {origin}/{label}/{transform}")
                values.append((real(median(sample)), len(sample)))
            (direct, nd), (mapped, nm) = values
            summary.append((origin, field, decimal_k, label, direct, mapped, nd, nm))
            if origin == "ratio":
                main[label] = (direct, mapped)
    save(out, "exponent_fits", "field,quantity,sqrt_transform,degree,L,M,value", fits)
    save(
        out,
        "field_sensitivity",
        "field,g,k_input,quantity,direct,sqrt_transform,kept_direct,kept_mapped",
        summary,
    )
    save(
        out,
        "exponent_sensitivity",
        "quantity,direct,sqrt_transform",
        [(key, *v) for key, v in main.items()],
    )
    return main


def scaling(nu, eta):
    return (nu * (1 + eta) / 2, nu * (2 - eta), nu, eta, (1 + eta) / (5 - eta), 2 - 3 * nu)


def run(out, checks=False):
    mp.mp.dps = 100
    out.mkdir(parents=True, exist_ok=True)
    if out.resolve() == DATA.resolve():
        raise ValueError("Choose a separate output directory.")
    inv = inverse_analysis(out)
    alpha, polynomials = nonlinear_analysis(out)
    interpolate(out)
    if checks:
        print("Checking pinned clusters and independent open rectangles.", flush=True)
        assert independent_checks(out) == polynomials[:9]
    chi, mag = (
        [real(row[2]) for row in table(name)] for name in ("high_2d_exact", "weak_2d_exact")
    )
    ratios = list(modified_ratio(chi))
    save(out, "modified_ratio", "n,g_direct,g_ext_0504,g_ext_045,g_ext_055", ratios)
    ratio = {r[0]: r[2] for r in ratios}
    gstar = ratio[16]
    inputs(out, gstar)
    torque(out)
    save(out, "weak_poles", "n,L,M,pole_index,g,residue,status", all_poles(mag, False))

    qmc = mp.mpf("3.044330")  # Huang et al. Used only for the vertical origin of Fig. 2.
    fig2 = []
    for n in range(12, 17):
        vals = (inv["square", "g_chi", n], inv["square", "g_gap", n], ratio[n])
        fig2.append((n, *vals, *(1000 * (v - qmc) for v in vals)))
    save(out, "figure2", "n,g_chi,g_gap,g_ratio,offset_chi,offset_gap,offset_ratio", fig2)
    estimates = field_sensitivity(
        out, {"ratio": gstar, "gap": inv["square", "g_gap", 16], "chi": inv["square", "g_chi", 16]}
    )
    eta = 2 - inv["square", "gamma_over_znu", 16]
    # Reference columns use external central values, with z=1 and hyperscaling.
    mc = scaling(mp.mpf(".62998"), mp.mpf(".036284"))
    bootstrap = scaling(1 / (3 - mp.mpf("1.41262528")), 2 * mp.mpf(".518148806") - 1)
    rows = [
        (label, *estimates[label], mc[j], bootstrap[j])
        for j, label in enumerate(("beta", "gamma", "znu"))
    ]
    # eta comes from the unbiased exponent ratio. No mapped fit is assigned.
    rows.append(("eta", eta, "", mc[3], bootstrap[3]))
    for r in (2, 3):
        key = f"inv_delta_r{r}"
        rows.append((key, *estimates[key], mc[4], bootstrap[4]))
    save(out, "table1", "exponent,direct,sqrt_transform,MC_3D,bootstrap", rows)
    save(
        out,
        "alpha_benchmarks",
        "nonlinear14,hyperscaling_from_gap,MC_3D,bootstrap",
        [(alpha, 2 - 3 * estimates["znu"][1], mc[5], bootstrap[5])],
    )
    plaquette(out)
    threshold(out)
    print("Ising   g_chi, g_gap, g_star =", ", ".join(mp.nstr(v, 9) for v in fig2[-1][1:4]))
    print(
        "Ising   direct / mapped",
        ", ".join(f"{name}={mp.nstr(a, 5)}/{mp.nstr(b, 5)}" for name, (a, b) in estimates.items()),
    )
    print(f"Ising   eta={mp.nstr(eta, 5)}, exploratory alpha={mp.nstr(alpha, 5)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reproduced/ising"))
    parser.add_argument("--checks", action="store_true")
    opts = parser.parse_args()
    run(opts.out, opts.checks)

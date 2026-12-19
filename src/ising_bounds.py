"""Finite spatial cluster criterion for g_c, zero T, H=-sum XX-g sum Z.
All floating-point computations are used for proposing a witness. The final
checks use integer arithmetic, without relying on a floating-point error bar.
"""

import os

for env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[env] = "1"
import argparse
import csv
from fractions import Fraction as F
from math import ceil, comb, isqrt
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import LinearOperator, cg, eigsh

if not __debug__:
    raise RuntimeError("Run without -O. Exact verification requires assertions.")


def sites(shape):
    if shape == "single":
        return [(0, 0)]
    if shape == "cross5":
        return [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
    mask = {
        "box9": lambda a, b: a <= 1,
        "diamond13": lambda a, b: a + b <= 2,
        "plus17": lambda a, b: a + b <= 2 or (a == 3 and b == 0),
        "box21": lambda a, b: a <= 2 and b <= 1,
        "diamond25": lambda a, b: a + b <= 3,
    }[shape]
    return sorted(
        [
            (x, y)
            for y in range(-3, 4)
            for x in range(-3, 4)
            if mask(max(abs(x), abs(y)), min(abs(x), abs(y)))
        ],
        key=lambda t: abs(t[0]) + abs(t[1]),
    )


def orbit(points, flip=False):
    n = len(points)
    index = np.arange(2**n, dtype=np.int32)
    rep = index.copy()
    for rotation in range(1, 8):
        perm = []
        for x, y in points:
            if rotation & 1:
                x = -x
            if rotation & 2:
                y = -y
            if rotation & 4:
                x, y = y, x
            perm.append(points.index((x, y)))
        image = np.zeros_like(index)
        for j in range(0, n, 8):
            table = np.array(
                [
                    sum(((t >> i) & 1) << v for i, v in enumerate(perm[j : j + 8]))
                    for t in range(256)
                ],
                dtype=np.int32,
            )
            image += table[(index >> j) & 255]
        np.minimum(rep, image, out=rep)
    if flip:
        # In the original basis, quotient by the global spin flip as well.
        # Each transformed configuration can also be complemented.
        np.minimum(rep, rep[::-1], out=rep)
        index = np.arange(len(rep), dtype=np.int32)
    representatives = index[index == rep]
    ids = np.zeros(len(index), dtype=np.int32)
    counts = np.array([int(s).bit_count() for s in representatives], dtype=np.int32)
    parity = counts % 2
    if flip:
        ids[representatives] = np.arange(len(representatives))
        sizes = np.bincount(rep, minlength=2**n)[representatives]
        assert sizes.sum() == 2**n
        return ids[rep], representatives, sizes
    for p in range(2):
        ids[representatives[parity == p]] = np.arange(np.count_nonzero(parity == p))
    sizes = np.bincount(rep, minlength=2**n)[representatives]
    assert sizes.sum() == 2**n
    return ids[rep], [
        (representatives[parity == p], sizes[parity == p], 2 * counts[parity == p] - n)
        for p in range(2)
    ]


class Sector:
    def __init__(self, orbits, ids, links, cuts):
        reps, self.size, self.diag = orbits
        self.center_z = 1 - 2 * (reps & 1)
        self.root = np.sqrt(self.size)
        self.pairs = ids[reps[:, None] ^ np.array(links, dtype=np.int32)[None, :]]
        self.central = ids[reps ^ 1]
        self.boundary = ids[reps[:, None] ^ np.array(cuts, dtype=np.int32)[None, :]]
        self.length = len(reps)
        self.T = self.matrix(self.pairs, self)

    def matrix(self, cols, target):
        nr, nc = cols.shape
        i = np.repeat(np.arange(nr, dtype=np.int32), nc)
        j = cols.ravel()
        a = self.root[i] / target.root[j]
        return csr_matrix((a, (i, j)), shape=(nr, target.length))

    def H(self, g):
        return diags(g * self.diag) - self.T

    def sum_at(self, c, x):
        # All entries are Python integers, including the summation.
        return x[c].sum(axis=1)

    def L(self, x, scale, gs, es):
        return (self.diag.astype(object) * gs - es) * x - scale * self.sum_at(self.pairs, x)


def solve(A, b, diag=None):
    if len(b) < 3:
        return np.linalg.solve(np.column_stack([A @ v for v in np.eye(len(b))]), b)
    pre = LinearOperator(A.shape, matvec=lambda x: x / diag) if diag is not None else None
    x, status = cg(A, b, rtol=2e-14, atol=1e-30, maxiter=500, M=pre)
    assert status == 0
    return x


class Cluster:
    def __init__(self, shape):
        points = sites(shape)
        assert points[0] == (0, 0)
        n = len(points)
        self.n = n
        links = []
        cuts = []
        for i, (x, y) in enumerate(points):
            for u, v in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)]:
                if (u, v) not in points:
                    cuts.append(1 << i)
                else:
                    j = points.index((u, v))
                    if i < j:
                        links.append(1 << i | 1 << j)
        ids, parts = orbit(points)
        self.E, self.O = [Sector(part, ids, links, cuts) for part in parts]
        self.A = self.E.matrix(self.E.central[:, None], self.O)
        self.B = self.E.matrix(self.E.boundary, self.O)
        self.last = None

    def phi(self, g, propose=False):
        E, O = self.E, self.O
        h = E.H(g)
        if h.shape[0] == 1:
            e = h[0, 0]
            v = np.ones(1)
        else:
            if self.last is None:
                self.last = E.root * np.exp(-0.7 * (E.diag + self.n))
            w, V = eigsh(h, k=1, which="SA", v0=self.last, tol=3e-15)
            e = w[0]
            v = abs(V[:, 0])
            self.last = v
        d = O.H(g) - diags(np.full(O.length, e))
        w = solve(d, self.A.T @ v, d.diagonal())
        p = 2 * np.dot(v, self.B @ w)
        if not propose:
            return p
        z = solve(d, self.B.T @ v, d.diagonal())
        he = h - diags(np.full(E.length, e))
        a = LinearOperator(h.shape, matvec=lambda t: he @ t + v * np.dot(v, t), dtype=float)
        y = solve(a, self.A @ z + self.B @ w - p * v, he.diagonal() + v * v)
        return p, e, v / E.root, w / O.root, z / O.root, y / E.root

    def certificate(self, g, iterations=40):
        """Use an upper Rayleigh bound and positive supersolutions of two odd
        linear systems. The last inequality is the row test for a Metzler
        matrix, with a nonnegative diagonal multiplier. See PDF for proof."""
        E, O = self.E, self.O
        p, e, v, w, z, y = self.phi(float(g), True)
        assert p < 1
        scale = 10**11
        gs = int(scale * g)
        assert F(gs, scale) == g
        es = ceil(scale * (float(e) + 1.0e-10))
        # Optional relaxation improves tiny components of the witness.
        De = E.diag * float(g) - e
        Do = O.diag * float(g) - e
        if self.n > 1:
            for _ in range(iterations):
                v = v[E.pairs].sum(axis=1) / De
                w = (w[O.pairs].sum(axis=1) + v[O.central]) / Do
                z = (z[O.pairs].sum(axis=1) + v[O.boundary].sum(axis=1)) / Do
                y = (y[E.pairs].sum(axis=1) + z[E.central] + w[E.boundary].sum(axis=1) - p * v) / De
        y += (1 + max(0.0, -min(y / v))) * v

        def integers(x):
            return np.array([round(float(t) * 2.0**100) for t in x], dtype=object)

        v, w, z, y = map(integers, [v, w * (1 + 2.0e-9), z * (1 + 2.0e-9), y])
        assert all(min(q) > 0 for q in (v, w, z, y))
        a = E.L(v, scale, gs, es)
        assert sum(v * a * E.size.astype(object)) <= 0, "Rayleigh upper bound failed"
        assert min(O.L(w, scale, gs, es) - scale * v[O.central]) > 0, "center supersolution failed"
        assert min(O.L(z, scale, gs, es) - scale * O.sum_at(O.boundary, v)) > 0, (
            "boundary supersolution failed"
        )
        t = scale * (z[E.central] + E.sum_at(E.boundary, w)) - E.L(y, scale, gs, es)
        assert min(v * (scale * v - t) + y * a) > 0, "Metzler row bound failed"
        return p

    def x_certificate(self, g, iterations=40, bound=None):
        # In this basis physical X_center is a diagonal operator.
        E = self.E
        h = E.H(float(g))
        if E.length == 1:
            e = h[0, 0]
            v = np.ones(1)
        else:
            w, U = eigsh(h, k=1, which="SA", v0=self.last, tol=3e-15)
            e = w[0]
            v = abs(U[:, 0])
        X = np.dot(E.center_z, v * v)
        he = h - diags(np.full(E.length, e))
        a = LinearOperator(h.shape, matvec=lambda t: he @ t + v * np.dot(v, t), dtype=float)
        y = solve(a, (E.center_z - X) * v, he.diagonal() + v * v)
        v = v / E.root
        y = y / E.root
        D = E.diag * float(g) - e
        if self.n > 1:
            for _ in range(iterations):
                v = v[E.pairs].sum(axis=1) / D
                y = (y[E.pairs].sum(axis=1) + (E.center_z - X) * v) / D
        y += (1 + max(0.0, -min(y / v))) * v

        def integers(x):
            return np.array([round(float(t) * 2.0**100) for t in x], dtype=object)

        v, y = integers(v), integers(y)
        assert min(v) > 0 and min(y) > 0
        scale = 10**11
        gs = int(scale * g)
        es = ceil(scale * (float(e) + 1.0e-10))
        assert F(gs, scale) == g
        Lv = E.L(v, scale, gs, es)
        assert sum(v * Lv * E.size.astype(object)) <= 0
        # S=Z_center - {diag(y/v), H-E*}. Bound its Perron eigenvalue.
        t = scale * E.center_z.astype(object) * v - E.L(y, scale, gs, es)
        r = g * infrared_constant() ** 2 if bound is None else 1 / bound
        assert min(scale * r.denominator * v * v - r.numerator * (v * t - y * Lv)) > 0
        return X


def infrared_constant():
    # Integral of 1/sqrt(4-2 cos x-2 cos y). The n-th term for 2I
    # equals binom(4n,2n)*binom(2n,n)^2/256^n. Round up throughout.

    S = 10**20
    N = 4096
    val = total = S
    for n in range(N):
        # ratio of successive terms = (4n+1)(4n+2)(4n+3)(4n+4)/(256(n+1)^4)
        den = 256 * (n + 1) ** 4
        val = (val * (4 * n + 1) * (4 * n + 2) * (4 * n + 3) * (4 * n + 4) + den - 1) // den
        total += val
    # Tail in I <= (2*pi^3*N)^(-1/2) from Wallis, pi > 314159/100000.
    tail = F(S, isqrt(int(2 * F(314159, 100000) ** 3 * N * S * S)))
    up = F(642884, 10**6)
    assert F(total, 2 * S) + tail < up
    return up


def upper(out=None):
    # The field is a rational test point from the Letter, not a root fit.
    g = F(33154, 10000)
    model = Cluster("box21")
    p = model.certificate(g)
    print(f"21 sites, g={float(g)}, Phi={p:.10f} (rows verified with integers)")
    if out:
        with Path(out).open("w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["sites", "even_dim", "odd_dim", "g", "phi_numeric", "integer_test"])
            wr.writerow([model.n, model.E.length, model.O.length, g, p, "PASS"])
    return p


# Weighted infrared inequality and trial energy (Ising S8)
# ─────────────────────────────────────────────────────────


def ising_trial(g, params):
    # Independent A spins in the Z basis. Each B spin has its own normalized
    # state conditioned on how many of its four A neighbours are down.
    # The eight spins surrounding a given A spin give the overlap for X_A.
    from itertools import product

    ts = [F(k, 10**6) for k in params]
    a = [(1 - t * t) / (1 + t * t) for t in ts]
    b = [2 * t / (1 + t * t) for t in ts]
    assert all(x * x + y * y == 1 for x, y in zip(a, b))
    p = b[0] ** 2
    zz = xb = F(0)
    for k in range(5):
        w = comb(4, k) * p**k * (1 - p) ** (4 - k)
        zz += w * (1 - F(k, 2)) * (a[1 + k] ** 2 - b[1 + k] ** 2)
        xb += w * 2 * a[1 + k] * b[1 + k]
    overlap = [a[i] * a[i + 1] + b[i] * b[i + 1] for i in range(1, 5)]
    xa = F(0)
    for bits in product((0, 1), repeat=8):
        s = sum(bits)
        v = p**s * (1 - p) ** (8 - s)
        for i in range(4):
            k = bits[i] + bits[4 + i] + bits[4 + (i + 1) % 4]
            v *= overlap[k]
        xa += 2 * a[0] * b[0] * v
    return -2 * zz - (g / 2) * (xa + xb)


def fourier_bounds():
    s = 10**20
    N = 4096

    def up(x, d):
        return (x + d - 1) // d

    a = s
    j = k = 0
    for n in range(N + 1):
        j += up(a * (4 * n + 1) * (2 * n + 1), 8 * (n + 1) ** 2)
        k += up(a * n, n + 1)
        a = up(a * (4 * n + 1) * (4 * n + 2) * (4 * n + 3) * (4 * n + 4), 256 * (n + 1) ** 4)
    tail = F(s, isqrt(int(2 * F(314159, 100000) ** 3 * N * s * s)))
    j1, k1 = F(163839, 10**6), F(105072, 10**6)
    assert F(j, 2 * s) + tail < j1 and F(k, 2 * s) + tail < k1
    return infrared_constant(), j1, k1


class Original:
    def __init__(self, shape):
        p = sites(shape)
        N = len(p)
        ids, reps, self.size = orbit(p, flip=True)
        self.len = n = len(reps)
        self.r = np.sqrt(self.size)
        self.cols = ids[reps[:, None] ^ (1 << np.arange(N, dtype=np.int32))[None, :]]
        self.diag = np.zeros(n, dtype=np.int32)
        self.cost = np.zeros(n, dtype=np.int32)
        for i, (x, y) in enumerate(p):
            for v in [(x + 1, y), (x, y + 1)]:
                if v in p:
                    self.diag += 2 * (((reps >> i) ^ (reps >> p.index(v))) & 1) - 1
        # minus four times the D4-averaged correlation of diagonal neighbours.
        for x in (-1, 1):
            for y in (-1, 1):
                i, j = p.index((x, 0)), p.index((0, y))
                self.cost += 2 * (((reps >> i) ^ (reps >> j)) & 1) - 1
        row = np.repeat(np.arange(n, dtype=np.int32), N)
        col = self.cols.ravel()
        self.t = csr_matrix((self.r[row] / self.r[col], (row, col)), shape=(n, n))
        assert abs(self.t - self.t.T).max() < 1.0e-12

    def certificate(self, g, lower, iterations=40):
        field = float(g)
        h = diags(self.diag, dtype=float) - field * self.t
        w, u = eigsh(h, k=1, which="SA", v0=self.r, tol=2.0e-15)
        e = w[0]
        v = abs(u[:, 0])
        obs = np.dot(v * v, self.cost)
        print("diagonal correlation", -obs / 4, "cluster dimension", len(v), flush=True)
        he = h - diags(np.full(self.len, e))
        op = LinearOperator(h.shape, matvec=lambda t: he @ t + v * np.dot(v, t), dtype=float)
        y = solve(op, (self.cost - obs) * v, he.diagonal() + v * v)
        v = v / self.r
        y = y / self.r
        for _ in range(iterations):
            v = field * v[self.cols].sum(axis=1) / (self.diag - e)
            y = (field * y[self.cols].sum(axis=1) + (self.cost - obs) * v) / (self.diag - e)
        y += (1 + max(0.0, -min(y / v))) * v
        v, y = [np.array([round(float(t) * 2.0**95) for t in x], dtype=object) for x in (v, y)]
        assert min(v) > 0 and min(y) > 0
        scale = 10**11
        gs = int(g * scale)
        es = ceil((e + 1.0e-10) * scale)
        assert F(gs, scale) == g

        def L(x):
            return (self.diag.astype(object) * scale - es) * x - gs * x[self.cols].sum(axis=1)

        Lv = L(v)
        assert sum(v * Lv * self.size.astype(object)) <= 0
        a = self.cost.astype(object) * scale * v - L(y)
        assert min(lower.denominator * (y * Lv - v * a) - 4 * lower.numerator * scale * v * v) > 0
        return -obs / 4


def lower(g=F(2778, 1000), x_bound=F(89071, 100000), d_bound=F(16018, 100000), out=None):
    coeffs = (226287, 181081, 234404, 302548, 383749, 472248)
    e = ising_trial(g, coeffs)
    cluster = Cluster("box21")
    x = cluster.x_certificate(g, bound=x_bound)
    del cluster
    print("X", x, "bound", float(x_bound), flush=True)
    d = Original("box21").certificate(g, d_bound)
    nn = (-e - g * x_bound) / 2
    t = 1 + 2 * nn + d_bound
    i, j, k = fourier_bounds()
    residual = t * t - g * x_bound * (i + 2 * j + k) ** 2
    print(
        "trial upper",
        float(e),
        "nearest lower",
        float(nn),
        "weighted test",
        float(residual),
        flush=True,
    )
    assert t > 0 and residual > 0
    if out:
        with Path(out).open("w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(
                [
                    "g",
                    "X_numeric",
                    "X_upper",
                    "C11_numeric",
                    "C11_lower",
                    "e_trial",
                    "C10_lower",
                    "I00_up",
                    "I10_up",
                    "I11_up",
                    "squared_margin",
                    "result",
                ]
            )
            wr.writerow(
                [g, x, x_bound, d, d_bound, float(e), float(nn), i, j, k, float(residual), "PASS"]
            )
    return residual


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    upper(out / "upper.csv")
    lower(out=out / "lower.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reproduced/ising"))
    run(parser.parse_args().out)

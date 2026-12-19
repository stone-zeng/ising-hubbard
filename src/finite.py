"""Shared finite-volume perturbation theory and moment quadrature for both models.

All entries c[k] with k>0 below are coefficients of x**k in the energy per
site, i.e. c[k]=moment_(k-1)/k in the Letter. c[0] is the energy at x=0.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from math import lcm

import mpmath as mp

if not __debug__:
    raise RuntimeError("Run without -O. Verification requires assertions.")


def rectangle(a, b, periodic=False):
    """Distinct undirected bonds. An open 2 x 2 square has four bonds."""
    if periodic and min(a, b) < 3:
        raise ValueError("Use periods >= 3 to avoid duplicate edges")
    edges = set()
    for y in range(b):
        for x in range(a):
            for u, v in ((x + 1, y), (x, y + 1)):
                if not periodic and (u == a or v == b):
                    continue
                edges.add(tuple(sorted((y * a + x, (v % b) * a + u % a))))
    return sorted(edges)


@dataclass
class Problem:
    n: int
    A: int
    ref: F  # total H(0) reference energy
    neighbours: object  # configurations accessible by a single action of V
    gap: object  # energy above reference at x=0
    dm: object  # M_s-M_ref
    start: int


def ising(n, edges, J, g, A=None, exterior=False):
    """Pauli operators. exterior=True pins all missing neighbours up (degree 4)."""
    if A is None:
        A = g
    assert A >= g and A > 0 and J >= 0

    def nbr(s):
        for i in range(n):
            yield s ^ (1 << i), -g

    def dm(s):
        return -2 * s.bit_count()

    def gap(s):
        if exterior:
            ncut = 4 * s.bit_count() - 2 * sum((s >> i) & (s >> j) & 1 for i, j in edges)
        else:
            ncut = sum(((s >> i) ^ (s >> j)) & 1 for i, j in edges)
        return 2 * J * ncut - A * dm(s)

    # With pinned exterior this constant is a bulk allocation. Only gaps matter.
    return Problem(n, A, F(-A * n - J * (2 * n if exterior else len(edges))), nbr, gap, dm, 0)


def hubbard(a, b, U, t, A, periodic=False):
    """Repulsion U(n_up-1/2)(n_down-1/2); orbital order is up then down."""
    assert U >= 0 and A > 0
    if periodic:
        assert a % 2 == b % 2 == 0
    n = a * b
    edges = rectangle(a, b, periodic)
    up = sum(1 << i for i in range(n) if (i % a + i // a) % 2 == 0)
    mask = (1 << n) - 1
    ref = up | ((mask ^ up) << n)
    hops = [((1 << i | 1 << j) << o, ((1 << j) - (2 << i)) << o) for i, j in edges for o in (0, n)]

    def nbr(s):
        for bond, between in hops:
            if (s & bond).bit_count() == 1:
                sign = 1 - 2 * ((s & between).bit_count() % 2)
                yield s ^ bond, -t * sign

    def dm(s):
        return -(s ^ ref).bit_count()

    def gap(s):
        return -A * dm(s) + U * ((s >> n) & s).bit_count()

    return Problem(n, A, -F(n * U, 4) - n * A, nbr, gap, dm, ref)


def levels(P, N):
    """Shortest hopping distance. Only paths of length <=2N returning to 0 matter."""
    depth = {P.start: 0}
    front = [P.start]
    for k in range(1, N + 1):
        nxt = []
        for u in front:
            for v, _ in P.neighbours(u):
                if v not in depth:
                    depth[v] = k
                    nxt.append(v)
        front = nxt
        if not front:
            break
    return depth


def coefficients(P, N, check=True):
    """Integer Rayleigh-Schroedinger recursion (integer couplings and A).

    Set sqrt(x)=D*z with D twice an lcm of the excitation denominators.
    This makes every coefficient in z integral. Normalize the reference
    component to 1. f[k] denotes [z**(2k)](E-H_00), before division by n.
    A state at distance d contributes only for d <= k <= 2N-d and k=d mod 2.
    """
    if N < 1:
        return [P.ref / P.n]
    dist = levels(P, N)
    states = list(dist)
    idx = {s: i for i, s in enumerate(states)}
    gap = [P.gap(s) for s in states]
    assert min(gap[1:] or [1]) > 0
    dM = [P.A * P.dm(s) for s in states]
    D = 2 * lcm(*gap[1:])
    links = [[(idx[t], D * v) for t, v in P.neighbours(s) if t in idx] for s in states]
    d = list(dist.values())
    if check:
        assert all(abs(d[i] - d[j]) == 1 for i in range(len(states)) for j, v in links[i])
    by_parity = [[i for i in range(1, len(states)) if d[i] % 2 == parity] for parity in range(2)]
    h = [0, D * D // 2]  # 1 - sqrt(1-D^2 z^2)
    for j in range(2, N + 1):
        h.append(h[-1] * D * D * (2 * j - 3) // (2 * j))
    f = [0] * (N + 1)
    psi = [[0] * len(states) for _ in range(2 * N + 1)]
    psi[0][0] = 1
    for k in range(1, 2 * N + 1):
        last = psi[k - 1]
        if k % 2 == 0:
            f[k // 2] = sum(t * last[i] for i, t in links[0])
        limit = min(k, 2 * N - k)
        for i in by_parity[k % 2]:
            if d[i] > limit:
                continue
            num = -sum(t * last[j] for j, t in links[i])
            for j in range(1, (k - d[i]) // 2 + 1):
                num += (f[j] - dM[i] * h[j]) * psi[k - 2 * j][i]
            value, rem = divmod(num, gap[i])
            if check and rem:
                raise ArithmeticError("Nonintegral recursion")
            psi[k][i] = value
    return [P.ref / P.n] + [F(f[k] + P.n * P.A * h[k], P.n * D ** (2 * k)) for k in range(1, N + 1)]


def real(v):
    if isinstance(v, F):
        return mp.mpf(v.numerator) / v.denominator
    return mp.mpf(v)


def jacobi(c):
    """Chebyshev's modified moment algorithm using ordinary monomials.
    Return tridiagonal Jacobi coefficients for moments (j+1)c[j+1].
    Computations must use extra precision because the Hankel problem is ill conditioned.
    """
    N = len(c) - 1
    m = N // 2
    assert m > 0 and N == 2 * m
    curr = [j * real(c[j]) for j in range(1, N + 1)]
    if curr[0] == 0 and all(v == 0 for v in curr):
        return 0, [], []
    mass = curr[0]
    prev = [mp.mpf(0)] * N
    alpha, beta = [], []
    # curr[j] = int x^j P_k(x) dnu, for monic orthogonal P_k.
    for k in range(m):
        if curr[k] <= 0:
            raise ValueError("Hankel pivot not positive. Check precision or support rank.")
        a = curr[k + 1] / curr[k] - (prev[k] / prev[k - 1] if k else 0)
        b = curr[k] / prev[k - 1] if k else 0
        alpha.append(a)
        if k:
            beta.append(mp.sqrt(b))
        if k + 1 < m:
            nxt = [mp.mpf(0)] * k + [
                curr[j + 1] - a * curr[j] - b * prev[j] for j in range(k, N - k - 1)
            ]
            prev, curr = curr, nxt
    return mass, alpha, beta


def rule(c):
    """Gaussian nodes and weights from the first 2m moments."""
    mass, aa, bb = jacobi(c)
    if not aa:
        return [], []

    def custom(d, e):
        for j, a in enumerate(aa):
            d[j] = a
        for j, b in enumerate(bb):
            e[j] = b
        return mass

    r, w = mp.gauss_quadrature(len(aa), custom)
    if not all(0 <= v < 1 for v in r) or not all(v > 0 for v in w):
        raise ValueError("Nonphysical Gauss rule. Increase precision or check the moments.")
    return list(r), list(w)


def evaluate(rulepair, x=1):
    r, w = rulepair
    return mp.fsum(wi * (-mp.log1p(-x * ri) / ri if ri else x) for ri, wi in zip(r, w))


def gauss(c, x=1):
    return real(c[0]) + evaluate(rule(c), real(x))


def taylor(c, x=1):
    return mp.fsum(real(v) * real(x) ** k for k, v in enumerate(c))

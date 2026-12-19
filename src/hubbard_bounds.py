"""Rational checks of the Hubbard extrapolation and the eight-moment example.

All input coefficients are passed in by hubbard.py. Bounds for the numerical
integrals enclose the finite Padé outputs. They control no truncation error.
"""

from fractions import Fraction as F
from itertools import pairwise
from math import comb


def add(p, q):
    return [
        (p[i] if i < len(p) else 0) + (q[i] if i < len(q) else 0)
        for i in range(max(len(p), len(q)))
    ]


def mul(p, q):
    t = [F(0)] * (len(p) + len(q) - 1)
    for i, u in enumerate(p):
        for j, v in enumerate(q):
            t[i + j] += u * v
    return t


def compose(p, q):
    out = [0]
    for a in reversed(p):
        out = add([a], mul(out, q))
    while len(out) > 1 and not out[-1]:
        out.pop()
    return out


def value(p, x):
    v = 0
    for c in reversed(p):
        v = v * x + c
    return v


def det(M):
    if not M:
        return F(1)
    return sum((-1) ** j * w * det([r[:j] + r[j + 1 :] for r in M[1:]]) for j, w in enumerate(M[0]))


def bernstein(p):
    """Coefficients of p(s) in binomial basis on [0,1]."""
    n = len(p) - 1
    return [sum(p[i] * F(comb(k, i), comb(n, i)) for i in range(k + 1)) for k in range(n + 1)]


def quotient(a, b):
    t = []
    for j in range(min(len(a), len(b))):
        t.append((a[j] - sum(b[i] * t[j - i] for i in range(1, j + 1))) / b[0])
    return t


def outward(band, digits):
    """Two decimal strings, with rounding away from the interval."""

    def fixed(x):
        a, b = divmod(abs(x), 10**digits)
        return ("-" if x < 0 else "") + str(a) + "." + str(b).zfill(digits)

    lo, hi = band
    assert lo <= hi
    return fixed(lo * 10**digits // 1), fixed(-((-hi) * 10**digits // 1))


# Equal-order data, different endpoint slopes (Hubbard Supplemental Material)
def power(theta):
    """The first eight coefficients of d/dx [1-(1-x)^theta]."""
    t = [theta]
    for j in range(1, 8):
        t.append(t[-1] * (j - theta) / j)
    return t


def goldstone():
    # H(z) = s^3/(1+s), s=z^(1/4).  Series for H'(1-x).
    u = [F(1)]
    for j in range(1, 8):
        u.append(u[-1] * (j - 1 - F(1, 4)) / j)
    d = mul(mul([4], u), mul(add([1], u), add([1], u)))
    return quotient(add([3], mul([2], u)), d)


def kernel(r):
    """D(x) = r_vec^T (H - x K)^(-1) r_vec = P(x)/Q(x)."""
    H = [[r[i + j] for j in range(4)] for i in range(4)]
    K = [[r[i + j + 1] for j in range(4)] for i in range(4)]

    def matrix(t):
        return [[u - t * v for u, v in zip(row, col)] for row, col in zip(H, K)]

    minors = [det([row[:n] for row in M[:n]]) for M in [K, matrix(1)] for n in range(1, 5)]
    assert min(minors) > 0
    # Determine det(H-xK) from its degree and five exact evaluations.
    d = det(H)
    values = [det(matrix(t)) / d for t in range(5)]
    q = [0]
    basis = [1]
    for j in range(5):
        q = add(q, mul([values[0]], basis))
        basis = mul(basis, [F(-j, j + 1), F(1, j + 1)])
        values = [b - a for a, b in pairwise(values)]
    assert q[0] == 1
    p = mul(r, q)[:4]
    assert mul(r, q)[4:8] == [0] * 4
    return p, q, min(minors)


def integrals(p, q, n, scale=10**14):
    """Bound the integral of the convex resolvent by midpoint and trapezoid sums."""

    def fn(x):
        return value(p, x) / value(q, x)

    lo = hi = 0
    u = F(0)
    fu = fn(u)
    for j in range(1, n + 1):
        v = 1 - F((n - j) ** 2, n * n)
        fv = fn(v)
        lo += (scale * (v - u) * fn((u + v) / 2)) // 1
        hi -= (-scale * (v - u) * (fu + fv) / 2) // 1
        u, fu = v, fv
    return F(lo, scale), F(hi, scale)


def completion(c, a, b, w, n=96):
    """Match a given eight-term series within the positive-moment class."""
    xi = F(199, 200)
    r = [
        (i + 1) * e - a * A - b * B - w * xi**i
        for i, (e, A, B) in enumerate(zip(c, power(F(1, 2)), goldstone()))
    ]
    p, q, minor = kernel(r)
    # Include the fifth, fixed pole.
    P = add(mul(p, [1, -xi]), mul([w], q))
    Q = mul(q, [1, -xi])
    # Certify 2 sqrt(1-x) e'(x) <= 4 for x=1-s^4.
    x = [1, 0, 0, 0, -1]
    poly = add(
        mul(add(mul([4 - a], [2, 4, 2]), [0, -3 * b, -2 * b]), compose(Q, x)),
        mul([0, 0, -4, -8, -4], compose(P, x)),
    )
    assert min(compose(poly, [1, 1])) > 0  # This also covers s>=1.
    margin = min(bernstein(poly))
    assert margin > 0
    lo, hi = integrals(P, Q, n)
    lo += -4 + a + b / 2
    hi += -4 + a + b / 2
    return (lo, hi), minor, margin


def moment_examples(c):
    """At U=4 the same endpoint can be achieved at both prescribed slopes."""
    assert len(c) == 8 and c[0] == F(5, 3)
    b = F(1, 10)
    for a, w in [(F(4, 5), F(3, 25)), (F(56, 25), F(1, 100))]:
        ends = []
        for w0 in (F(0), w):
            band, minor, margin = completion(c, a, b, w0)
            ends.append(band)
            yield (
                a,
                b,
                w0,
                a / 8,
                *outward(band, 6),
                *outward(band, 12),
                outward((minor, minor), 15)[0],
                outward((margin, margin), 12)[0],
            )
        assert ends[0][1] < F("-0.8718") < F("-0.8590") < ends[1][0]


# Independent [3/3] construction and integration with directed rounding
def an(n):
    return F(comb(2 * n, n), 4**n * (2 * n - 1))


def curvature(c, normalize=True):
    """Compute the exact [3/3] numerator and denominator by signed minors."""
    assert len(c) == 8
    v = compose([0] + c, [0, 2, -1])
    d = [-v[i] * i * (i - 1) for i in range(2, 9)]
    r = mul(d, [1] + [-an(n) for n in range(1, 7)])[:7]
    M = [[r[i - j] for j in range(4)] for i in range(4, 7)]
    q = [(-1) ** j * det([s[:j] + s[j + 1 :] for s in M]) for j in range(4)]
    assert q[0]
    if normalize:
        q = [w / q[0] for w in q]
    assert mul(r, q)[4:7] == [0, 0, 0]
    return mul(r, q)[:4], q


def derivative(p):
    return [i * c for i, c in enumerate(p) if i]


def diff_ratio(p, q, m=1):
    # Numerator for d/ds [p / q^m] with denominator q^(m+1).
    out = add(mul(derivative(p), q), [-m * c for c in mul(p, derivative(q))])
    while len(out) > 1 and not out[-1]:
        out.pop()
    return out


def simpson(p, q, n=1024):
    # Bound the integral of P/Q and its error, with exact directed rounding.
    assert n > 0 and not n % 2
    numer = p
    for m in range(1, 5):
        numer = diff_ratio(numer, q, m)
    # Subdivide only for the analytic bound on the fourth derivative.
    max4 = 0
    for j in range(16):
        sub = [F(j, 16), F(1, 16)]
        lower = min(bernstein(compose(q, sub)))
        assert lower > 0
        upper = max(map(abs, bernstein(compose(numer, sub))))
        max4 = max(max4, upper / lower**5)
    trunc = max4 / (180 * n**4)
    scale = 10**16
    accum = 0
    for i in range(n + 1):
        x = F(i, n)
        w = 1 if i in (0, n) else 4 if i % 2 else 2
        accum += w * ((scale * value(p, x) / value(q, x)) // 1)
    low = F(accum, 3 * n * scale)
    return low - trunc, low + F(1, scale) + trunc


def slope_band(c, dc):
    """Exact polynomial differentiation using the exact coefficient slopes.

    Before division by q[0], each signed minor has degree <=3 in tau for
    c + tau*dc. The unnormalized numerator has degree <=4. Therefore a
    five-point derivative on this polynomial is exact, with step one.
    """
    p, q = curvature(c, normalize=False)

    def sample(t):
        a, b = curvature([x + t * y for x, y in zip(c, dc)], normalize=False)
        return a + b

    d = [(a - 8 * b + 8 * c0 - d) / 12 for a, b, c0, d in zip(*(sample(t) for t in (-2, -1, 1, 2)))]
    dp, dq = d[:4], d[4:]
    # Now integrate the exact quotient-rule derivative times 2*s^2.
    numer = add(mul(dp, q), [-v for v in mul(p, dq)])
    p0 = mul([0, 0, 2], compose(numer, [1, 0, -1]))
    q0 = compose(mul(q, q), [1, 0, -1])
    low, high = simpson(p0, q0, 512)
    return 2 * dc[0] - high, 2 * dc[0] - low


def weak_coupling(c, n=16):
    p, q = curvature(c)
    # s -> R(1-s*s) is decreasing on [0,1].
    num = diff_ratio(p, q)
    for poly in (p, q, num):
        assert min(bernstein(poly)) > 0

    def fn(i):
        v = 1 - F(i * i, n * n)
        return value(p, v) / value(q, v)

    # Round every term downward, avoiding huge denominators.
    scale = 10**16
    right = F(2 * sum((fn(i) * scale) // 1 for i in range(1, n + 1)), n * scale)
    upper = (2 * c[0] - right) / 8
    assert upper < 0
    return right, upper


def estimator_intervals(u, c, dc, estimate):
    """Enclose E, m_s, and (if available) D using independent signed minors."""
    assert len(c) == 8
    p, q = curvature(c)
    p = mul([2], compose(p, [1, 0, -1]))
    q = compose(q, [1, 0, -1])
    ml, mh = simpson(p, q)
    el, eh = simpson([0, 0] + p, q)
    m = ((2 * c[0] - mh) / 8, (2 * c[0] - ml) / 8)
    e = (-4 + 2 * c[0] - eh, -4 + 2 * c[0] - el)
    d = slope_band(c, dc) if dc is not None else None
    for point, band in zip(estimate, (e, d, m), strict=True):
        if band is None:
            assert point is None
        else:
            assert band[0] <= F(str(point)) <= band[1]
    return (u, *outward(e, 11), *outward(m, 11), *(outward(d, 9) if d is not None else ("", "")))


def sign_certificate(u, c):
    """The 16-panel right sum alone suffices to prove a negative eighth-order estimate."""
    right, upper = weak_coupling(c)
    assert right > (F("3.1613") if u == 0 else F("3.0705"))
    return u, 2 * c[0], outward((right, right), 8)[0], outward((upper, upper), 8)[1]

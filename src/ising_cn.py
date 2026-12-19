"""Exact rational c_n(k) for the Pauli square-lattice transverse-field Ising model.

H = -k sum_<ij> Z_i Z_j - sqrt(1-x) sum Z_i - sqrt(x) sum X_i
e(k,x) = -2k - 1 + sum_{n>=1} c_n(k) x**n.  k = J/Gamma.

Python 3.10+ with no packages. The first eight functions are stored explicitly.
Use c(n,k), expression(n) or derive(N,k). The last option constructs the rational
numbers from finite connected clusters, independent of the stored formulas.

    python ising_cn.py 1/3
    python ising_cn.py --formula 3
    python ising_cn.py --derive 5 1/3

In Python, for example:
    from ising_cn import c, derive
    from fractions import Fraction
    print(c(3, Fraction(1, 3)))     # 13681/326536
    print(derive(3, "1/3"))         # [c_1, c_2, c_3]

Use strings or Fraction for rational arguments. Symbolic arguments using
ordinary Python arithmetic operators are supported by c(n, k).
The linked-cluster method costs exponentially more at high orders.
"""

import argparse
import csv
import os
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import pairwise
from math import comb, isqrt, lcm, prod
from pathlib import Path

DATA = Path(os.environ.get("ISING_INPUTS", Path(__file__).resolve().parent / "data" / "ising"))

# Closed rational functions through order eight
# ──────────────────────────────────────────────
# Each row gives d, ((a,b,p),...), (P_0,P_1,...), in ascending order.
# c_n(k) = k**n * sum_i P_i k**i / [d * prod (a+b*k)**p].
# fmt: off
FORMULAS = {
    1: (1, ((1, 4, 1),), (2,)),
    2: (2, ((1, 4, 3), (1, 3, 1)), (15, 52, 48)),
    3: (2, ((1, 4, 5), (1, 3, 2), (3, 8, 1)), (327, 2930, 10664, 20512, 21120, 9216)),
    4: (
        32,
        ((1, 4, 7), (1, 3, 3), (3, 8, 2), (1, 2, 1), (2, 5, 1)),
        (
            293778,
            5491243,
            46287746,
            233752784,
            790174624,
            1881623424,
            3208544768,
            3868915712,
            3149291520,
            1557135360,
            353894400,
        ),
    ),
    5: (
        32,
        ((1, 4, 9), (1, 3, 4), (3, 8, 3), (3, 10, 1), (1, 2, 3), (2, 5, 2), (5, 12, 1)),
        (
            283636800,
            10218431280,
            173504222299,
            1848549362133,
            13879661000198,
            78182311423832,
            343247083022832,
            1203779553704656,
            3425480025812320,
            7980002940042624,
            15268277342044160,
            23941458112036864,
            30529324594626560,
            31207674779533312,
            24987664493051904,
            15106302063673344,
            6486572924928000,
            1763651144908800,
            228304355328000,
        ),
    ),
    6: (
        1536,
        (
            (1, 4, 11),
            (1, 3, 5),
            (3, 8, 4),
            (3, 10, 2),
            (1, 2, 5),
            (2, 5, 3),
            (2, 7, 1),
            (5, 12, 2),
            (3, 5, 1),
            (3, 7, 1),
        ),
        (
            257820889204800,
            15672529449951840,
            458893593685155348,
            8623150930119236040,
            116905670742590060355,
            1218756765949368950736,
            10169122099731327374187,
            69787588551113944385466,
            401710754062901467751036,
            1967951471892206097664664,
            8295943886543699970494576,
            30345801348094845970572960,
            96923377104196051278451264,
            271522747440036671843173760,
            669130780369356485827655680,
            1452803839045873947155677184,
            2779527042170875382452832256,
            4680541097907064338327060480,
            6919440928055592584744435712,
            8943919222201418593142833152,
            10049617635034876405641904128,
            9739063381516022300270395392,
            8055013621721290154472112128,
            5606518237503748098622488576,
            3221819822407326049731870720,
            1488158959768086790117785600,
            531065512191436032835584000,
            137423961094599758315520000,
            22945328512436168294400000,
            1855774691935911936000000,
        ),
    ),
    7: (
        161280,
        (
            (1, 4, 13),
            (1, 3, 6),
            (3, 8, 5),
            (3, 10, 3),
            (1, 2, 7),
            (2, 5, 4),
            (2, 7, 2),
            (5, 12, 3),
            (5, 14, 1),
            (5, 16, 1),
            (5, 18, 1),
            (3, 5, 2),
            (3, 7, 2),
            (7, 12, 1),
            (7, 16, 1),
        ),
        (
            3331159682153367330000000,
            330139643043261221698500000,
            15966596190660037694181900000,
            502253841075021697386367125000,
            11556477794517581884309773754500,
            207389712748163344732066651904700,
            3022546382819381807948790445324635,
            36783106635693134357438047872273324,
            381411428850746569831590043983749214,
            3421891763250153436121753608920886752,
            26882508013274956364781798912794251191,
            186709301508766328469975099447037030668,
            1155423368664826967928793859071208588508,
            6411888688359460655791395704100154110204,
            32078937121413456562044780629707436367592,
            145338334682387558176677087027098654344080,
            598528993481571297627646781149035773551520,
            2247408339297547077698720503218101359458176,
            7714014246871122775245357746450004943046016,
            24253743421105679033292809013665007738695680,
            69965243754845321247074505657469840853328384,
            185403175278527083415221338514851173340444672,
            451688932899313086062082344564016005125158912,
            1012142911359338588778165207805710148495691776,
            2086203621304241058411056207632426935411621888,
            3954182125242606545008478379870840896423444480,
            6887354503165281940846937041175973547544576000,
            11012536203063266719180203273914993793946091520,
            16140925204478159753758602855053765857603747840,
            21644768419727104239707358228826950748568813568,
            26492899113006724591078473847470471873822720000,
            29511539910232129966768632906723855872368312320,
            29812868676252860793147986341908944805974507520,
            27196357749422662741482026909397773971693240320,
            22288202429937152600491731113533549686250536960,
            16307438478043404443838204760614747105090600960,
            10571411134754404579829252600237044693016248320,
            6014883173564716181451050042490885398908108800,
            2968464611947730369970759544869591919362048000,
            1251557891994153747816212677283828874608640000,
            441834209024894292395024842548458815488000000,
            127039888326558269327576742304105365504000000,
            28573984804473511538242669482218618880000000,
            4715403740993916564037670873648332800000000,
            507713390793388205832105048932352000000000,
            26761441251633338465496135106560000000000,
        ),
    ),
    8: (
        1083801600,
        (
            (1, 4, 15),
            (1, 3, 7),
            (3, 8, 6),
            (3, 10, 4),
            (1, 2, 9),
            (2, 5, 5),
            (2, 7, 3),
            (5, 12, 4),
            (5, 14, 2),
            (5, 16, 2),
            (5, 18, 2),
            (3, 5, 3),
            (3, 7, 3),
            (7, 12, 2),
            (7, 16, 2),
            (2, 3, 1),
            (4, 7, 1),
            (4, 9, 1),
        ),
        (
            92036159078954292983933712000000000000,
            13151645025731847129409575837120000000000,
            923695995486203252350532488987812000000000,
            42507135044618259275346607050374031600000000,
            1441609116846845145366343762091315062890000000,
            38426453503040776327623973897048582885287000000,
            838403709624193754772986274948492891039957300000,
            15397972208386987914122660911888699245032867310000,
            242955961385332842098115923346468591019844432223000,
            3344986709066232102289887164182990155260935020812100,
            40678677725512528699916286390436975697376656436115470,
            441280940858838232123074440724018249535508140272979989,
            4304735336870745053659525018481776872514023833918833230,
            38017801785980196711075394125271969451509618333554472989,
            305710632816699266872521722794326318698730622792833238542,
            2249213586852817257290442964327937717708097577847484807087,
            15204399670478989135544716971032959903767800271576854878026,
            94778045016056021591369200146876283322553132895794311905251,
            546545877254702519391043641613034540669357602521530508769076,
            2923721826240420694172079699849527626593582500160424197875192,
            14544533338558705923032146491383352103055301587514965134077680,
            67430166119592122387001198331176247956556715642470608849905488,
            291892889453410908634013764764053381090641702709812664236712688,
            1181766616324691273241787915484842648905807171325196046704538048,
            4481388498208082896172438877184435524460496592461714521289990400,
            15937400502827100709363835925215382225825149075799692668670488576,
            53213481095947568945232724550490142070198530799596758930620620288,
            166966558659012858604551434714307746970148627797657097358103605248,
            492695391755816737359978905307055973399565513374213440975594323968,
            1368178258489692322263284484701092891976103582494286340723990163456,
            3577132987989966796537240749443851890081743490867557027601131663360,
            8808657737334063266325988386862936536112993290610823760876062195712,
            20434455749360779755790914465344804108165543599617613094143842975744,
            44661661467091072286452550908272192040660808916013819687440281567232,
            91962055503996671980817321928811350619851672175575537571745731969024,
            178365850178176034068734260878583575019448234250855115118458342735872,
            325772484960486182290884778169018472857907205856551871611045136039936,
            560053114603146393338187360505603939833763638165985447556676348542976,
            905751319806695279398426190053324479039834775016206305331949869203456,
            1377033302255258267918640818391551684009849909835279913633373646487552,
            1966351424056168004972460750622690845820171658235629771596160764477440,
            2634603079472189413900973170025322569926313533376996404981834853646336,
            3308172525114691377599693690713511987968820406358861368801257783820288,
            3887589391973614108592557934405865483577203429020372837252224574816256,
            4268772569255723205472444784974722004815712318657496924140134501187584,
            4371875596486289517854499249291417562895272245095907357555224205066240,
            4167490833771494712492950040878486344513201525566310797302720102400000,
            3688894125750323835990729207412313431669273500783145441655580839116800,
            3023836638781966650140061150368518533024497767155509750077635271065600,
            2288315761417374082750769084247562253495623358141218300321758550425600,
            1593023012829434557246743986072433898801727431117699803573572232806400,
            1015986617493986495512488225106790230048411372819075640187313717248000,
            590788200782894543848959507765507064374630280785723197218481818828800,
            311465340283646694031637240648858444473510839098540761271488217088000,
            147884764551187891499924349357710230237796703324245686959451668480000,
            62732399905384680686034480064207608896910219408855466343871283200000,
            23543372857546522437196691159410398583654869141360083422150656000000,
            7722762374889735318280716900985405998565465606658854968360960000000,
            2180089112524336610662856128807773673706188282685352522547200000000,
            518948746304816929597312627686841900053183281533141647360000000000,
            101295728033974236838562901846247056187813826791766753280000000000,
            15568410489783086938796914919586855545444690907522662400000000000,
            1766650854545405437091509958831409337644814052622336000000000000,
            131598350170925381933691662009889828416973176832000000000000000,
            4827188390549227983593929960188098509618230067200000000000000,
        ),
    ),
}


# fmt: on


def c(n, k):
    """Closed rational evaluation for 1 <= n <= 8, including symbolic k."""
    if n not in FORMULAS:
        raise ValueError("Use derive(n, k)[-1] to compute orders beyond the table")
    if isinstance(k, (str, int)):
        k = F(k)
    d, poles, poly = FORMULAS[n]
    p = 0
    for a in reversed(poly):
        p = p * k + a
    return k**n * p / (d * prod((a + b * k) ** m for a, b, m in poles))


def expression(n):
    """A plain-text formula in k. All products and powers are explicit."""
    d, poles, poly = FORMULAS[n]
    terms = [str(poly[0])] + [f"{a}*k**{i}" for i, a in enumerate(poly[1:], 1)]
    den = " * ".join(f"({a}+{b}*k)**{m}" for a, b, m in poles)
    return f"k**{n} * (" + " + ".join(terms) + f") / ({d} * {den})"


def a(j):
    """Coefficient of x^j in 1-sqrt(1-x)."""
    return F(comb(2 * j, j), 4**j * (2 * j - 1))


# Pinned connected clusters, with all external spins held up
# ───────────────────────────────────────────────────────────


def shifts(p):
    x, y = p
    return ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1))


def anchor(P):
    xmin = min(x for x, _ in P)
    ymin = min(y for _, y in P)
    return tuple(sorted((x - xmin, y - ymin) for x, y in P))


@lru_cache(maxsize=30000)
def symmetries(P):
    images = set()
    for a1 in (-1, 1):
        for a2 in (-1, 1):
            for swap in (False, True):
                pts = [(a1 * y, a2 * x) if swap else (a1 * x, a2 * y) for x, y in P]
                images.add(anchor(pts))
    return min(images), len(images)


def clusters(top):
    # Free polyominoes, including all distinct embedded orientations per site
    # via the integer multiplicity stored by symmetries.
    shapes = {((0, 0),)}
    for size in range(1, top + 1):
        yield from sorted(shapes)
        if size < top:
            shapes = {
                symmetries(anchor(P + (v,)))[0]
                for P in shapes
                for p in P
                for v in shifts(p)
                if v not in P
            }


def subsets(P):
    # Each bit mask is a distinct embedded subset. Empty and full excluded.
    m = len(P)
    adj = [sum(1 << j for j, x in enumerate(P) if x in shifts(p)) for p in P]
    for b in range(1, (1 << m) - 1):
        used = todo = b & -b
        while todo:
            t = todo & -todo
            new = adj[t.bit_length() - 1] & b & ~used
            used |= new
            todo = (todo ^ t) | new
        if used == b:
            S = tuple(x for j, x in enumerate(P) if (b >> j) & 1)
            yield symmetries(anchor(S))[0]


def active(P, N, k):
    # Spins in P can flip. Spins outside stay up. Subtract the all-up
    # diagonal energy, so the resulting series is additive on components.
    s = len(P)
    states = 1 << s
    single = [1 << i for i in range(s)]
    adj = [sum(b for b, x in zip(single, P) if x in shifts(p)) for p in P]
    size = [b.bit_count() for b in range(states)]
    edges = [0] * states
    for b in range(1, states):
        v = b & -b
        edges[b] = edges[b ^ v] + 4 - 2 * (b & adj[v.bit_length() - 1]).bit_count()
    # v[S,l] = d**l times the wavefunction coefficient of q^l, q=sqrt(x).
    # d is even and d / gap(S) is an integer for every nonempty S.
    gap = [2 * (k.denominator * r + k.numerator * t) for r, t in zip(size, edges)]
    d = lcm(2, *gap[1:])
    scale = [0] + [d * k.denominator // g for g in gap[1:]]
    neighbours = [tuple(b ^ v for v in single) for b in range(states)]
    masks = [[b for b in range(1, states) if size[b] == j] for j in range(s + 1)]
    A = [0] + [
        comb(2 * j, j) // (2 * (2 * j - 1)) * (d // 2) ** (2 * j - 1) for j in range(1, N + 1)
    ]
    v = [[0] * states for _ in range(2 * N)]
    v[0][0] = 1
    B = [0] * (N + 1)
    for ell in range(1, 2 * N):
        for r in range(1 + int(ell % 2 == 0), min(s, ell, 2 * N - ell) + 1, 2):
            # ell-2*j must be at least r.
            corrections = [
                (v[ell - 2 * j], 2 * r * A[j] - B[j]) for j in range(1, (ell - r) // 2 + 1)
            ]
            prev = v[ell - 1]
            for b in masks[r]:
                v[ell][b] = scale[b] * (
                    sum(prev[t] for t in neighbours[b])
                    + sum(row[b] * coeff for row, coeff in corrections)
                )
        if ell % 2:
            B[(ell + 1) // 2] = sum(v[ell][bit] for bit in single)
    return [F(-B[j], d ** (2 * j - 1)) for j in range(1, N + 1)]


def derive(N, k):
    """All c_1 through c_N as exact fractions. Slow beyond N=8."""
    k = F(k)
    if k < 0 or N < 1:
        raise ValueError("Use k>=0 and a positive order")
    result = [a(j) for j in range(1, N + 1)]
    W = {}
    for P in clusters(N):
        w = active(P, N, k)
        for S, count in Counter(subsets(P)).items():
            for j in range(len(S) - 1, N):
                w[j] -= count * W[S][j]
        assert all(z == 0 for z in w[: len(P) - 1])
        W[P] = w
        mult = symmetries(P)[1]
        for j in range(len(P) - 1, N):
            result[j] += mult * w[j]
    return result


# Reconstruction by rational interpolation (Ising S1)
# ────────────────────────────────────────────────────


def possible(n):
    """Distinct perimeter/area ratios, using the smallest admissible area."""
    poles = {}
    for s in range(1, n + 1):
        for b in range(1 + isqrt(4 * s - 1), 2 * s + 1):
            poles.setdefault(F(2 * b, s), 2 * (n - s) + 1)
    return poles


def denominator(poles, k):
    return prod((r.denominator + r.numerator * k) ** m for r, m in poles.items())


def newton(values):
    """Forward differences on 0,...,d and binomial polynomials in ascending order."""
    p = [F(0)] * len(values)
    basis = [F(1)]
    for j in range(len(values)):
        for i, coefficient in enumerate(basis):
            p[i] += coefficient * values[0]
        values = [b - a for a, b in pairwise(values)]
        basis = [(b - j * a) / (j + 1) for a, b in zip(basis + [F(0)], [F(0)] + basis)]
    return p


def divide_factor(p, a, b):
    """Return p(k)/(a+bk) if polynomial."""
    q = [p[-1] / b]
    for coeff in p[-2:0:-1]:
        q.append((coeff - a * q[-1]) / b)
    return q[::-1] if p[0] == a * q[-1] else None


def recover(n, samples):
    poles = possible(n)
    degree = sum(poles.values())
    p = newton([samples[k][n] * denominator(poles, k) for k in range(degree + 1)])
    reduced = []
    for r, exponent in poles.items():
        a, b = r.denominator, r.numerator
        while exponent > 0:
            q = divide_factor(p, a, b)
            if q is None:
                break
            p = q
            exponent -= 1
        if exponent:
            reduced.append((a, b, exponent))
    assert not any(p[:n])
    return degree, tuple(reduced), p[n:]


def interpolate(out):
    with (DATA / "interpolation.csv").open() as f:
        samples = list(csv.reader(f))[1:]
    samples = [list(map(F, row)) for row in samples]
    assert all(row[0] == i for i, row in enumerate(samples))
    rows = []
    for n in range(1, 9):
        degree, poles, numerator = recover(n, samples)
        d, known, poly = FORMULAS[n]
        assert poles == known and numerator == [F(v, d) for v in poly]
        rows.append(
            [
                n,
                degree,
                degree + 1,
                sum(m for a, b, m in poles),
                " ".join(f"{a},{b},{m}" for a, b, m in poles),
                " ".join(map(str, numerator)),
            ]
        )
    out.mkdir(parents=True, exist_ok=True)
    with (out / "rational.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "n",
                "degree_bound",
                "samples",
                "reduced_degree",
                "factors_a_b_power",
                "numerator_after_k_to_n_ascending",
            ]
        )
        w.writerows(rows)
    print(f"Recovered all eight rational functions from {len(samples)} nodes.")


# Independent expansion on open rectangles (Ising S3)
# ────────────────────────────────────────────────────


def lattice(a, b):
    n = a * b
    e = [
        (i, j) for j in range(n) for i in range(j) if abs(i % a - j % a) + abs(i // a - j // a) == 1
    ]
    singles = [(1 << i, [j if i == k else k for j, k in e if i == j or i == k]) for i in range(n)]
    return n, e, singles


def box(a, b, N):
    n, e, singles = lattice(a, b)
    pairs = [1 << i | 1 << j for i, j in e]
    changes = pairs + [s for s, _ in singles]
    states = [0]
    d = {0: 0}
    front = [0]
    for k in range(1, N // 2 + 1):
        new = []
        for s in front:
            for w in changes:
                v = s ^ w
                if v not in d:
                    d[v] = k
                    new.append(v)
        states.extend(new)
        front = new
    m = len(states)
    index = {s: i for i, s in enumerate(states)}
    gap = [2 * s.bit_count() for s in states]
    depth = [d[s] for s in states]
    scale = 2 * lcm(*range(1, N + 1))
    zz = []
    flip = []
    bond = []
    for s in states:
        u = [1 - 2 * ((s >> i) & 1) for i in range(n)]
        zz.append(sum(u[i] * u[j] for i, j in e))
        flip.append([(index[s ^ w], sum(u[j] for j in nbr)) for w, nbr in singles if s ^ w in d])
        bond.append([index[s ^ w] for w in pairs if s ^ w in d])
    results = []
    for y in range(N + 1):
        # p^2=1/(1+y^2), pq=y/(1+y^2), q^2=y^2/(1+y^2).
        # Use k=scale*(1+y^2)*z. The denominators 2*number_of_flips divide scale.
        E = [-n]
        psi = [[1] + [0] * (m - 1)]
        for k in range(1, N + 1):
            prev = psi[-1]
            limit = min(k, N - k)
            v = [0] * m
            for i in range(m):
                if depth[i] > limit:
                    break
                rhs = scale * (
                    zz[i] * prev[i]
                    + y * sum(w * prev[j] for j, w in flip[i])
                    + y * y * sum(prev[j] for j in bond[i])
                )
                if i == 0:
                    E.append(-rhs)
                else:
                    rhs += sum(E[j] * psi[k - j][i] for j in range(1, k))
                    v[i], r = divmod(rhs, gap[i])
                    assert not r
            psi.append(v)
        results.append([F(z, (scale * (1 + y * y)) ** k) for k, z in enumerate(E)])
    return results


def polynomials(N):
    vals = [[F(0)] * (N + 1) for _ in range(N + 1)]
    for a in range(1, (N + 2) // 2 + 1):
        for b in range(a, N + 3 - a):
            r = N + 2 - a - b
            if r > 3:
                continue
            w = (-1) ** r * comb(3, r) * (1 if a == b else 2)
            for j, row in enumerate(box(a, b, N)):
                for k, z in enumerate(row):
                    vals[k][j] += w * z
    xs = [F(y * y, 1 + y * y) for y in range(N + 1)]
    polys = []
    for k, row in enumerate(vals):
        # Interpolate [k^j]F(x). Degree <= j follows by counting the 2j rotated Pauli factors.
        out = [F(0)] * (k + 1)
        for i, x in enumerate(xs[: k + 1]):
            p = [row[i]]
            for j, t in enumerate(xs[: k + 1]):
                if j == i:
                    continue
                p = [(u - t * v) / (x - t) for u, v in zip([0] + p, p + [0])]
            out = [u + v for u, v in zip(out, p)]
        for x, y in zip(xs, row):
            assert sum(v * x**i for i, v in enumerate(out)) == y
        polys.append(out)
    return polys


def rotated_check(N=8):
    with (DATA / "high_2d_exact.csv").open() as f:
        ref = [list(map(F, row)) for row in csv.reader(f)]
    assert N < len(ref)
    p = polynomials(N)
    assert p[0] == [-1] and p[1] == [-2, 2]
    for k, row in enumerate(p):
        e = sum(row)
        chi = (k - 1) * e + 2 * sum(j * v for j, v in enumerate(row))
        assert [k, e, chi] == ref[k], (k, e, chi, ref[k])
    return p


def independent_checks(out):
    """Run both finite-cluster tests through order eight, independently of the solver."""
    k = F(1, 3)
    values = derive(8, k)
    assert values == [c(n, k) for n in range(1, 9)]
    with (out / "pinned.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["n", "k", "c_n"])
        w.writerows((n, k, y) for n, y in enumerate(values, 1))
    p = rotated_check(8)
    with (out / "rotation.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["k_order", "coefficients_ascending_in_x"])
        w.writerows((j, " ".join(map(str, v))) for j, v in enumerate(p))
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("k", nargs="?", default="1/3", help="Non-negative ratio J/Gamma")
    op = ap.add_mutually_exclusive_group()
    op.add_argument(
        "--formula", type=int, choices=sorted(FORMULAS), help="Print the formula for this order"
    )
    op.add_argument("--derive", type=int, metavar="N", help="Compute from scratch up to order N")
    args = ap.parse_args()
    if args.formula is not None:
        print(expression(args.formula))
    else:
        k = F(args.k)
        if k < 0:
            ap.error("Use k >= 0")
        values = (
            derive(args.derive, k)
            if args.derive is not None
            else [c(n, k) for n in sorted(FORMULAS)]
        )
        for n, y in enumerate(values, 1):
            if args.derive and n in FORMULAS:
                assert y == c(n, k)
            print(n, y, float(y))

// Infinite square lattice. Connected amplitudes exp(C)|ref> in nilpotent variables.
// Compile with -DUSE_GMP for exact rational arithmetic (libgmpxx, libgmp).
// The standard build uses long double. A reference implementation, single threaded.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#ifdef USE_GMP
#include <gmpxx.h>
using Number = mpq_class;
using Exchange = int;
#else
using Number = long double;
using Exchange = long double;
#endif
using namespace std;
#ifdef ANGLE_SERIES
// Strong-field coefficients inside the auxiliary-field expansion. Gamma=A=1.
// In this mode J=k is formal: the diagonal exchange term shifts the
// power of k by one, and ordinary excitation denominators are affine in k.
struct Scalar {
    static constexpr int top = ANGLE_SERIES;
    array<Number, top + 1> c{};
    Scalar() = default;
    Scalar(int x) { c[0] = x; }
    Scalar(int x, int y) {
        c[0] = x;
        c[1] = y;
    }
    bool operator==(int x) const {
        if (c[0] != x)
            return false;
        for (int i = 1; i <= top; i++)
            if (c[i] != 0)
                return false;
        return true;
    }
    Scalar &operator+=(const Scalar &u) {
        for (int i = 0; i <= top; i++)
            if (u.c[i] != 0)
                c[i] += u.c[i];
        return *this;
    }
    Scalar &operator-=(const Scalar &u) {
        for (int i = 0; i <= top; i++)
            if (u.c[i] != 0)
                c[i] -= u.c[i];
        return *this;
    }
    Scalar &operator*=(int x) {
        for (int i = 0; i <= top; i++)
            if (c[i] != 0)
                c[i] *= x;
        return *this;
    }
    void add_product(const Scalar &u, const Scalar &v, int factor, int shift) {
        for (int i = 0; i + shift <= top; i++) {
            if (u.c[i] == 0)
                continue;
            for (int j = 0; i + j + shift <= top; j++) {
                if (v.c[j] == 0)
                    continue;
                c[i + j + shift] += factor * u.c[i] * v.c[j];
            }
        }
    }
    friend Scalar operator-(Scalar a) { return a *= -1; }
    friend Scalar operator*(int x, Scalar v) {
        v *= x;
        return v;
    }
    friend Scalar operator*(Scalar v, int x) {
        v *= x;
        return v;
    }
    friend Scalar operator*(const Scalar &a, const Scalar &b) {
        Scalar v;
        v.add_product(a, b, 1, 0);
        return v;
    }
    Scalar &operator/=(const Scalar &v) {
        for (int i = 0; i <= top; i++) {
            if (i)
                c[i] -= v.c[1] * c[i - 1];
            if (c[i] != 0)
                c[i] /= v.c[0];
        }
        return *this;
    }
    friend Scalar operator/(Scalar v, int x) {
        for (auto &t : v.c)
            if (t != 0)
                t /= x;
        return v;
    }
};
#elif defined(WEAK_FIELD)
// Compute energy, magnetization and longitudinal susceptibility of the
// plus phase in one pass. Number represents [h^j] at fixed J=1, A=0.
struct Scalar {
    Number a = 0, b = 0, c = 0;
    Scalar() = default;
    Scalar(int x) : a(x) {}
    Scalar(Number x) : a(x) {}
    Scalar(Number x, Number y, Number z) : a(x), b(y), c(z) {}
    Scalar &operator+=(const Scalar &v) {
        a += v.a;
        b += v.b;
        c += v.c;
        return *this;
    }
    Scalar &operator-=(const Scalar &v) {
        a -= v.a;
        b -= v.b;
        c -= v.c;
        return *this;
    }
    friend Scalar operator-(const Scalar &v) { return Scalar(-v.a, -v.b, -v.c); }
    friend Scalar operator-(Scalar u, const Scalar &v) { return u -= v; }
    friend Scalar operator*(const Scalar &u, const Scalar &v) {
        return Scalar(u.a * v.a, u.b * v.a + u.a * v.b, u.a * v.c + u.b * v.b + u.c * v.a);
    }
    friend Scalar operator/(const Scalar &u, const Scalar &v) {
        Scalar z;
        z.a = u.a / v.a;
        z.b = (u.b - z.a * v.b) / v.a;
        z.c = (u.c - z.b * v.b - z.a * v.c) / v.a;
        return z;
    }
    Scalar &operator*=(const Scalar &v) { return *this = *this * v; }
    Scalar &operator/=(const Scalar &v) { return *this = *this / v; }
    bool operator==(int x) const { return a == x && b == 0 && c == 0; }
};
#else
using Scalar = Number;
#endif
constexpr int STRIDE = 64, CAP = 24, STEP = 2 * STRIDE;
struct Key {
    array<int16_t, CAP> a{};
    int n = 0;
    bool operator==(const Key &o) const {
        return n == o.n && equal(a.begin(), a.begin() + n, o.a.begin());
    }
    void add(int x) {
        if (n >= CAP)
            throw std::length_error("support too large");
        a[n++] = int16_t(x);
    }
    void shift(int x) {
        for (int i = 0; i < n; i++)
            a[i] += x;
    }
    void normalize() {
        if (n)
            shift(-(a[0] & ~1));
    }
};
struct Hash {
    size_t operator()(const Key &s) const {
        uint64_t v = s.n;
        for (int i = 0; i < s.n; i++)
            v = (v ^ uint16_t(s.a[i])) * 0x100000001b3ULL;
        return v ^ (v >> 31);
    }
};
struct Term {
    Key S;
    Scalar v;
};
using Vec = vector<Term>;
using Dict = unordered_map<Key, Scalar, Hash>;
static bool hub;
static int N, A, g, dim;
static Exchange J;
static vector<int> bonds;
static long long products = 0, kept = 0;
// Coordinates are in a centred x chart; all intermediate spans are below STRIDE/2.
inline int Y(int v) {
    return (v + 32 * STEP + STRIDE) / STEP - 32;
}
inline int X(int v) {
    return ((v & ~1) - Y(v) * STEP) / 2;
}
inline int parity(int v) {
    return (Y(v) + X(v) + (v & 1)) & 1;
}
inline bool shape_ok(const Key &s, int left) {
    if (!s.n || s.n > (hub ? 2 : 1) * left)
        return false;
    int xmin = 0, xmax = 0;
    for (int i = 1; i < s.n; ++i) {
        int x = X(s.a[i]);
        xmin = min(xmin, x);
        xmax = max(xmax, x);
    }
    if (xmax - xmin + Y(s.a[s.n - 1]) > N - (hub ? 0 : 1))
        return false;
    if (!hub || s.n <= 2) {
        if (hub)
            return abs(X(s.a[1])) + Y(s.a[1]) <= left;
        return true;
    }
    // A return path must transport the imbalance of each spin across every cut.
    int cost = 0;
    for (int spin = 0; spin < 2; ++spin) {
        int h[CAP], p[CAP], hn = 0, pn = 0;
        for (int i = 0; i < s.n; i++)
            if (parity(s.a[i]) == spin) {
                int v = s.a[i];
                if (v & 1)
                    p[pn++] = v;
                else
                    h[hn++] = v;
            }
        if (hn != pn)
            throw logic_error("spin imbalance");
        for (int i = 0; i < hn; i++) {
            cost += abs(Y(h[i]) - Y(p[i]));
            h[i] = X(h[i]);
            p[i] = X(p[i]);
        }
        sort(h, h + hn);
        sort(p, p + hn);
        for (int i = 0; i < hn; i++)
            cost += abs(h[i] - p[i]);
    }
    return cost <= left;
}
static Scalar gap2(const Key &s) {
    int e = 0;
    for (int i = 0; i < s.n; i++)
        for (int j = i + 1; j < s.n; j++) {
            int d = s.a[j] - s.a[i];
            if (hub)
                e += (s.a[i] % 2 == 0 && d == 1);
            else
                e += (d == 2 || (dim == 2 && d == STEP));
        }
#ifdef ANGLE_SERIES
    return Scalar(4 * A * s.n, 8 * (dim * s.n - e));
#elif defined(WEAK_FIELD)
    return Scalar(8 * dim * s.n - 8 * e, 4 * s.n, 0);
#else
    return hub ? (2 * A + J) * s.n - 2 * J * e : (4 * A + 8 * dim * J) * s.n - 8 * J * e;
#endif
}
// Work on orbits of the point group. Coefficients stored in C are the
// amplitude of the representative TIMES its orbit size, with fermion sign.
// Equivariant linear maps work directly on these sums. For a bilinear map,
// expand just the smaller-order operand over distinct orientations.
inline int image_of(const Key &u, int group, Key &v) {
    int inv = 0;
    for (int i = 0; i < u.n; i++) {
        int b = u.a[i], x = X(b), y = Y(b);
        if (group & 4)
            swap(x, y);
        if (group & 1)
            x = -x;
        if (group & 2)
            y = -y;
        int a = STEP * y + 2 * x + (b & 1);
        int j = i;
        while (j && v.a[j - 1] > a) {
            v.a[j] = v.a[j - 1];
            --j;
        }
        inv += i - j;
        v.a[j] = a;
    }
    v.n = u.n;
    v.normalize();
    return hub && (inv & 1) ? -1 : 1;
}
inline int canonical(Key &s) {
    if (s.n <= 1)
        return 1;
    int sign = 1;
    Key best = s;
    for (int g = 1; g < (dim == 2 ? 8 : 2); g++) {
        Key t;
        int phase = image_of(s, g, t);
        int j = 0;
        while (j < s.n && t.a[j] == best.a[j])
            ++j;
        if (j == s.n) {
            if (phase != sign)
                return 0;
        } else if (t.a[j] < best.a[j]) {
            best = t;
            sign = phase;
        }
    }
    s = best;
    return sign;
}
inline void add_canonical(Dict &acc, Key s, int factor, const Scalar &v) {
    int sign = canonical(s);
    if (sign == 1)
        acc[s] += factor * v;
    if (sign == -1)
        acc[s] -= factor * v;
}
struct Parts {
    vector<Vec> whole[2], diff[2]; // anchored number and derivative polynomials
    Parts() {
        for (int f = 0; f < 2; f++) {
            whole[f].resize(CAP + 1);
            diff[f].resize(CAP + 1);
        }
    }
};
static void anchor_one(Parts &out, const Term &t) {
    for (int i = 0; i < t.S.n; i++) {
        int f = t.S.a[i] & 1;
        Key s = t.S;
        s.shift(f - t.S.a[i]);
        out.whole[f][s.n].push_back({s, t.v});
        Key r;
        for (int j = 0; j < s.n; j++)
            if (j != i)
                r.add(s.a[j]);
        out.diff[f][r.n].push_back({r, hub && (i & 1) ? -t.v : t.v});
    }
}
static void anchor(Parts &out, const Vec &v, bool expand, int k) {
    // As the smaller operand it must leave room for another order >= k
    // with at least one more flip (one pair in the fermionic recursion).
    int limit = (hub ? 2 : 1) * (2 * N - k - (expand ? k + 1 : 2));
    for (auto &t : v) {
        if (t.S.n > limit)
            continue;
        if (!expand) {
            anchor_one(out, t);
            continue;
        }
        // Generate each distinct orientation only once.
        Key images[8];
        int signs[8], n = 0;
        for (int g = 0; g < (dim == 2 ? 8 : 2); g++) {
            Key u;
            int sign = image_of(t.S, g, u);
            int i = 0;
            while (i < n && !(u == images[i]))
                ++i;
            if (i == n) {
                images[n] = u;
                signs[n++] = sign;
            }
        }
        for (int i = 0; i < n; i++)
            anchor_one(out, Term{images[i], t.v * signs[i] / n});
    }
}
inline int wedge(const Key &u, const Key &v, int delta, Key &s) {
    int i = 0, j = 0, inv = 0;
    while (i < u.n && j < v.n) {
        int a = u.a[i], b = v.a[j] + delta;
        if (a == b)
            return 0;
        if (a < b) {
            s.add(a);
            ++i;
        } else {
            s.add(b);
            ++j;
            inv += u.n - i;
        }
    }
    while (i < u.n)
        s.add(u.a[i++]);
    while (j < v.n)
        s.add(v.a[j++] + delta);
    return hub && (inv & 1) ? -1 : 1;
}
static void multiply(Dict &acc, const vector<Vec> &U, const vector<Vec> &V, int delta, Exchange weight,
                     bool put_origin, int left) {
    int limit = min(CAP, left * (hub ? 2 : 1)) - int(put_origin);
    for (int i = 0; i <= limit; i++)
        if (!U[i].empty())
            for (int j = 0; j <= limit - i; j++)
                if (!V[j].empty()) {
                    products += 1LL * U[i].size() * V[j].size();
                    for (const auto &a : U[i])
                        for (const auto &b : V[j]) {
                            Key s;
                            int sign = wedge(a.S, b.S, delta, s);
                            if (!sign)
                                continue;
                            if (put_origin) {
                                int k = s.n++;
                                while (k && s.a[k - 1] > 0) {
                                    s.a[k] = s.a[k - 1];
                                    --k;
                                }
                                s.a[k] = 0;
                            }
                            s.normalize();
                            if (!shape_ok(s, left))
                                continue;
                            sign *= canonical(s);
                            if (sign) {
                                ++kept;
#ifdef ANGLE_SERIES
                                acc[s].add_product(a.v, b.v, int(sign * weight), !put_origin);
#else
                                acc[s] += (sign * weight) * a.v * b.v;
#endif
                            }
                        }
                }
}
static vector<Scalar> run() {
    vector<Vec> C(2 * N + 1);
    vector<Parts> B(2 * N + 1), R(N + 1);
    vector<Scalar> a(N + 1), E(N + 1);
    a[1] = Scalar(1) / 2;
    for (int k = 2; k <= N; k++)
        a[k] = a[k - 1] * (2 * k - 3) / (2 * k);
#ifdef ANGLE_SERIES
    E[0] = Scalar(-A, -dim);
#elif defined(WEAK_FIELD)
    E[0] = Scalar(-dim, -1, 0);
#else
    E[0] = -A - (hub ? Scalar(J) / 4 : Scalar(dim * J));
#endif
    for (int k = 1; k <= N; k++)
        E[k] = A * a[k];
    auto start = chrono::steady_clock::now();
    for (int k = 1; k <= 2 * N - 1; k++) {
        int left = 2 * N - k;
        Dict acc;
        if (k == 1) {
            if (hub) {
                for (int d : bonds) {
                    Key s;
                    s.add(min(0, d + 1));
                    s.add(max(0, d + 1));
                    s.normalize();
                    add_canonical(acc, s, (d > 0 ? -g : g), Scalar(1));
                }
            } else {
                Key s;
                s.add(0);
                acc[s] = g;
            }
        }
        // -A p M in the unperturbed diagonal. a_j=[x^j](1-p).
        if (A)
            for (int j = 1; 2 * j < k; j++)
                for (const auto &t : C[k - 2 * j]) {
                    if (shape_ok(t.S, left))
                        acc[t.S] += (hub ? A : 2 * A) * t.S.n * a[j] * t.v;
                }
        // Linear removal. The vacuum term is computed after normalizing C[k].
        for (const auto &t : C[k - 1]) {
            const Key &s = t.S;
            if (hub && s.n > 2) {
                for (int i = 0; i < s.n; i++)
                    if (!(s.a[i] & 1))
                        for (int j = 0; j < s.n; j++)
                            if (s.a[j] & 1) {
                                int d = abs(s.a[j] - 1 - s.a[i]);
                                if (d != 2 && !(dim == 2 && d == STEP))
                                    continue;
                                Key r;
                                for (int l = 0; l < s.n; l++)
                                    if (l != i && l != j)
                                        r.add(s.a[l]);
                                r.normalize();
                                if (shape_ok(r, left))
                                    add_canonical(acc, r, ((i + j - (i < j)) & 1 ? g : -g), t.v);
                            }
            } else if (!hub && s.n > 1) {
                for (int i = 0; i < s.n; i++) {
                    Key r;
                    for (int j = 0; j < s.n; j++)
                        if (j != i)
                            r.add(s.a[j]);
                    r.normalize();
                    if (shape_ok(r, left))
                        add_canonical(acc, r, g, t.v);
                }
            }
        }
        // Only the largest remaining grade can feed into the linear removal
        // alone. Once it was used, do not save it for subsequent convolutions.
        if (k > 1) {
            auto &last = C[k - 1];
            last.erase(
                remove_if(last.begin(), last.end(),
                          [&](const Term &t) { return t.S.n > (hub ? 2 : 1) * (2 * N - k - 1); }),
                last.end());
        }
        // On each ordered degree split, expand the smaller-order operand only.
        for (int l = 1; l < k; l++) {
            int r = k - l;
            if (J) {
                const Parts &L = l >= r ? B[l] : R[l];
                const Parts &D = l >= r ? R[r] : B[r];
                if (hub)
                    multiply(acc, L.whole[0], D.whole[1], 0, J, false, left);
                else
                    for (int d : bonds)
                        multiply(acc, L.whole[0], D.whole[0], d, 2 * J, false, left);
            }
            if (--r > 0) {
                const Parts &L = l >= r ? B[l] : R[l];
                const Parts &D = l >= r ? R[r] : B[r];
                if (hub)
                    for (int d : bonds)
                        multiply(acc, L.diff[0], D.diff[1], d, g, false, left);
                else
                    multiply(acc, L.diff[0], D.diff[0], 0, -g, true, left);
            }
        }
        C[k].reserve(acc.size());
        for (auto &it : acc) {
            const Key &s = it.first;
            if (it.second == 0)
                continue;
            it.second *= 2;
            it.second /= gap2(s);
            C[k].push_back({s, Scalar(0)});
            auto &v = C[k].back().v;
            swap(v, it.second);
            if (k % 2 == 1) {
                if (!hub && s.n == 1)
                    E[(k + 1) / 2] -= g * v;
                if (hub && s.n == 2) {
                    int d = (s.a[1] & ~1);
                    if (d == 2 || (dim == 2 && d == STEP))
                        E[(k + 1) / 2] += (s.a[0] == 0 ? g : -g) * v;
                }
            }
        }
        acc.clear();
        acc.rehash(0);
        if (k < 2 * N - 1)
            anchor(B[k], C[k], false, k);
        if (k < N)
            anchor(R[k], C[k], true, k);
        cerr << "order=" << k << " supports=" << C[k].size() << " products=" << products
             << " kept=" << kept
             << " seconds=" << chrono::duration<double>(chrono::steady_clock::now() - start).count()
             << "\n";
    }
    return E;
}
int main(int argc, char **argv) {
#ifdef ANGLE_SERIES
    if (argc != 2)
        return 1;
    hub = false;
    A = g = J = 1;
    dim = 2;
    N = stoi(argv[1]);
    if (N < 1 || N > CAP)
        return 1;
#elif defined(WEAK_FIELD)
    if (argc != 3) {
        cerr << "usage: weak N dimension\n";
        return 1;
    }
    hub = false;
    A = 0;
    J = g = 1;
    N = stoi(argv[1]);
    dim = stoi(argv[2]);
    if (N < 1 || N > CAP || (dim != 1 && dim != 2))
        return 1;
#else
    if (argc != 7) {
        cerr << "usage: bulk ising|hub N A J_or_U Gamma_or_t dimension\n";
        return 1;
    }
    hub = string(argv[1]) == "hub";
    if (!hub && string(argv[1]) != "ising")
        return 1;
    N = stoi(argv[2]);
    A = stoi(argv[3]);
    g = stoi(argv[5]);
    dim = stoi(argv[6]);
#ifdef USE_GMP
    J = stoi(argv[4]);
    if (to_string(J) != argv[4]) {
        cerr << "exact mode requires integer couplings\n";
        return 1;
    }
#else
    J = stold(argv[4]);
#endif
    if (N < 1 || N * (hub ? 2 : 1) > CAP || A <= 0 || g < 0 || J < 0 || (dim != 1 && dim != 2) ||
        A < (hub ? 2 * dim : 1) * g)
        return 1;
#endif
    bonds = {2, -2};
    if (dim == 2) {
        bonds.push_back(STEP);
        bonds.push_back(-STEP);
    }
    auto E = run();
    cout << setprecision(19);
#ifdef ANGLE_SERIES
    for (int j = 0; j <= ANGLE_SERIES; j++) {
        cout << j;
        for (int s = 0; s <= N; s++)
            cout << "," << E[s].c[j];
        cout << "\n";
    }
#elif defined(WEAK_FIELD)
    for (int k = 0; k <= N; k++)
        cout << k << "," << E[k].a << "," << -E[k].b << "," << -2 * E[k].c << "\n";
#else
    for (int k = 0; k <= N; k++)
        cout << k << "," << E[k] << "\n";
#endif
}

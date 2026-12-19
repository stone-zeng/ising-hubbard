// Half-filled square-lattice Hubbard model, t=1, A=4 (A=2 in 1D).
// Formal connected amplitudes about a Neel state. One bit distinguishes
// the hole (even) and particle (odd) variables in each site address.
// The optional dual-number mode differentiates the complete recursion
// at fixed t, A, and x. Compile with -DUSE_GMP for exact arithmetic.
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#ifdef USE_GMP
#include <gmpxx.h>
using Number = mpq_class;
#else
using Number = long double;
#endif
using namespace std;

#ifdef DERIVATIVE
struct Scalar {
    Number a, b; // value and d/dU
    Scalar() : a(0), b(0) {}
    Scalar(int x) : a(x), b(0) {}
    Scalar(Number av, Number bv) : a(av), b(bv) {}
    Scalar operator-() const { return Scalar(-a, -b); }
    Scalar &operator+=(const Scalar &x) {
        a += x.a;
        b += x.b;
        return *this;
    }
    Scalar &operator-=(const Scalar &x) {
        a -= x.a;
        b -= x.b;
        return *this;
    }
    friend Scalar operator+(Scalar x, const Scalar &y) { return x += y; }
    friend Scalar operator-(Scalar x, const Scalar &y) { return x -= y; }
    friend Scalar operator*(const Scalar &x, const Scalar &y) {
        return Scalar(x.a * y.a, x.a * y.b + x.b * y.a);
    }
    friend Scalar operator/(const Scalar &x, const Scalar &y) {
        Number v = x.a / y.a;
        return Scalar(v, (x.b - v * y.b) / y.a);
    }
    Scalar &operator*=(const Scalar &y) { return *this = *this * y; }
    Scalar &operator/=(const Scalar &y) { return *this = *this / y; }
    bool operator==(int y) const { return a == y && b == 0; }
    friend ostream &operator<<(ostream &out, const Scalar &s) { return out << s.a << "," << s.b; }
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
static int N, A, dim;
static constexpr int hopping = 1;
static Scalar repulsion;
static vector<int> bonds;
static long long products = 0, kept = 0;
// Coordinates are in a centred x chart; all intermediate spans are below STRIDE/2.
inline int Y(int v) { return (v + 32 * STEP + STRIDE) / STEP - 32; }
inline int X(int v) { return ((v & ~1) - Y(v) * STEP) / 2; }
inline int parity(int v) { return (Y(v) + X(v) + (v & 1)) & 1; }
inline bool shape_ok(const Key &s, int left) {
    if (!s.n || s.n > 2 * left)
        return false;
    int xmin = 0, xmax = 0;
    for (int i = 1; i < s.n; ++i) {
        int x = X(s.a[i]);
        xmin = min(xmin, x);
        xmax = max(xmax, x);
    }
    if (xmax - xmin + Y(s.a[s.n - 1]) > N)
        return false;
    if (s.n == 2)
        return abs(X(s.a[1])) + Y(s.a[1]) <= left;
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
            e += (s.a[i] % 2 == 0 && d == 1);
        }
    return (2 * A + repulsion) * s.n - 2 * repulsion * e; // twice the excitation energy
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
    return (inv & 1) ? -1 : 1;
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
        out.diff[f][r.n].push_back({r, (i & 1) ? -t.v : t.v});
    }
}
static void anchor(Parts &out, const Vec &v, bool expand, int k) {
    // As the smaller operand it must leave room for another order >= k
    // with room for one remaining particle-hole pair.
    int limit = 2 * (2 * N - k - (expand ? k + 1 : 2));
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
    return (inv & 1) ? -1 : 1;
}
static void multiply(Dict &acc, const vector<Vec> &U, const vector<Vec> &V, int delta,
                     const Scalar &weight, int left) {
    int limit = min(CAP, left * 2);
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
                            s.normalize();
                            if (!shape_ok(s, left))
                                continue;
                            sign *= canonical(s);
                            if (sign) {
                                ++kept;
                                acc[s] += (sign * weight) * a.v * b.v;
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
    E[0] = -A - repulsion / 4;
    for (int k = 1; k <= N; k++)
        E[k] = A * a[k];
    auto start = chrono::steady_clock::now();
    for (int k = 1; k <= 2 * N - 1; k++) {
        int left = 2 * N - k;
        Dict acc;
        if (k == 1) {
            for (int d : bonds) {
                Key s;
                s.add(min(0, d + 1));
                s.add(max(0, d + 1));
                s.normalize();
                add_canonical(acc, s, (d > 0 ? -hopping : hopping), Scalar(1));
            }
        }
        // -A p M in the unperturbed diagonal. a_j=[x^j](1-p).
        for (int j = 1; 2 * j < k; j++)
            for (const auto &t : C[k - 2 * j]) {
                if (shape_ok(t.S, left))
                    acc[t.S] += A * t.S.n * a[j] * t.v;
            }
        // Linear removal. The vacuum term is computed after normalizing C[k].
        for (const auto &t : C[k - 1]) {
            const Key &s = t.S;
            if (s.n > 2) {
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
                                    add_canonical(
                                        acc, r, ((i + j - (i < j)) & 1 ? hopping : -hopping), t.v);
                            }
            }
        }
        // Only the largest remaining grade can feed into the linear removal
        // alone. Once it was used, do not save it for subsequent convolutions.
        if (k > 1) {
            auto &last = C[k - 1];
            last.erase(remove_if(last.begin(), last.end(),
                                 [&](const Term &t) { return t.S.n > 2 * (2 * N - k - 1); }),
                       last.end());
        }
        // On each ordered degree split, expand the smaller-order operand only.
        for (int l = 1; l < k; l++) {
            int r = k - l;
            // Product of hole and particle number projections at a common site.
            if (!(repulsion == 0)) {
                const Parts &L = l >= r ? B[l] : R[l];
                const Parts &D = l >= r ? R[r] : B[r];
                multiply(acc, L.whole[0], D.whole[1], 0, repulsion, left);
            }
            // Hopping annihilates a pair, with one left derivative on each factor.
            if (--r > 0) {
                const Parts &L = l >= r ? B[l] : R[l];
                const Parts &D = l >= r ? R[r] : B[r];
                for (int d : bonds)
                    multiply(acc, L.diff[0], D.diff[1], d, hopping, left);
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
            if (k % 2 == 1 && s.n == 2) {
                int d = (s.a[1] & ~1);
                if (d == 2 || (dim == 2 && d == STEP))
                    E[(k + 1) / 2] += (s.a[0] == 0 ? hopping : -hopping) * v;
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

// Accept a nonnegative U/t such as "4" or "1/4", without rounding through double.
static bool natural(string_view token, int &value) {
    if (token.empty())
        return false;
    auto end = token.data() + token.size();
    auto result = from_chars(token.data(), end, value);
    return result.ec == errc{} && result.ptr == end && value >= 0;
}

int main(int argc, char **argv) {
    if (argc < 3 || argc > 4) {
        cerr << "usage: linked order U[/denominator] [dimension=2]\n";
        return 1;
    }
    string_view u(argv[2]);
    auto slash = u.find('/');
    int numerator = 0, denominator = 1;
    dim = 2;
    if (!natural(argv[1], N) || N < 1 || N > CAP / 2 ||
        !natural(u.substr(0, slash), numerator) ||
        (slash != string_view::npos && !natural(u.substr(slash + 1), denominator)) ||
        !denominator || (argc == 4 && !natural(argv[3], dim)) || (dim != 1 && dim != 2)) {
        cerr << "Expected a positive order, a nonnegative rational U/t and dimension 1 or 2.\n";
        return 1;
    }
    A = 2 * dim;
    repulsion = Scalar(numerator) / Scalar(denominator);
#ifdef DERIVATIVE
    repulsion.b = 1;
#endif
    bonds = {2, -2};
    if (dim == 2) {
        bonds.push_back(STEP);
        bonds.push_back(-STEP);
    }
    auto E = run();
    cout << setprecision(19);
    for (int k = 0; k <= N; k++)
        cout << k << "," << E[k] << "\n";
}

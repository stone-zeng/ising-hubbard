// Quantum transverse Ising high-field series. Pauli conventions.
// H=-sum Z - k sum XX - b sum X. Compute e(k,0) and chi=-d_b^2 e(k,b)|_0.
// E=exp(C)|0>, with hard-core creation variables z_i. For an edge (0,1)
// write C=U+z0 A+z1 B+z0 z1 D. After dividing by exp(C), X0 X1 exp(C)
// equals D+AB + z0(B-AD-A^2 B) + z1(A-BD-B^2 A) + z0 z1 (1-A^2-B^2+A^2 B^2-D^2).
// Anchor one link, then restore translations and point-group symmetry.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#ifdef USE_GMP
#include <gmpxx.h>
using Val = mpq_class;
#else
using Val = long double;
#endif
using namespace std;
static constexpr int R = 64, CAP = 24;
#ifdef ENERGY_ONLY
static constexpr int H = 1;
#elif defined(FIELD_ORDER)
static constexpr int H = FIELD_ORDER + 1;
static_assert(FIELD_ORDER % 2 == 0 && FIELD_ORDER > 0 && FIELD_ORDER <= 10);
#elif defined(GAP_ONLY)
static constexpr int H = 2; // C + eta P, eta^2=0, tangent of the similarity transform
#else
static constexpr int H = 3;
#endif
static constexpr int singles = (H == 2 ? 2 : H - 1);
static constexpr bool gap_mode = H == 2;
static int dim, N;
static long long countprod = 0, accepted = 0;
static int Y(int v) {
    return (v + 64 * R + R / 2) / R - 64;
}
static int X(int v) {
    return v - Y(v) * R;
}
struct Set {
    int16_t v[CAP]{};
    int n = 0;
    bool operator==(const Set &b) const { return n == b.n && equal(v, v + n, b.v); }
    void push(int a) {
        if (n >= CAP)
            throw length_error("support too large");
        v[n++] = int16_t(a);
    }
    void ins(int a) {
        if (n >= CAP)
            throw length_error("support too large");
        int j = n++;
        while (j && v[j - 1] > a) {
            v[j] = v[j - 1];
            --j;
        }
        v[j] = a;
    }
    void normalize() {
        if (n) {
            int a = v[0];
            for (int i = 0; i < n; i++)
                v[i] -= a;
        }
    }
};
struct Hash {
    size_t operator()(const Set &s) const {
        uint64_t h = s.n;
        for (int j = 0; j < s.n; j++)
            h = (h ^ uint16_t(s.v[j])) * 0x100000001b3ULL;
        return h;
    }
};
static inline Set orient(const Set &s, int g) {
    Set t;
    for (int j = 0; j < s.n; j++) {
        int x = X(s.v[j]), y = Y(s.v[j]);
        if (g & 4)
            swap(x, y);
        if (g & 2)
            x = -x;
        if (g & 1)
            y = -y;
        t.ins(y * R + x);
    }
    t.normalize();
    return t;
}
static inline Set canon(const Set &s) {
    Set t = s;
    for (int g = 1; g < (dim == 2 ? 8 : 3); g++) {
        if (dim == 1 && g == 1)
            continue;
        Set u = orient(s, g);
        if (lexicographical_compare(u.v, u.v + u.n, t.v, t.v + t.n))
            t = u;
    }
    return t;
}
static int images(const Set &s, Set *all) {
    int l = 0;
    for (int g = 0; g < (dim == 2 ? 8 : 3); g++) {
        Set t = orient(s, g);
        int j = 0;
        while (j < l && !(all[j] == t))
            ++j;
        if (j == l)
            all[l++] = t;
    }
    return l;
}
static inline Set mirror(const Set &s) {
    Set t;
    for (int j = 0; j < s.n; j++)
        t.ins(Y(s.v[j]) * R + 1 - X(s.v[j]));
    return t;
}
// Cost of closing the defects using at most 'left' pair flips and 'free' single flips.
static bool match(const Set &s, unsigned mask, int left, int free) {
    int n = __builtin_popcount(mask);
    if (n <= free)
        return true;
    if (n > 2 * left + free)
        return false;
    int i = __builtin_ctz(mask);
    mask ^= 1u << i;
    if (free && match(s, mask, left, free - 1))
        return true;
    int x = X(s.v[i]), y = Y(s.v[i]);
    for (unsigned m = mask; m; m &= m - 1) {
        int j = __builtin_ctz(m);
        int d = abs(X(s.v[j]) - x) + abs(Y(s.v[j]) - y);
        if (d <= left && match(s, mask ^ (1u << j), left - d, free))
            return true;
    }
    return false;
}
static inline bool closeable(const Set &s, int left, int free) {
    if (s.n <= free || left >= N - left)
        return true;
    return match(s, (1u << s.n) - 1, left, free);
}
struct Term {
    Set s;
    Val a;
};
using Map = unordered_map<Set, Val, Hash>;
struct Poly {
    array<vector<Term>, CAP + 1> u;
    int maxn = -1;
    void add(const Set &s, Val v) {
        u[s.n].push_back({s, std::move(v)});
        maxn = max(maxn, s.n);
    }
};
struct Bucket {
    Poly A, B, D, P, Q;
}; // P=A*A, Q=B*B
static Bucket z[CAP + 1][H];
static inline bool product(const Set &a, const Set &b, Set &o) {
    int i = 0, j = 0;
    while (i < a.n && j < b.n) {
        if (a.v[i] == b.v[j])
            return false;
        o.push(a.v[i] < b.v[j] ? a.v[i++] : b.v[j++]);
    }
    while (i < a.n)
        o.push(a.v[i++]);
    while (j < b.n)
        o.push(b.v[j++]);
    return true;
}
struct Collector {
    int left, free, cap;
    bool reduce, gradient = false;
    Map acc;
    Collector(int k, int h, bool r)
        : left(N - k), free(singles - h), cap(min(CAP, 2 * left + free)), reduce(r) {}
    bool useful(const Set &w) const {
        if (gradient)
            return true;
        if (reduce)
            return closeable(w, left, free);
        // Every occurrence of A^2 forces the insertion of z_0. The operator
        // at that vertex is either b X_0 or k X_0 X_1. All remaining charge
        // imbalances have to close using the other bonds and single flips.
        if (w.n + 2 > 2 * left + free)
            return false;
        if (left > N - left + 1)
            return true;
        Set a = w;
        a.ins(0);
        if (free && match(a, (1u << a.n) - 1, left, free - 1))
            return true;
        if (left == 0)
            return false;
        a.ins(1);
        return match(a, (1u << a.n) - 1, left - 1, free);
    }
    void add(Set &s, int factor, const Val &v) {
        if (s.n > cap || !closeable(s, left, free))
            return;
        if (reduce) {
            s.normalize();
            s = canon(s);
        }
        acc[s] += factor * v;
    }
    void one(const Poly &u, int marks, int factor) {
        int l = cap - __builtin_popcount(marks);
        for (int i = 0; i <= min(l, u.maxn); i++)
            for (const auto &t : u.u[i]) {
                Set w = t.s;
                if (marks & 1)
                    w.ins(0);
                if (marks & 2)
                    w.ins(1);
                add(w, factor, t.a);
            }
    }
    void cross(const Set &s, const Val &val, const Poly &f) {
        int limit = min(f.maxn, cap - s.n);
        for (int j = 0; j <= limit; j++) {
            countprod += f.u[j].size();
            for (const auto &b : f.u[j]) {
                Set w;
                if (!product(s, b.s, w) || !closeable(w, left, free))
                    continue;
                ++accepted;
                w.normalize();
                acc[canon(w)] += val * b.a;
            }
        }
    }
    void pair(const Poly &u, const Poly &v, int marks, int factor) {
        int l = cap - __builtin_popcount(marks);
        for (int i = 0; i <= min(l, u.maxn); i++)
            if (!u.u[i].empty())
                for (int j = 0; j <= min(l - i, v.maxn); j++)
                    if (!v.u[j].empty()) {
                        countprod += u.u[i].size() * v.u[j].size();
                        for (const auto &a : u.u[i])
                            for (const auto &b : v.u[j]) {
                                Set w;
                                if (!product(a.s, b.s, w))
                                    continue;
                                if (marks & 1)
                                    w.ins(0);
                                if (marks & 2)
                                    w.ins(1);
                                if (!useful(w))
                                    continue;
                                if (reduce) {
                                    w.normalize();
                                    w = canon(w);
                                }
                                ++accepted;
                                acc[w] += factor * a.a * b.a;
                            }
                    }
    }
};
// Only C terms containing the chosen site are needed. Each orientation
// is weighted by dividing the orbit sum by its orbit length.
static void anchor(Bucket &out, const Set &s, const Val &val) {
    Set orb[8];
    int num = images(s, orb);
    Val v = val / (2 * s.n * num);
    for (int j = 0; j < num; j++) {
        auto &w = orb[j];
        for (int i = 0; i < w.n; i++) {
            Set t;
            bool joint = false;
            for (int k = 0; k < w.n; k++)
                if (k != i) {
                    int x = w.v[k] - w.v[i];
                    if (x == 1)
                        joint = true;
                    else
                        t.push(x);
                }
            if (joint)
                out.D.add(t, v);
            else {
                out.A.add(t, v);
                out.B.add(mirror(t), v);
            }
        }
    }
}
// For k>N/2, a connected coefficient can enter only linearly. Keep
// those terms on point-group orbits. Differentiate the local formula
// with respect to A, D, and the one-site derivative of C, once only.
struct Grad {
    Poly ga, gd, gh;
};
static Grad grad[CAP + 1][H];
static vector<Term> upper[CAP + 1][H];
static void build_gradient() {
    for (int k = 0; k < N - N / 2; k++)
        for (int h = 0; h < H; h++) {
            Collector a(0, 0, false), d(0, 0, false), b(0, 0, false);
            a.gradient = b.gradient = d.gradient = true;
            if (k == 0 && h == 0) {
                Set t;
                t.push(1);
                a.add(t, 1, 1);
                t.n = 0;
                d.add(t, 1, 1);
                b.add(t, 1, 1);
            }
            auto &w = z[k][h];
            // dA: B - z0*(D+2AB) + z1*(1-B^2) + 2 z0 z1 A*(B^2-1)
            if (k < N - N / 2 - 1) {
                a.one(w.B, 0, 1);
                a.one(w.D, 1, -1);
                a.one(w.Q, 2, -1);
                a.one(w.A, 3, -2);
                for (int r = 0; r <= k; r++)
                    for (int l = 0; l <= h; l++) {
                        auto &u = z[r][l], &v = z[k - r][h - l];
                        a.pair(u.A, v.B, 1, -2);
                        a.pair(u.A, v.Q, 3, 2);
                    }
                d.one(w.A, 1, -1);
                d.one(w.B, 2, -1);
                d.one(w.D, 3, -2);
            }
            b.one(w.A, 1, -2);
            b.one(w.D, 3, -2);
            auto &g = grad[k][h];
            for (auto &it : a.acc)
                if (it.second != 0)
                    g.ga.add(it.first, it.second);
            for (auto &it : d.acc)
                if (it.second != 0)
                    g.gd.add(it.first, it.second);
            for (auto &it : b.acc)
                if (it.second != 0)
                    g.gh.add(it.first, it.second);
        }
}
static void add_upper(Collector &c, int k, int h) {
    for (int r = N / 2 + 1; r <= k; r++)
        for (int l = 0; l <= h; l++) {
            if (r == k && l == h)
                continue;
            Grad *edge = r < k ? &grad[k - r - 1][h - l] : nullptr;
            Grad *site = (!gap_mode && l < h) ? &grad[k - r][h - l - 1] : nullptr;
            for (const auto &t : upper[r][l]) {
                const Set &s = t.s;
                if (s.n > c.cap + 2)
                    continue;
                for (int i = 0; i < s.n; i++) {
                    if (site && s.n <= c.cap + 1) {
                        Set v;
                        for (int j = 0; j < s.n; j++)
                            if (j != i)
                                v.push(s.v[j] - s.v[i]);
                        c.cross(v, t.a, site->gh);
                    }
                    if (edge)
                        for (int dir = 0; dir < 2 * dim; dir++) {
                            int delta = (dir & 1 ? -1 : 1) * (dir & 2 ? R : 1);
                            int n = -1;
                            for (int j = 0; j < s.n; j++)
                                if (s.v[j] == s.v[i] + delta) {
                                    n = j;
                                    break;
                                }
                            if (n != -1 && n < i)
                                continue;
                            if (n == -1 && s.n > c.cap + 1)
                                continue;
                            Set v;
                            for (int j = 0; j < s.n; j++)
                                if (j != n && j != i) {
                                    int z = s.v[j] - s.v[i];
                                    if (dir & 2)
                                        z = X(z) * R + Y(z);
                                    if (dir & 1)
                                        z -= 2 * X(z);
                                    v.ins(z);
                                }
                            c.cross(v, t.a, n == -1 ? edge->ga : edge->gd);
                        }
                }
            }
        }
}
// For the zero-momentum odd excitation, normalize the singleton amplitude
// to 1, and retain the canonical orbit sums for the energy convolution.
static vector<Term> excited[CAP + 1];
int main(int argc, char **argv) {
    if (argc != 3)
        return 1;
    N = stoi(argv[1]);
    dim = stoi(argv[2]);
    if (N < 2 || N > 20 || (dim != 1 && dim != 2))
        return 1;
    auto start = chrono::steady_clock::now();
    vector<Val> e(N + 1), chi(N + 1);
    vector<vector<Val>> higher(H, vector<Val>(N + 1));
    e[0] = -1;
    if (gap_mode)
        chi[0] = 2;
    for (int k = 0; k <= N; k++)
        for (int h = 0; h < H; h++) {
            if (k + h == 0)
                continue;
            Collector c(k, h, true);
            if (k == N / 2 + 1 && h == 0)
                build_gradient();
            if (k > N / 2)
                add_upper(c, k, h);
            if (!gap_mode && k == 0 && h == 1) {
                Set s;
                s.push(0);
                c.add(s, 1, 1);
            }
            if (k == 1 && h == 0) {
                Set s;
                s.push(0);
                s.push(1);
                c.add(s, dim, 1);
            }
            if (h && !gap_mode) {
                const auto &w = z[k][h - 1];
                c.one(w.A, 0, 1);
                c.one(w.D, 2, 1); // partial_0 C
                c.one(w.P, 1, -1);
                for (int r = 0; r <= k; r++)
                    for (int l = 0; l < h; l++)
                        c.pair(z[r][l].A, z[k - r][h - 1 - l].D, 3, -2);
            }
            if (k) {
                const auto &w = z[k - 1][h];
                c.one(w.D, 0, dim);
                c.one(w.B, 1, 2 * dim);
                c.one(w.P, 3, -2 * dim);
                for (int r = 0; r < k; r++)
                    for (int l = 0; l <= h; l++) {
                        auto &u = z[r][l], &v = z[k - 1 - r][h - l];
                        c.pair(u.A, v.B, 0, dim);
                        c.pair(u.A, v.D, 1, -2 * dim);
                        c.pair(u.P, v.B, 1, -2 * dim);
                        // Reflection interchanges P and Q; Q only needed at lower orders.
                        if (2 * r > k - 1)
                            c.pair(u.P, v.Q, 3, 2 * dim);
                        if (2 * r == k - 1)
                            c.pair(u.P, v.Q, 3, dim);
                        c.pair(u.D, v.D, 3, -dim);
                    }
            }
            auto &out = z[k][h];
            if (gap_mode && h == 1) {
                // J P = Delta P, J = 2 |S| - k dR(C).  The singleton equation
                // gives Delta-2.  Higher odd sectors have denominator 2(|S|-1).
                Set unit;
                unit.push(0);
                if (k == 0)
                    anchor(out, unit, 2);
                else {
                    chi[k] = -c.acc[unit];
                    c.acc.erase(unit);
                    for (int j = 1; j < k; j++)
                        if (chi[j] != 0) {
                            for (auto &item : excited[k - j]) {
                                if (item.s.n <= c.cap && closeable(item.s, c.left, c.free))
                                    c.acc[item.s] += item.a * chi[j];
                            }
                        }
                }
            }
            for (const auto &item : c.acc) {
                if (item.first.n == 0) {
                    if (h == 2)
                        chi[k] = 2 * item.second;
                    if (h > 2 && !(h % 2)) {
                        higher[h][k] = item.second;
                        for (int i = 2; i <= h; i++)
                            higher[h][k] *= i;
                    }
                    if (h == 0)
                        e[k] = -item.second;
                } else if (item.second != 0) {
                    if (gap_mode && h == 1) {
                        if (item.first.n < 3 || !(item.first.n % 2))
                            throw logic_error("odd parity");
                        Val q = item.second / (2 * (item.first.n - 1));
                        excited[k].push_back({item.first, q});
                        if (k <= N / 2)
                            anchor(out, item.first, q * (2 * item.first.n));
                        else
                            upper[k][h].push_back({item.first, q});
                    } else {
                        if (k <= N / 2)
                            anchor(out, item.first, item.second);
                        else
                            upper[k][h].push_back({item.first, item.second / (2 * item.first.n)});
                    }
                }
            }
            // A^2 anchored at site 0, excluding site 1. Factor through the
            // smaller polynomial, retain translations until edge placement.
            Collector sq(k, h, false);
            if (k < N || h < H - 1) {
                sq.cap = min(sq.cap, 2 * (N - k) + singles - h - 2);
                for (int r = 0; r <= k; r++)
                    for (int l = 0; l <= h; l++) {
                        if (2 * r > k || (2 * r == k && 2 * l > h))
                            continue;
                        sq.pair(z[r][l].A, z[k - r][h - l].A, 0, (2 * r == k && 2 * l == h) ? 1 : 2);
                    }
                array<size_t, CAP + 1> sizes{};
                for (const auto &item : sq.acc)
                    ++sizes[item.first.n];
                for (int i = 0; i <= CAP; i++) {
                    out.P.u[i].reserve(sizes[i]);
                    if (2 * k < N)
                        out.Q.u[i].reserve(sizes[i]);
                }
                for (auto &item : sq.acc)
                    if (item.second != 0) {
                        if (2 * k < N)
                            out.Q.add(mirror(item.first), item.second);
                        out.P.add(item.first, std::move(item.second));
                    }
            }
            cerr << k << " " << h << " C " << c.acc.size() << " P " << sq.acc.size() << " prod "
                 << countprod << " accepted " << accepted << " seconds "
                 << chrono::duration<double>(chrono::steady_clock::now() - start).count() << "\n";
        }
    cout << setprecision(19);
    for (int k = 0; k <= N; k++) {
        cout << k << "," << e[k];
        if (H > 1)
            cout << "," << chi[k];
        for (int h = 4; h < H; h += 2)
            cout << "," << higher[h][k];
        cout << "\n";
    }
}

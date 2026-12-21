// Independent cost model, not a production evaluator. C++20, Linux.
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <limits>
#include <set>
#include <sys/resource.h>
#include <vector>
#ifdef __x86_64__
#include <immintrin.h>
#endif
using namespace std;
using U = uint64_t;
using I = uint32_t;
using Clock = chrono::steady_clock;
// Count requested vector storage, excluding allocator metadata. Peak is
// incremental.
struct Meter {
  U cur = 0, base = 0, peak = 0, total = 0, calls = 0;
  void reset() {
    base = cur;
    peak = cur;
    total = calls = 0;
  }
};
Meter mem;
template <class T> struct Tracked {
  using value_type = T;
  T *allocate(size_t n) {
    auto p =
        static_cast<T *>(::operator new(n * sizeof(T), std::align_val_t(64)));
    mem.cur += n * sizeof(T);
    mem.peak = max(mem.peak, mem.cur);
    mem.total += n * sizeof(T);
    mem.calls++;
    return p;
  }
  void deallocate(T *p, size_t n) {
    mem.cur -= n * sizeof(T);
    ::operator delete(p, std::align_val_t(64));
  }
  bool operator==(const Tracked &) const = default;
};
template <class T> using V = vector<T, Tracked<T>>;
using Words = V<U>;
string id;
U seed = 243;
I rng() {
  seed ^= seed << 13;
  seed ^= seed >> 7;
  seed ^= seed << 17;
  return seed >> 16;
}
template <class T> void use(const T &x) {
  asm volatile("" ::"g"(&x) : "memory");
}
template <class F> void measure(string arm, U units, U touched, F f) {
  // One fully consumed return value. Cost includes temporary destruction.
  mem.reset();
  {
    auto v = f();
    use(v);
  }
  assert(mem.cur == mem.base);
  auto snap = mem;
  array<double, 21> times{};
  auto trial = [&](int k) {
    auto t = Clock::now();
    for (int i = 0; i < k; i++) {
      asm volatile("" ::: "memory");
      auto v = f();
      use(v);
    }
    return chrono::duration<double, nano>(Clock::now() - t).count() / k;
  };
  int k = clamp(int(40000 / max(1., trial(3))), 1, 2048);
  for (auto &t : times)
    t = trial(k);
  sort(times.begin(), times.end());
  cout << id << "," << arm << "," << units << "," << times[10] << ","
       << times[2] << "," << times[18] << "," << units * 1000. / times[10]
       << "," << snap.calls << "," << snap.total << "," << snap.peak - snap.base
       << "," << touched << "\n";
}
U mul(U a, U b) {
  if (b && a > UINT64_MAX / b)
    throw overflow_error("count");
  return a * b;
}
U product(const V<Words> &planes) {
  U r = 1;
  for (auto &a : planes) {
    U p = 0;
    for (U w : a)
      p += popcount(w);
    r = mul(r, p);
  }
  return r;
}
using Tuple = array<I, 6>;
void cart(I n, I d, I density) {
  V<Words> masks(d, Words((n + 63) / 64));
  V<V<I>> axis(d);
  U size = 1;
  for (I j = 0; j < d; j++) {
    for (I i = 0; i < n; i++)
      if ((i * 37 + j * 11) % n < density) {
        axis[j].push_back(i);
        masks[j][i / 64] |= 1ull << (i % 64);
      }
    size = mul(size, axis[j].size());
  }
  assert(size == product(masks));
  id = "cart-" + to_string(n) + "x" + to_string(d) + "-k" + to_string(density);
  measure("B_count", size, 8 * d * masks[0].size(),
          [&] { return product(masks); });
  if (size > 400000)
    return;
  // Only A materializes. Repeated variable X0=X1 changes the domain.
  auto materialize = [&] {
    V<Tuple> a;
    a.reserve(size);
    Tuple q{};
    auto rec = [&](auto &self, I j) -> void {
      if (j == d) {
        a.push_back(q);
        return;
      }
      for (auto v : axis[j]) {
        q[j] = v;
        self(self, j + 1);
      }
    };
    rec(rec, 0);
    return a;
  };
  auto a = materialize();
  assert(a.size() == size);
  measure("A_build", size, size * sizeof(Tuple), materialize);
  measure("A_size", size, 0, [&] { return a.size(); });
  auto joint = [&] {
    U c = 0;
    for (auto &row : a)
      c += row[0] == row[1];
    return c;
  };
  auto sub = [&] {
    U s = 0;
    for (I k = 0; k < masks[0].size(); k++)
      s += popcount(masks[0][k] & masks[1][k]);
    for (I j = 2; j < d; j++) {
      U p = 0;
      for (U w : masks[j])
        p += popcount(w);
      s = mul(s, p);
    }
    return s;
  };
  assert(joint() == sub());
  measure("A_equal", size, 8 * size, joint);
  measure("C_equal", size, 8 * d * masks[0].size(), sub);
}
// Boolean rank stress: fixed X,Y support, r disjoint block rectangles.
// Dense joint matrix is pre-built. Independent summation is valid only on
// disjoint cells.
void ranks(I n, I r) {
  id = "rank-" + to_string(n) + "-r" + to_string(r);
  seed = 243;
  I w = n / 64;
  Words left(w), right(w);
  for (auto &a : left)
    a = (U(rng()) << 32) | rng();
  for (auto &a : right)
    a = (U(rng()) << 32) | rng();
  V<Words> f(r, Words(w));
  V<Words> joint(n, Words(w));
  for (I i = 0; i < n; i++)
    f[i % r][i / 64] |= 1ull << (i % 64);
  for (I i = 0; i < n; i++)
    joint[i] = f[i % r];
  measure("C_build_terms", n, 8 * w * r, [&] {
    V<Words> factors(r, Words(w));
    for (I i = 0; i < n; ++i)
      factors[i % r][i / 64] |= 1ull << (i % 64);
    return factors;
  });
  measure("C_expand_joint", n * n, 16 * w * n, [&] {
    V<Words> matrix(n, Words(w));
    for (I i = 0; i < n; i++)
      matrix[i] = f[i % r];
    return matrix;
  });
  auto direct = [&] {
    U z = 0;
    for (I i = 0; i < n; i++)
      if (left[i / 64] >> (i % 64) & 1)
        for (I j = 0; j < w; j++)
          z += popcount(joint[i][j] & right[j]);
    return z;
  };
  auto fact = [&] {
    U z = 0;
    for (auto &row : f) {
      U x = 0, y = 0;
      for (I j = 0; j < w; j++) {
        x += popcount(row[j] & left[j]);
        y += popcount(row[j] & right[j]);
      }
      z += x * y;
    }
    return z;
  };
  U ref = 0;
  for (I i = 0; i < n; i++)
    for (I j = 0; j < n; j++)
      ref += ((left[i / 64] >> (i % 64)) & 1) &&
             ((right[j / 64] >> (j % 64)) & 1) && i % r == j % r;
  assert(ref == direct() && ref == fact());
  U k = 0;
  for (auto v : left)
    k += popcount(v);
  measure("C_joint", n * n, 8 * w * (1 + 2 * k), direct);
  measure("C_terms", n * n, 24 * w * r, fact);
}
struct Edge {
  I y, x;
};
using Edges = V<Edge>;
struct Query {
  I n, fan, dup, stride, hot, limit;
  Edges edges;
  Query(I n, I f, I d, I s, I h, I l)
      : n(n), fan(f), dup(d), stride(s), hot(h), limit(l) {
    edges.reserve(n * f * d);
    for (I y = 0; y < n; y++)
      for (I k = 0; k < f; k++)
        for (I j = 0; j < d; j++)
          edges.push_back({y, ((h ? 0 : y * 17) + k) % n});
  }
  bool live(I y) const { return y % stride == 0; }
  V<I> scan(bool sat = false) const {
    V<I> dst(limit);
    for (auto [y, x] : edges)
      if (x < limit && live(y))
        dst[x] = sat ? min(3u, dst[x] + 1) : dst[x] + 1;
    return dst;
  }
  // Bucketed by destination, physical observation ordinals retained.
  V<V<I>> index() const {
    V<V<I>> ix(n);
    for (I i = 0; i < edges.size(); i++)
      ix[edges[i].x].push_back(i);
    return ix;
  }
  V<I> demand(const V<V<I>> &ix) const {
    V<I> dst(limit);
    for (I x = 0; x < limit; x++)
      for (I i : ix[x])
        dst[x] += live(edges[i].y);
    return dst;
  }
};
using Plane = V<U>;
// E: one occurrence per (source,repeat,destination) bit. Prepared packing is
// query dependent.
struct Pack {
  I words, rows, offset, pitch;
  Words data;
  Pack(const Query &q, I off)
      : words((q.limit + 63) / 64),
        rows(((q.n + q.stride - 1) / q.stride) * q.dup), offset(off),
        pitch((words + 7) / 8 * 8), data(rows * pitch + off) {
    assert(q.fan <= q.n);
    for (I i = 0; i < q.edges.size(); i++) {
      auto [y, x] = q.edges[i];
      if (x < q.limit && q.live(y)) {
        I layer = (y / q.stride) * q.dup + i % q.dup;
        auto &w = data[off + layer * pitch + x / 64];
        U b = 1ull << (x % 64);
        assert(!(w & b));
        w |= b;
      }
    }
  }
};
struct Op {
  I a, b, c, s, h;
};
// Carry-save schedule with a zero-padded final half-adder per weight.
struct Schedule {
  V<Op> ops;
  V<I> bits;
  I slots;
  explicit Schedule(I rows) : slots(rows + 1) {
    V<I> cur;
    for (I i = 0; i < rows; i++)
      cur.push_back(i);
    while (!cur.empty()) {
      V<I> next;
      while (cur.size() > 1) {
        auto pop = [&] {
          auto x = cur.back();
          cur.pop_back();
          return x;
        };
        I a = pop(), b = pop(), c = cur.empty() ? rows : pop(), s = slots++,
          h = slots++;
        ops.push_back({a, b, c, s, h});
        cur.push_back(s);
        next.push_back(h);
      }
      bits.push_back(cur.back());
      cur = move(next);
    }
  }
};
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-tree-vectorize")))
#endif
void scalar(const U *a, const U *b, const U *c, U *s, U *h, I n) {
  for (I i = 0; i < n; i++) {
    s[i] = a[i] ^ b[i] ^ c[i];
    h[i] = (a[i] & b[i]) | ((a[i] | b[i]) & c[i]);
  }
}
void portable(const U *__restrict a, const U *__restrict b,
              const U *__restrict c, U *__restrict s, U *__restrict h, I n) {
  for (I i = 0; i < n; i++) {
    s[i] = a[i] ^ b[i] ^ c[i];
    h[i] = (a[i] & b[i]) | ((a[i] | b[i]) & c[i]);
  }
}
#ifdef __x86_64__
__attribute__((target("avx512f"))) void vp(const U *a, const U *b, const U *c,
                                           U *s, U *h, I n) {
  for (I i = 0; i < n; i += 8) {
    auto x = _mm512_loadu_si512(a + i), y = _mm512_loadu_si512(b + i),
         z = _mm512_loadu_si512(c + i);
    _mm512_storeu_si512(s + i, _mm512_ternarylogic_epi64(x, y, z, 0x96));
    _mm512_storeu_si512(h + i, _mm512_ternarylogic_epi64(x, y, z, 0xe8));
  }
}
#endif
struct Route {
  const Pack &p;
  const Schedule &t;
  Words tmp;
  Route(const Pack &p, const Schedule &t)
      : p(p), t(t), tmp((t.slots - p.rows) * p.pitch + p.offset) {}
  U *at(I k) {
    return k < p.rows ? const_cast<U *>(p.data.data()) + p.offset + k * p.pitch
                      : tmp.data() + p.offset + (k - p.rows) * p.pitch;
  }
  void run(decltype(&scalar) fn) {
    for (auto o : t.ops)
      fn(at(o.a), at(o.b), at(o.c), at(o.s), at(o.h), p.pitch);
  }
  V<I> decode(I limit) {
    V<I> v(limit);
    for (I j = 0; j < t.bits.size(); j++) {
      auto a = at(t.bits[j]);
      for (I i = 0; i < limit; i++)
        v[i] |= I((a[i / 64] >> (i % 64)) & 1) << j;
    }
    return v;
  }
};
void grouped(Query q) {
  id = "n" + to_string(q.n) + "-f" + to_string(q.fan) + "-d" +
       to_string(q.dup) + "-s" + to_string(q.stride) + "-h" + to_string(q.hot) +
       "-q" + to_string(q.limit);
  auto ix = q.index();
  auto ref = q.scan();
  U e = q.edges.size(), k = 0;
  for (I x = 0; x < q.limit; x++) {
    I oracle = 0;
    for (auto a : q.edges)
      if (a.x == x && a.y % q.stride == 0)
        oracle++;
    assert(ref[x] == oracle);
    k += ix[x].size();
  }
  assert(ref == q.demand(ix));
  auto clipped = q.scan(true);
  for (I i = 0; i < q.limit; i++)
    assert(clipped[i] == min(3u, ref[i]));
  measure("D_scatter", e, e * 8, [&] { return q.scan(); });
  measure("D_cap3", e, e * 8, [&] { return q.scan(true); });
  measure("F_index", e, e * 8, [&] { return q.index(); });
  measure("F_demand", k, k * 8, [&] { return q.demand(ix); });
  // SIPS: y bound first. This fixture is in runs of fan*dup, no
  // value-as-address gather.
  auto by_y = [&] {
    V<I> dst(q.limit);
    for (I y = 0; y < q.n; y += q.stride)
      for (I i = y * q.fan * q.dup; i < (y + 1) * q.fan * q.dup; i++) {
        auto x = q.edges[i].x;
        if (x < q.limit)
          ++dst[x];
      }
    return dst;
  };
  assert(by_y() == ref);
  U yy = ((q.n + q.stride - 1) / q.stride) * q.fan * q.dup;
  measure("D_live_runs", yy, 4 * yy, by_y);
  for (I off : {0u, 1u}) {
    Pack p(q, off);
    Schedule t(p.rows);
    Route z(p, t);
    assert(uintptr_t(z.at(0)) % 64 == off * 8);
    assert(uintptr_t(z.at(p.rows)) % 64 == off * 8);
    if (!off) {
      measure("E_pack", e, e * 8, [&] { return Pack(q, 0); });
      measure("E_schedule", p.rows, 0, [&] { return Schedule(p.rows); });
      measure("E_full", e, e * 8, [&] {
        Pack a(q, 0);
        Schedule s(a.rows);
        Route b(a, s);
        b.run(portable);
        return b.decode(q.limit);
      });
    }
    auto arm = [&](string name, decltype(&scalar) fn) {
      z.run(fn);
      assert(z.decode(q.limit) == ref);
      measure(name + to_string(off), t.ops.size() * p.pitch,
              40ull * t.ops.size() * p.pitch, [&] {
                z.run(fn);
                use(z.tmp);
                return z.tmp.size();
              });
    };
    if (!off) {
      arm("E_scalar", scalar);
      arm("E_auto", portable);
      measure("E_decode", q.limit, 8 * p.words * t.bits.size(),
              [&] { return z.decode(q.limit); });
    }
#ifdef __x86_64__
    if (__builtin_cpu_supports("avx512f"))
      arm("E_vp", vp);
#endif
  }
}
int main() {
  cout << "case,arm,units,median_ns,p10_ns,p90_ns,units_per_us,allocs,"
          "requested_B,extra_peak_B,body_payload_B\n";
  for (I n : {64, 256, 257, 513})
    for (I k : {0u, 1u, 8u, n})
      cart(n, 2, k);
  for (I d : {3, 4, 5, 6})
    cart(64, d, 6);
  cart(256, 6, 256);
  for (I r : {1, 4, 16, 32, 64, 128, 192, 224, 256, 288, 320, 384, 512})
    ranks(512, r);
  for (I n : {64, 256, 257, 513}) {
    grouped(Query(n, 8, 2, 4, 0, n));
    grouped(Query(n, 8, 2, 4, 0, 1));
  }
  for (I f : {1, 8, 64, 256})
    for (I s : {1, 16})
      grouped(Query(256, f, 1, s, 0, 256));
  grouped(Query(256, 8, 4, 1, 1, 256));
  grouped(Query(1024, 16, 2, 4, 0, 1024));
  for (I l : {1, 4, 16, 32, 64, 128, 256})
    grouped(Query(256, 16, 2, 4, 0, l));
  bool failed = false;
  try {
    mul(UINT64_MAX, 2);
  } catch (const overflow_error &) {
    failed = true;
  }
  assert(failed);
  assert(!mem.cur);
  rusage r{};
  getrusage(RUSAGE_SELF, &r);
  cerr << "peak_rss_KiB=" << r.ru_maxrss << "\n";
}

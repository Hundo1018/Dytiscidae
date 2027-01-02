// FLOW3: many soft shells, each in its own box of fluid, on one GPU.  This file is the whole of the arithmetic; it is
// compiled twice, by g++ for the machine without a GPU (`flow3.py`, backend "cpu") and by NVRTC for the GPU ("cuda"), so that
// what is checked here for nothing is what runs there for money.
//
// Fluid.  Lattice Boltzmann on 27 directions with every cumulant above the second set to zero (the cumulant method with unit
// rates, Geier et al. 2015), a Smagorinsky viscosity, and only ten numbers kept a cell: density, velocity and the
// non-equilibrium second moments before collision (the moment representation: Vardhan et al. 2019, Ferrari et al. 2023).  The
// 27 populations exist only inside a tile of 8 x 8 x 4 cells while it is stepped.  A plain lattice code moves 2 x 27 numbers
// a cell and step; this one 2 x 10, or 2 x 6 when packed (24 bytes a cell).
// Grids: level 0 is the finest; level l has cells of 2^l and steps of 2^l.  Cells are nodes: node i of a level lies at
// origin + 2^l i, so every second node of a level is a node of the next.
#ifndef FLOW3_H
#define FLOW3_H

#ifdef __CUDACC__
#define HD __device__ __forceinline__
#define UNROLL _Pragma("unroll")
#define ROOT(v) __fsqrt_rn(v)                                    // to the last bit, where a sheet at rest is to pull at nothing
typedef long long i64;
#else
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#define HD static inline __attribute__((always_inline))
#define UNROLL
#define ROOT(v) sqrtf(v)
typedef long long i64;
#endif

#ifndef PACK
#define PACK 0
#endif

enum { TX = 8, TY = 8, TZ = 4, NC = 256, HX = 10, HY = 10, HZ = 6, NH = 600 };
#define CS2 0.33333333333333333f
#if PACK
#define TILE_BYTES (24 * NC)
#else
#define TILE_BYTES (40 * NC)
#endif

struct St { float r, x, y, z, xx, yy, zz, xy, xz, yz; };      // density - 1, velocity, non-equilibrium second moments

struct Sym {                                                   // what lies past each of a box's six faces: -x +x -y +y -z +z
    int on[6];                                                 // 0: nothing (the outermost nodes are given); 1: an image of the box itself
    int S[6][9];                                               // the image: index' = S index + t, S a signed permutation
    int t[6][3];
    int half[3];                                               // 1: the plane through node 0 of x, y, z is a plane or an axis of the image, so its nodes count half
};

struct Level {
    int nx, ny, nz, nt;                                        // tiles
    int NX, NY, NZ;                                            // nodes used: at most 8 nx, 8 ny, 4 nz
    float tau0, smag;                                          // 3 / 2^l, of which `of_design` makes 3 nu + 1/2 for a design's own viscosity; 18 sqrt(2) Cs^2
    float dt;                                                  // 2^l, its step in steps of the finest level
    int outer;                                                 // the outermost nodes (where `Sym` gives nothing): 1 far field, 2 set from the next level
    int sponge;                                                // nodes over which the state is drawn to the far field (0: none)
    float spongek;
    int hole[6];                                               // nodes strictly inside are not computed (they lie under the finer level): lo and hi
};

// what differs between the designs of a batch: far [design][FAR]: the far field's velocity, the velocity added to every node this step
// (the frame's acceleration), the viscosity (finest cells and steps)
enum { FAR = 8 };
HD Level of_design(const Level& L, const float* far) { Level M = L; M.tau0 = 0.5f + L.tau0 * far[6]; return M; }

// ---------------------------------------------------------------- storage

#if PACK
#ifdef __CUDACC__
HD int nearest(float v) { return __float2int_rn(v); }
HD float h2f(unsigned short h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
HD unsigned short f2h(float f) { unsigned short h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
#else
#include <immintrin.h>
HD int nearest(float v) { return (int)lrintf(v); }
HD float h2f(unsigned short h) { return _cvtsh_ss(h); }
HD unsigned short f2h(float f) { return _cvtss_sh(f, 0); }
#endif
#define PSCALE 1024.0f
#define PINV 0.0009765625f
HD St get(const char* buf, i64 tile, int c) {
    const char* b = buf + tile * TILE_BYTES;
    unsigned long long w = ((const unsigned long long*)b)[c];
    const float* r = (const float*)(b + 8 * NC);
    const unsigned short* p = (const unsigned short*)(b + 12 * NC);
    const float k = 1.0f / 2097152.0f;                         // 21 bits over (-0.5, 0.5)
    St s;
    s.r = r[c];
    s.x = (float)((int)(w & 0x1fffff) - 1048576) * k;
    s.y = (float)((int)((w >> 21) & 0x1fffff) - 1048576) * k;
    s.z = (float)((int)((w >> 42) & 0x1fffff) - 1048576) * k;
    s.xx = h2f(p[c]) * PINV; s.yy = h2f(p[NC + c]) * PINV; s.zz = h2f(p[2 * NC + c]) * PINV;
    s.xy = h2f(p[3 * NC + c]) * PINV; s.xz = h2f(p[4 * NC + c]) * PINV; s.yz = h2f(p[5 * NC + c]) * PINV;
    return s;
}
HD unsigned long long q21(float v) { int q = nearest(v * 2097152.0f) + 1048576; return (unsigned long long)(q < 0 ? 0 : q > 0x1fffff ? 0x1fffff : q); }      // to the nearest, halves to the even one: no drift
HD void put(char* buf, i64 tile, int c, const St& s) {
    char* b = buf + tile * TILE_BYTES;
    ((unsigned long long*)b)[c] = q21(s.x) | (q21(s.y) << 21) | (q21(s.z) << 42);
    ((float*)(b + 8 * NC))[c] = s.r;
    unsigned short* p = (unsigned short*)(b + 12 * NC);
    p[c] = f2h(s.xx * PSCALE); p[NC + c] = f2h(s.yy * PSCALE); p[2 * NC + c] = f2h(s.zz * PSCALE);
    p[3 * NC + c] = f2h(s.xy * PSCALE); p[4 * NC + c] = f2h(s.xz * PSCALE); p[5 * NC + c] = f2h(s.yz * PSCALE);
}
#else
HD St get(const char* buf, i64 tile, int c) {
    const float* b = (const float*)(buf + tile * TILE_BYTES) + c;
    St s;
    s.r = b[0]; s.x = b[NC]; s.y = b[2 * NC]; s.z = b[3 * NC];
    s.xx = b[4 * NC]; s.yy = b[5 * NC]; s.zz = b[6 * NC]; s.xy = b[7 * NC]; s.xz = b[8 * NC]; s.yz = b[9 * NC];
    return s;
}
HD void put(char* buf, i64 tile, int c, const St& s) {
    float* b = (float*)(buf + tile * TILE_BYTES) + c;
    b[0] = s.r; b[NC] = s.x; b[2 * NC] = s.y; b[3 * NC] = s.z;
    b[4 * NC] = s.xx; b[5 * NC] = s.yy; b[6 * NC] = s.zz; b[7 * NC] = s.xy; b[8 * NC] = s.xz; b[9 * NC] = s.yz;
}
#endif

HD int inside(const Level& L, int i, int j, int k) { return i >= 0 && j >= 0 && k >= 0 && i < L.NX && j < L.NY && k < L.NZ; }
HD void locate(const Level& L, int i, int j, int k, int& tile, int& c) {
    tile = ((k >> 2) * L.ny + (j >> 3)) * L.nx + (i >> 3);
    c = ((k & 3) << 6) | ((j & 7) << 3) | (i & 7);
}

// the state at node (i, j, k), through the box's images where it lies outside; past a face with none, the nearest node
HD St fetch(const char* buf, const Level& L, const Sym& Y, i64 base, int i, int j, int k) {
    int tile, c;
    if (inside(L, i, j, k)) { locate(L, i, j, k, tile, c); return get(buf, base + tile, c); }
    int A[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};                    // index' = A index + ..., so vector here = A^T vector there
    for (int turn = 0; turn < 3; turn++) {
        int f = i < 0 ? 0 : i >= L.NX ? 1 : j < 0 ? 2 : j >= L.NY ? 3 : k < 0 ? 4 : k >= L.NZ ? 5 : -1;
        if (f < 0) break;
        if (Y.on[f]) {
            const int* S = Y.S[f];
            int a = S[0] * i + S[1] * j + S[2] * k + Y.t[f][0], b = S[3] * i + S[4] * j + S[5] * k + Y.t[f][1], d = S[6] * i + S[7] * j + S[8] * k + Y.t[f][2];
            int B[9];
            for (int p = 0; p < 3; p++) for (int q = 0; q < 3; q++) B[3 * p + q] = S[3 * p] * A[q] + S[3 * p + 1] * A[3 + q] + S[3 * p + 2] * A[6 + q];
            for (int p = 0; p < 9; p++) A[p] = B[p];
            i = a; j = b; k = d;
        } else { if (f < 2) i = f ? L.NX - 1 : 0; else if (f < 4) j = f == 3 ? L.NY - 1 : 0; else k = f == 5 ? L.NZ - 1 : 0; }
    }
    locate(L, i, j, k, tile, c);
    St q = get(buf, base + tile, c), s;
    float R[9];
    for (int p = 0; p < 9; p++) R[p] = (float)A[p];
    s.r = q.r;
    s.x = R[0] * q.x + R[3] * q.y + R[6] * q.z;
    s.y = R[1] * q.x + R[4] * q.y + R[7] * q.z;
    s.z = R[2] * q.x + R[5] * q.y + R[8] * q.z;
    float T[9] = {q.xx, q.xy, q.xz, q.xy, q.yy, q.yz, q.xz, q.yz, q.zz}, U[9], W[9];
    for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) U[3 * a + b] = R[a] * T[b] + R[3 + a] * T[3 + b] + R[6 + a] * T[6 + b];
    for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) W[3 * a + b] = U[3 * a] * R[b] + U[3 * a + 1] * R[3 + b] + U[3 * a + 2] * R[6 + b];
    s.xx = W[0]; s.yy = W[4]; s.zz = W[8]; s.xy = W[1]; s.xz = W[2]; s.yz = W[5];
    return s;
}

// ---------------------------------------------------------------- collision and populations
// direction q = (cx+1) + 3 (cy+1) + 9 (cz+1)

HD float tau_of(const St& s, float tau0, float smag) {
    float tr = (s.xx + s.yy + s.zz) * CS2, a = s.xx - tr, b = s.yy - tr, c = s.zz - tr;
    float q = sqrtf(a * a + b * b + c * c + 2.0f * (s.xy * s.xy + s.xz * s.xz + s.yz * s.yz));
    return 0.5f * (tau0 + sqrtf(tau0 * tau0 + smag * q / (1.0f + s.r)));
}

// central moments (a0, a1, a2) about u along one direction -> the three populations -1, 0, +1
#define SPREAD(a0, a1, a2, u, fm, f0, fp) { float m1_ = (a1) + (u) * (a0), m2_ = (a2) + (u) * (2.0f * (a1) + (u) * (a0)); f0 = (a0) - m2_; fp = 0.5f * (m2_ + m1_); fm = 0.5f * (m2_ - m1_); }

// density and central moments after collision, everything above the second order as a Gaussian would have it
struct Mom { float r, a, b, c, d, e, g, c220, c202, c022, c211, c121, c112, c222; };
HD Mom relax(const St& s, float tau0, float smag) {
    Mom m;
    m.r = 1.0f + s.r;
    float ir = 1.0f / m.r, tr = (s.xx + s.yy + s.zz) * CS2;    // the trace relaxes at once: sound dies, the shear does not see it
    float a = s.xx - tr, b = s.yy - tr, c = s.zz - tr;
    float q = sqrtf(a * a + b * b + c * c + 2.0f * (s.xy * s.xy + s.xz * s.xz + s.yz * s.yz));
    float k = ir - 2.0f * ir / (tau0 + sqrtf(tau0 * tau0 + smag * q * ir));      // (1 - 1 / tau) / rho, tau as in `tau_of`
    m.a = CS2 + k * a; m.b = CS2 + k * b; m.c = CS2 + k * c; m.d = k * s.xy; m.e = k * s.xz; m.g = k * s.yz;
    m.c220 = m.a * m.b + 2 * m.d * m.d; m.c202 = m.a * m.c + 2 * m.e * m.e; m.c022 = m.b * m.c + 2 * m.g * m.g;
    m.c211 = m.a * m.g + 2 * m.d * m.e; m.c121 = m.b * m.e + 2 * m.d * m.g; m.c112 = m.c * m.d + 2 * m.e * m.g;
    m.c222 = m.a * m.c022 + 2 * (m.b * m.e * m.e + m.c * m.d * m.d) + 8 * m.d * m.e * m.g;
    return m;
}
HD void post27(const St& s, float tau0, float smag, float* f) {
    Mom m = relax(s, tau0, smag);
    float rho = m.r, A[9][3];                                  // [q + 3 r][cx + 1]: spread along x, still central moments in y and z
    SPREAD(rho, 0.0f, rho * m.a, s.x, A[0][0], A[0][1], A[0][2])
    SPREAD(0.0f, rho * m.d, 0.0f, s.x, A[1][0], A[1][1], A[1][2])
    SPREAD(rho * m.b, 0.0f, rho * m.c220, s.x, A[2][0], A[2][1], A[2][2])
    SPREAD(0.0f, rho * m.e, 0.0f, s.x, A[3][0], A[3][1], A[3][2])
    SPREAD(rho * m.g, 0.0f, rho * m.c211, s.x, A[4][0], A[4][1], A[4][2])
    SPREAD(0.0f, rho * m.c121, 0.0f, s.x, A[5][0], A[5][1], A[5][2])
    SPREAD(rho * m.c, 0.0f, rho * m.c202, s.x, A[6][0], A[6][1], A[6][2])
    SPREAD(0.0f, rho * m.c112, 0.0f, s.x, A[7][0], A[7][1], A[7][2])
    SPREAD(rho * m.c022, 0.0f, rho * m.c222, s.x, A[8][0], A[8][1], A[8][2])
    UNROLL
    for (int i = 0; i < 3; i++) {
        float B[3][3];                                         // [r][cy + 1]
        UNROLL
        for (int r = 0; r < 3; r++) SPREAD(A[3 * r][i], A[3 * r + 1][i], A[3 * r + 2][i], s.y, B[r][0], B[r][1], B[r][2])
        UNROLL
        for (int j = 0; j < 3; j++) SPREAD(B[0][j], B[1][j], B[2][j], s.z, f[i + 3 * j], f[i + 3 * j + 9], f[i + 3 * j + 18])
    }
}
// the nine moments left when only the populations with c = w (+1 or -1) along the first axis are wanted
HD void first(const St& s, const Mom& m, float w, float* A) {
    float p0 = 0.5f * s.x * (s.x + w) * m.r, p1 = (s.x + 0.5f * w) * m.r, h = 0.5f * m.r;
    A[0] = p0 + h * m.a; A[1] = p1 * m.d; A[2] = p0 * m.b + h * m.c220;
    A[3] = p1 * m.e; A[4] = p0 * m.g + h * m.c211; A[5] = p1 * m.c121;
    A[6] = p0 * m.c + h * m.c202; A[7] = p1 * m.c112; A[8] = p0 * m.c022 + h * m.c222;
}
// a state with its axes in another order: 0 (x, y, z), 1 (y, x, z), 2 (z, x, y), 3 (x, z, y), 4 (y, z, x)
HD St order(const St& s, int p) {
    St t = s;
    if (p == 1) { t.x = s.y; t.y = s.x; t.xx = s.yy; t.yy = s.xx; t.xz = s.yz; t.yz = s.xz; }
    else if (p == 2) { t.x = s.z; t.y = s.x; t.z = s.y; t.xx = s.zz; t.yy = s.xx; t.zz = s.yy; t.xy = s.xz; t.xz = s.yz; t.yz = s.xy; }
    else if (p == 3) { t.y = s.z; t.z = s.y; t.yy = s.zz; t.zz = s.yy; t.xy = s.xz; t.xz = s.xy; }
    else if (p == 4) { t.x = s.y; t.y = s.z; t.z = s.x; t.xx = s.yy; t.yy = s.zz; t.zz = s.xx; t.xy = s.yz; t.xz = s.xy; t.yz = s.xz; }
    return t;
}

// the ten numbers from the 27 populations that arrive
HD St collect(const float* f) {
    float r = 0, x = 0, y = 0, z = 0, xx = 0, yy = 0, zz = 0, xy = 0, xz = 0, yz = 0;
    UNROLL
    for (int k = 0; k < 3; k++) {
        float cz = (float)(k - 1), r_ = 0, x_ = 0, y_ = 0, xx_ = 0, yy_ = 0, xy_ = 0;
        UNROLL
        for (int j = 0; j < 3; j++) {
            float cy = (float)(j - 1), m = f[3 * j + 9 * k], o = f[1 + 3 * j + 9 * k], p = f[2 + 3 * j + 9 * k];
            float s1 = p - m, s2 = p + m, s0 = s2 + o;
            r_ += s0; x_ += s1; xx_ += s2; y_ += cy * s0; yy_ += cy * cy * s0; xy_ += cy * s1;
        }
        r += r_; x += x_; y += y_; xx += xx_; yy += yy_; xy += xy_; z += cz * r_; zz += cz * cz * r_; xz += cz * x_; yz += cz * y_;
    }
    St s;
    float ir = 1.0f / r;
    s.r = r - 1.0f; s.x = x * ir; s.y = y * ir; s.z = z * ir;
    s.xx = xx - x * s.x - CS2 * r; s.yy = yy - y * s.y - CS2 * r; s.zz = zz - z * s.z - CS2 * r;
    s.xy = xy - x * s.y; s.xz = xz - x * s.z; s.yz = yz - y * s.z;
    return s;
}

// ---------------------------------------------------------------- between two levels
// the non-equilibrium moments go with the strain a step times the relaxation time: up (to the coarser) or down (to the finer)
HD St to_finer(St s, const Level& C, const Level& F) {
    float tc = tau_of(s, C.tau0, C.smag);
    float Sbar = (tc - C.tau0) * 0.5f;                         // 3 Cs^2 |S| of a finer step: half that of a coarser one
    float tf = F.tau0 + Sbar, k = 0.5f * tf / tc, tr = (s.xx + s.yy + s.zz) * CS2;
    s.xx = k * (s.xx - tr) + 0.5f * tr; s.yy = k * (s.yy - tr) + 0.5f * tr; s.zz = k * (s.zz - tr) + 0.5f * tr;
    s.xy *= k; s.xz *= k; s.yz *= k;
    return s;
}
HD St to_coarser(St s, const Level& F, const Level& C) {
    float tf = tau_of(s, F.tau0, F.smag), tc = C.tau0 + 2.0f * (tf - F.tau0), k = 2.0f * tc / tf, tr = (s.xx + s.yy + s.zz) * CS2;
    s.xx = k * (s.xx - tr) + 2.0f * tr; s.yy = k * (s.yy - tr) + 2.0f * tr; s.zz = k * (s.zz - tr) + 2.0f * tr;
    s.xy *= k; s.xz *= k; s.yz *= k;
    return s;
}
HD void add(St& a, const St& b, float w) {
    a.r += w * b.r; a.x += w * b.x; a.y += w * b.y; a.z += w * b.z;
    a.xx += w * b.xx; a.yy += w * b.yy; a.zz += w * b.zz; a.xy += w * b.xy; a.xz += w * b.xz; a.yz += w * b.yz;
}

// what a node on the rim of a box is: 0 inside, else on a face with no image behind it
HD int on_rim(const Level& L, const Sym& Y, int i, int j, int k) {
    return (i == 0 && !Y.on[0]) || (i == L.NX - 1 && !Y.on[1]) || (j == 0 && !Y.on[2]) || (j == L.NY - 1 && !Y.on[3]) || (k == 0 && !Y.on[4]) || (k == L.NZ - 1 && !Y.on[5]);
}
HD int in_hole(const Level& L, int i, int j, int k) {
    return i > L.hole[0] && i < L.hole[1] && j > L.hole[2] && j < L.hole[3] && k > L.hole[4] && k < L.hole[5];
}
// a tile that lies wholly in the hole, halo aside, is skipped
HD int tile_in_hole(const Level& L, int tx, int ty, int tz) {
    return tx * TX > L.hole[0] && tx * TX + TX - 1 < L.hole[1] && ty * TY > L.hole[2] && ty * TY + TY - 1 < L.hole[3] && tz * TZ > L.hole[4] && tz * TZ + TZ - 1 < L.hole[5];
}
HD float sponge_at(const Level& L, const Sym& Y, int i, int j, int k) {
    if (!L.sponge) return 0.0f;
    int d = L.sponge;
    if (!Y.on[0] && i < d) d = i;
    if (!Y.on[1] && L.NX - 1 - i < d) d = L.NX - 1 - i;
    if (!Y.on[2] && j < d) d = j;
    if (!Y.on[3] && L.NY - 1 - j < d) d = L.NY - 1 - j;
    if (!Y.on[4] && k < d) d = k;
    if (!Y.on[5] && L.NZ - 1 - k < d) d = L.NZ - 1 - k;
    float q = 1.0f - (float)d / (float)L.sponge;
    return L.spongek * q * q;
}

#define QF 1099511627776.0                                     // 2^40 a unit of force or work, in the accumulators

// one node after its populations have arrived
HD St settle(St s, const Level& L, const Sym& Y, const float* far, int i, int j, int k) {
    s.x += L.dt * far[3]; s.y += L.dt * far[4]; s.z += L.dt * far[5];   // the frame's own acceleration (a body that moves carries its box)
    float g = sponge_at(L, Y, i, j, k);
    if (g > 0.0f) {
        float o = 1.0f - g;
        s.r *= o; s.x = o * s.x + g * far[0]; s.y = o * s.y + g * far[1]; s.z = o * s.z + g * far[2];
        s.xx *= o; s.yy *= o; s.zz *= o; s.xy *= o; s.xz *= o; s.yz *= o;
    }
    return s;
}
HD St far_state(const float* far) { St s = {0, far[0], far[1], far[2], 0, 0, 0, 0, 0, 0}; return s; }

// The rim of a finer level stands in patches of 8 x 8 nodes, [patch][10][64], face after face; r0 and r1 hold it at the coarser
// level's last two times, and a step that ends between them takes w of the one and 1 - w of the other.
struct Rim { const float *r0, *r1; float w; };
HD int patch_of(const Level& L, int f, int a, int b) {
    int px = (L.NX + 7) >> 3, py = (L.NY + 7) >> 3, pz = (L.NZ + 7) >> 3, n = f < 2 ? f * py * pz : 2 * py * pz + (f < 4 ? (f - 2) * px * pz : 2 * px * pz + (f - 4) * px * py);
    return n + (b >> 3) * (f < 2 ? py : px) + (a >> 3);
}
HD St rim_state(const Level& L, const Sym& Y, const float* far, const Rim& q, int i, int j, int k) {
    if (L.outer == 1) return far_state(far);
    int f, a, b;
    if ((i == 0 && !Y.on[0]) || (i == L.NX - 1 && !Y.on[1])) { f = i ? 1 : 0; a = j; b = k; }
    else if ((j == 0 && !Y.on[2]) || (j == L.NY - 1 && !Y.on[3])) { f = j ? 3 : 2; a = i; b = k; }
    else { f = k ? 5 : 4; a = i; b = j; }
    int at = patch_of(L, f, a, b) * 640 + (b & 7) * 8 + (a & 7);
    float g[10];
    UNROLL
    for (int n = 0; n < 10; n++) { float v = q.r1[at + 64 * n]; g[n] = q.w > 0.0f ? v + q.w * (q.r0[at + 64 * n] - v) : v; }
    St s = {g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7], g[8], g[9]};
    return s;
}

HD float share_of(const Sym& Y, int i, int j, int k) { return (Y.half[0] && i == 0 ? 0.5f : 1.0f) * (Y.half[1] && j == 0 ? 0.5f : 1.0f) * (Y.half[2] && k == 0 ? 0.5f : 1.0f); }

// ---------------------------------------------------------------- one step of one tile, as the card does it
#ifdef __CUDACC__
#define PAR(n, N) for (int n = threadIdx.x; n < (N); n += blockDim.x)
#define SYNC __syncthreads();
HD void addi(int* p, int v) { atomicAdd(p, v); }
HD void addl(i64* p, i64 v) { atomicAdd((unsigned long long*)p, (unsigned long long)v); }
HD void addf(float* p, float v) { atomicAdd(p, v); }
HD int iround(float v) { return __float2int_rn(v); }
#else
#define PAR(n, N) for (int n = 0; n < (N); n++)
#define SYNC
HD void addi(int* p, int v) { *p += v; }
HD void addl(i64* p, i64 v) { *p += v; }
HD void addf(float* p, float v) { *p += v; }
HD int iround(float v) { return (int)lrintf(v); }
#endif

// The populations stand in fs [27][256], each laid where it arrives.  First every node of the tile gives its 27; those that would leave
// come in again on the other side, in places that belong to the nodes round the tile.  Then the 256 nodes on the tile's faces lay
// the 9 that enter over them, and the 88 on its edges and corners the 3 or the 1 of theirs.  Then each node takes its 27.
HD void tile_step(const char* src, char* dst, const Level& L, const Sym& Y, const float* far, const Rim& rim, i64 base, int tile, int tx, int ty, int tz, float* fs) {
    int x0 = tx * TX, y0 = ty * TY, z0 = tz * TZ;
    int edge = tx == 0 || ty == 0 || tz == 0 || x0 + TX >= L.NX || y0 + TY >= L.NY || z0 + TZ >= L.NZ;
    for (int pass = 0; pass < 3; pass++) {
        PAR(me, pass == 2 ? 88 : 256) {
            // which node (x, y, z in -1 .. 8 or 4), the order of its axes, on which sides of the tile it lies (u1, u2: 1 the far one),
            // and for the axis or axes along the tile: the step in q, the shift in the cell's number, the place
            int x, y, z, p = 0, u1 = 0, u2 = 0, s1 = 1, s2 = 3, s3 = 9, h2 = 3, h3 = 6, t2, t3, cell = 0;
            if (pass == 0) { x = me & 7; y = (me >> 3) & 7; z = me >> 6; t2 = y; t3 = z; }
            else if (pass == 1) {
                if (me < 128) { p = 2; u1 = me >> 6; x = me & 7; y = (me >> 3) & 7; z = u1 ? TZ : -1; s1 = 9; s2 = 1; s3 = 3; h2 = 0; h3 = 3; t2 = x; t3 = y; cell = u1 ? 192 : 0; }
                else {
                    int m = me & 63;
                    u1 = m >> 5; z = (m >> 3) & 3; t2 = m & 7; t3 = z;
                    if (me < 192) { p = 1; x = t2; y = u1 ? TY : -1; s1 = 3; s2 = 1; h2 = 0; cell = u1 ? 56 : 0; }
                    else { x = u1 ? TX : -1; y = t2; cell = u1 ? 7 : 0; }
                }
            } else if (me < 64) {
                u1 = (me >> 3) & 1; u2 = (me >> 4) & 1; t3 = me & 7; t2 = 0; z = u2 ? TZ : -1; s2 = 9; cell = u2 ? 192 : 0;
                if (me < 32) { p = 4; x = t3; y = u1 ? TY : -1; s1 = 3; s3 = 1; h3 = 0; cell |= u1 ? 56 : 0; }
                else { p = 3; y = t3; x = u1 ? TX : -1; s3 = 3; h3 = 3; cell |= u1 ? 7 : 0; }
            } else {
                int m = me - 64;
                u2 = m >= 12; m -= u2 * 12; u1 = m >= 6; t3 = m - u1 * 6 - 1; t2 = 0;
                x = u1 ? TX : -1; y = u2 ? TY : -1; z = t3; cell = (u1 ? 7 : 0) | (u2 ? 56 : 0);
            }
            St s;
            int i = x0 + x, j = y0 + y, k = z0 + z;
            if (!edge || inside(L, i, j, k)) {
                int t = tile + (x < 0 ? -1 : x == TX) + (y < 0 ? -L.nx : y == TY ? L.nx : 0) + (z < 0 ? -L.nx * L.ny : z == TZ ? L.nx * L.ny : 0);
                s = get(src, base + t, ((z & 3) << 6) | ((y & 7) << 3) | (x & 7));
            } else {                                           // past a face with no image nothing is wanted: the rim's own state is given
                if ((i < 0 && !Y.on[0]) || (i >= L.NX && !Y.on[1]) || (j < 0 && !Y.on[2]) || (j >= L.NY && !Y.on[3]) || (k < 0 && !Y.on[4]) || (k >= L.NZ && !Y.on[5])) continue;
                s = fetch(src, L, Y, base, i, j, k);
            }
            if (pass == 0) {
                float f[27];
                post27(s, L.tau0, L.smag, f);
                int X[3] = {(x - 1) & 7, x, (x + 1) & 7}, Yv[3] = {((y - 1) & 7) << 3, y << 3, ((y + 1) & 7) << 3}, Z[3] = {((z - 1) & 3) << 6, z << 6, ((z + 1) & 3) << 6};
                UNROLL
                for (int e = 0; e < 3; e++) {
                    UNROLL
                    for (int g = 0; g < 3; g++) {
                        float* to = fs + Z[e] + Yv[g] + (9 * e + 3 * g) * NC;
                        UNROLL
                        for (int h = 0; h < 3; h++) to[X[h] + h * NC] = f[9 * e + 3 * g + h];
                    }
                }
                continue;
            }
            float A[9], B[3][3], w1 = u1 ? -1.0f : 1.0f;
            s = order(s, p);
            first(s, relax(s, L.tau0, L.smag), w1, A);
            float* to = fs + cell + (u1 ? 0 : 2 * s1) * NC;
            int g3 = h3 == 6 ? 3 : 7;
            if (pass == 1) {
                int O2[3] = {((t2 - 1) & 7) << h2, t2 << h2, ((t2 + 1) & 7) << h2}, O3[3] = {((t3 - 1) & g3) << h3, t3 << h3, ((t3 + 1) & g3) << h3};
                UNROLL
                for (int r = 0; r < 3; r++) SPREAD(A[3 * r], A[3 * r + 1], A[3 * r + 2], s.y, B[r][0], B[r][1], B[r][2])
                UNROLL
                for (int g = 0; g < 3; g++) {
                    float a, b, c;
                    SPREAD(B[0][g], B[1][g], B[2][g], s.z, a, b, c)
                    float* o = to + O2[g] + g * s2 * NC;
                    o[O3[0]] = a; o[O3[1] + s3 * NC] = b; o[O3[2] + 2 * s3 * NC] = c;
                }
            } else {
                float w2 = u2 ? -1.0f : 1.0f, p0 = 0.5f * s.y * (s.y + w2), p1 = s.y + 0.5f * w2, a, b, c;
                SPREAD(p0 * A[0] + p1 * A[1] + 0.5f * A[2], p0 * A[3] + p1 * A[4] + 0.5f * A[5], p0 * A[6] + p1 * A[7] + 0.5f * A[8], s.z, a, b, c)
                to += (u2 ? 0 : 2 * s2) * NC;
                if (t3 > 0) to[(t3 - 1) << h3] = a;
                if (t3 >= 0 && t3 <= g3) to[(t3 << h3) + s3 * NC] = b;
                if (t3 < g3) to[((t3 + 1) << h3) + 2 * s3 * NC] = c;
            }
        }
        SYNC
    }
    PAR(me, 256) {
        int i = x0 + (me & 7), j = y0 + ((me >> 3) & 7), k = z0 + (me >> 6);
        // every node of the tile is written, also those not used: a part of a memory sector costs more than the whole
        if (!inside(L, i, j, k) || in_hole(L, i, j, k)) { St o = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0}; put(dst, base + tile, me, o); continue; }
        if (L.outer && edge && on_rim(L, Y, i, j, k)) { put(dst, base + tile, me, rim_state(L, Y, far, rim, i, j, k)); continue; }
        float f[27];
        UNROLL
        for (int q = 0; q < 27; q++) f[q] = fs[q * NC + me];
        put(dst, base + tile, me, settle(collect(f), L, Y, far, i, j, k));
    }
}

// one patch of the finer box's rim from the coarser level: the 7 x 7 coarser nodes round it first, then the cubic in the face (across the
// face the rim lies on coarser nodes).  v: face, and the patch's number along each of its axes; W: room for 490 numbers
HD void rim_patch(float* out, const char* cb, const Level& F, const Level& C, const Sym& Yf, const Sym& Yc, i64 bc, const int* off, int v, float* W) {
    int f = v & 7, pa = (v >> 3) & 255, pb = v >> 11, e = f >> 1, u = e == 0, w = e == 2 ? 1 : 2, N[3] = {F.NX, F.NY, F.NZ};
    if (Yf.on[f]) return;
    PAR(me, 49) {
        int I[3];
        I[e] = off[e] + ((f & 1) ? (N[e] - 1) / 2 : 0); I[u] = off[u] + 4 * pa - 1 + me % 7; I[w] = off[w] + 4 * pb - 1 + me / 7;
        St s = fetch(cb, C, Yc, bc, I[0], I[1], I[2]);
        W[me] = s.r; W[49 + me] = s.x; W[98 + me] = s.y; W[147 + me] = s.z; W[196 + me] = s.xx; W[245 + me] = s.yy; W[294 + me] = s.zz; W[343 + me] = s.xy; W[392 + me] = s.xz; W[441 + me] = s.yz;
    }
    SYNC
    PAR(me, 64) {
        const float w4[4] = {-0.0625f, 0.5625f, 0.5625f, -0.0625f};
        int a = me & 7, b = me >> 3, ha = a & 1, hb = b & 1, at = ((b >> 1) + 1) * 7 + (a >> 1) + 1;
        float g[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        for (int q = hb ? -1 : 0; q <= (hb ? 2 : 0); q++) for (int p = ha ? -1 : 0; p <= (ha ? 2 : 0); p++) {
            float k = (hb ? w4[q + 1] : 1.0f) * (ha ? w4[p + 1] : 1.0f);
            for (int n = 0; n < 10; n++) g[n] += k * W[49 * n + at + 7 * q + p];
        }
        St s = {g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7], g[8], g[9]};
        s = to_finer(s, C, F);
        out[me] = s.r; out[64 + me] = s.x; out[128 + me] = s.y; out[192 + me] = s.z; out[256 + me] = s.xx; out[320 + me] = s.yy; out[384 + me] = s.zz; out[448 + me] = s.xy; out[512 + me] = s.xz; out[576 + me] = s.yz;
    }
}

// how deep a node lies below the faces that have no image
HD int depth_in(const Level& F, const Sym& Y, int i, int j, int k) {
    int e = 1 << 20;
    if (!Y.on[0] && i < e) e = i;
    if (!Y.on[1] && F.NX - 1 - i < e) e = F.NX - 1 - i;
    if (!Y.on[2] && j < e) e = j;
    if (!Y.on[3] && F.NY - 1 - j < e) e = F.NY - 1 - j;
    if (!Y.on[4] && k < e) e = k;
    if (!Y.on[5] && F.NZ - 1 - k < e) e = F.NZ - 1 - k;
    return e;
}
// 4 x 4 nodes of the coarser level, two of its cells inside the finer box's face, each from the 27 finer nodes round it (full weighting).
// Further in the coarser level is not computed.  v: as in `rim_patch`; W: room for 2,430 numbers
HD void band_patch(char* cb, const char* fb, const Level& F, const Level& C, const Sym& Yf, i64 bf, i64 bc, const int* off, int v, float* W) {
    int f = v & 7, pa = (v >> 3) & 255, pb = v >> 11, e = f >> 1, u = e == 0, w = e == 2 ? 1 : 2, N[3] = {F.NX, F.NY, F.NZ}, mid = (f & 1) ? N[e] - 5 : 4;
    if (Yf.on[f]) return;
    PAR(me, 243) {
        int I[3];
        I[e] = mid - 1 + me / 81; I[u] = 8 * pa - 1 + me % 9; I[w] = 8 * pb - 1 + (me / 9) % 9;
        St s = fetch(fb, F, Yf, bf, I[0], I[1], I[2]);
        W[me] = s.r; W[243 + me] = s.x; W[486 + me] = s.y; W[729 + me] = s.z; W[972 + me] = s.xx; W[1215 + me] = s.yy; W[1458 + me] = s.zz; W[1701 + me] = s.xy; W[1944 + me] = s.xz; W[2187 + me] = s.yz;
    }
    SYNC
    PAR(me, 16) {
        int a = me & 3, b = me >> 2, I[3];
        I[e] = mid; I[u] = 8 * pa + 2 * a; I[w] = 8 * pb + 2 * b;
        if (!inside(F, I[0], I[1], I[2]) || depth_in(F, Yf, I[0], I[1], I[2]) < 4) continue;
        float g[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        for (int c = 0; c < 27; c++) {                          // summed along the box's own x, y, z whichever face this is: where the bands of two faces meet, both write
            int o[3] = {c % 3, (c / 3) % 3, c / 9}, p = o[u], q = o[w], r = o[e], at = r * 81 + (2 * b + q) * 9 + 2 * a + p;      // the node, and now the same number to the last bit, whoever is last
            float k = (p == 1 ? 0.5f : 0.25f) * (q == 1 ? 0.5f : 0.25f) * (r == 1 ? 0.5f : 0.25f);
            for (int n = 0; n < 10; n++) g[n] += k * W[243 * n + at];
        }
        St s = {g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7], g[8], g[9]};
        int tile, c;
        locate(C, off[0] + I[0] / 2, off[1] + I[1] / 2, off[2] + I[2] / 2, tile, c);
        put(cb, bc + tile, c, to_coarser(s, F, C));
    }
}

// ---------------------------------------------------------------- the shells
// A shell is a sheet of n1 x n2 material points (i along the span, j along the chord, a1 and a2 cells apart at rest) with a rest
// shape of its own, bending stiffnesses along, across and in twist that vary over it, and muscles that change its rest
// curvature in time.  Its edges are free; points marked as clamped move with the body.
//   bending:  1/2 K |c - R c0|^2, c a second difference (i-1, i, i+1; j-1, j, j+1; the four corners of a cell for twist),
//             c0 the same difference at rest in the point's own frame R, with the muscles' part along the normal;
//   in plane: springs along i, j and both diagonals of every cell.
// Its step is implicit, (m + K) v1 = m v + f + load by conjugate gradients, as long as the fluid's: however stiff a design is it
// stays stable, and what moves faster than the fluid's step is damped out instead of ringing against the exchange.
// Between the sheet and the fluid stand markers, about one a fluid cell: their places are cubic in the points, what they carry
// is bilinear.  A marker has a cover (its area, in cells) and a mass.
#ifndef SHEETS
#define SHEETS 2                                                 // a machine has at most so many
#endif
enum { SN = 256, SF = 41, SS = 6 };                            // points at most; numbers kept a point: fixed, and changing (place, velocity)
enum { R11 = 0, R22 = 3, R12 = 6, K11 = 9, K22, K12, L1, KL1, L2, KL2, LD, LE, KD, MS, MA, ME, FIX, ACT, X00 = ACT + 15 };
struct Shell {
    int on, held, n1, n2, q1, q2, iters, pre;                  // held: 1 if any of its points are moved by the root's drives; markers a cell along i and j; conjugate gradient steps at most; 1 if it has its matrix's inverse at rest (`rested`)
    float a1, a2, tol, omega, ramp;                            // residual at which they stop, relative; beat; steps over which the muscles come on
    float cover;                                               // cover of a full marker (cells^2 of area times the depth of the layer it holds)
    float damp;                                                // drag on the points' own mass, a step (0: none); a stand-in for a fluid where there is none
    float gap, push;                                           // points that come nearer than this are pushed off; how hard, a unit of the masses that meet
    int wall[3];                                               // 1: a mirror stands at x, y, z = 0 and the sheet may not pass it
    float skin;                                                // friction along the sheet, both faces: this times the root of the slip, a unit of area and slip
    float share;                                               // of what its markers give, how much is given: 1/2 for a sheet that stands on both sides of a mirror and so is there twice
    float root[3], e1[3], e2[3];                               // the held rows move as one piece about this point: out along the span, back along the chord
    float flap[5], lead[5];                                    // by so much (radians: steady, cos, sin, cos 2, sin 2): the tip towards the normal, e2 x e1; and, about the span as it then lies, the leading edge
    float fore;                                                // how it takes what a machine's fore and aft are told apart (B[146]): the share of its root's place ahead of the body's middle in how far it stands from it, level; 0 for a machine that has a left and a right side and no more (2026-12-29)
    float side;                                                // which side of its machine it is on, +1 or -1 (whole3.py): how it takes what the two sides are told apart (B[98], B[99]); 0: it is told nothing of its own
    float ground, grip;                                        // 1: a floor stands at z = 0 of the box and no point of the sheet passes it (2026-12-29); what the floor holds a point by along itself, a share of what it bears (Coulomb)
};

struct V3 { float x, y, z; };
HD V3 v3(float x, float y, float z) { V3 a = {x, y, z}; return a; }
HD V3 operator+(V3 a, V3 b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
HD V3 operator-(V3 a, V3 b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
HD V3 operator*(float k, V3 a) { return v3(k * a.x, k * a.y, k * a.z); }
HD float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
HD V3 cross(V3 a, V3 b) { return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
HD V3 unit(V3 a) { float q = dot(a, a); return q > 1e-20f ? (1.0f / sqrtf(q)) * a : v3(0, 0, 0); }
HD V3 at(const float* a, int n) { return v3(a[n], a[SN + n], a[2 * SN + n]); }
HD void set(float* a, int n, V3 v) { a[n] = v.x; a[SN + n] = v.y; a[2 * SN + n] = v.z; }
HD V3 frame(V3 e1, V3 e2, V3 n, float a, float b, float c) { return a * e1 + b * e2 + c * n; }

// where in a body's numbers each thing lies (the text before `BN` says what each is).  A name with more than one number has them from its place on:
// B_AT, B_VEL, B_OFF, B_OWED, B_RATE, B_OWED_TURN three each; B_QUAT four (a vector and a scalar less one); B_SUMS three (pitch, speed ahead, speed upward);
// B_RING 20 x 3; B_SUMS_SIDE two (roll, speed to the side); B_RING_SIDE 20 x 2.  Python takes these from here (`layout3`).
enum { B_AT = 0, B_VEL = 3, B_SPIN = 6, B_ANGLE = 7, B_OFF = 8, B_OWED = 11, B_SINCE = 14, B_FAST = 15, B_QUAT = 16, B_RATE = 20, B_OWED_TURN = 23, B_TURNS = 26, B_SHIFT = 27, B_WIDER = 28, B_PART = 29, B_SUMS = 30, B_RING_AT = 33, B_ASK_SHIFT = 34, B_ASK_WIDER = 35, B_PARTS = 36, B_RING = 37, B_SUM_STEPS = 97, B_SHIFT_APART = 98, B_WIDER_APART = 99, B_SUMS_SIDE = 100, B_ASK_APART = 102, B_BORE = 103, B_BORE_ALL = 104, B_RING_SIDE = 105, B_WAKE = 145, B_WIDER_FORE = 146, B_ASK_FORE = 147 };
// what a drive does at time t: five numbers, `by` places apart, that come on over the ramp
HD float beat(const float* q, int by, const Shell& H, float t) {
    float r = t >= H.ramp ? 1.0f : t <= 0 ? 0.0f : 0.5f - 0.5f * cosf(3.14159265f * t / H.ramp), w = H.omega * t;
    return r * (q[0] + q[by] * cosf(w) + q[2 * by] * sinf(w) + q[3 * by] * cosf(2 * w) + q[4 * by] * sinf(2 * w));
}
// the muscles: change of the rest curvature (times a^2, the spacing) in component c = 0 (along i), 1 (along j), 2 (twist)
HD float muscle(const float* P, int n, int c, const Shell& H, float t) { return beat(P + (ACT + 5 * c) * SN + n, SN, H, t); }
// what the drives of sheet H are asked for beside their beat: what the whole machine is told and, one way on one side and the other way on the
// other, what its two sides are told apart.  By how many radians the middle of its flap is shifted; by what share it beats wider
HD float shifted(const Shell& H, const float* B) { return B[B_SHIFT] + H.side * B[B_SHIFT_APART]; }
HD float wider(const Shell& H, const float* B) { return B[B_WIDER] + H.side * B[B_WIDER_APART] + H.fore * B[B_WIDER_FORE]; }
// the same as its body is asked to beat wider or narrower (B[B_WIDER], as `held` takes it for a flap at the root): what a machine is told reaches
// every drive a sheet has, not the root's alone (2026-12-28: told to beat wider in water, a sheet that swims by its muscles took no notice)
HD float flexed(const float* P, int n, int c, const Shell& H, float t, const float* B) { return (1.0f + wider(H, B)) * muscle(P, n, c, H, t - B[B_WAKE]); }
HD V3 about(V3 q, V3 a, float w) { float c = cosf(w), s = sinf(w); return c * q + s * cross(a, q) + ((1 - c) * dot(a, q)) * a; }
// numbers of a body: its place (3) and its velocity (3) in its box, its rate of turn about z and its angle; how far it stands from where it was at rest in its box (3),
// the momentum that is owed it (3), steps since it was let go, 1 if it went too fast to be followed (`body_step`);
// and of one that is free to turn (2026-12-26): its attitude, a unit quaternion's vector (3) and its scalar less one (so that zeros are no turn at all);
// its rate of turn, radians a step, about the box's axes (3); the moment of momentum about its own middle that is owed it (3); 1 if it may turn at all
//   QN: numbers of `q` a design;  SNN: of `sn` a sheet (6 x 6 and the sheet's mass times where it is from the body);  LN: of `last`;  AN: of `acc`
// and what its drives are asked for beside their beat (2026-12-26; `steer`): the middle of every held sheet's flap is shifted by [27] radians,
// and the flap is [28] more than one times what its table has
// [29 ..]: what `steer` keeps: of the part of a beat it is in (how far in, and the sums of its pitch, its speed ahead and upward; [97] the steps
// summed), where it writes next in its ring, what it asks for (shift, widening), how many parts it has read; [37 ..]: the ring, 20 parts' means of the three
// [98], [99]: what the two sides of a whole machine are told apart (2026-12-28; whole3.py): a sheet's shift is [27] + side x [98], its widening [28] + side x [99]
// (`Shell.side`: +1, -1, or 0 for a sheet that is on neither side; `machine3.Batch.ask` writes them, and `steer` the widening [99] of a machine that
// is given a hold on its roll)
// [100], [101]: `steer`'s sums of its roll and of its speed to the side in the part of a beat it is in; [102]: the widening apart it asks for;
// [103]: what a floor bore of the body in its last step (`body_step`), [104]: in all its steps;
// [105 ..]: its ring of those two, 20 parts' means (2026-12-29)
// [145]: the step its drives wake at (2026-12-29): they take the time since then for theirs, so until then they stand as the machine is built
// (flap, lead and muscles nought) and come on from there over their ramp, as they do from a run's first step.  Nought: from the first step.
// `machine3.Batch.wake` writes it: a machine set on a floor lies there asleep before it is told anything (`trial3.landed`)
// [146]: by how much the flaps of what stands ahead of the body's middle are wider, and of what stands behind it narrower (a sheet's widening
// is [28] + side x [99] + fore x [146]); [147]: what `steer` asks of that, for a machine that holds its pitch so (q[46]): one whose sheets
// stand round its up, which a shifted flap does not pitch (2026-12-29, the user: a machine that can only push upward goes anywhere by leaning)
enum { BN = 148, QN = 47, SNN = 39, LN = 15, AN = 27 };
HD float since(const float* B, float t) { return t - B[B_WAKE]; }
HD float slope(const float* sn, int s, int k) { return sn[SNN * s + 6 * (k / 3) + k % 3]; }          // of sheet s, what it takes along row k % 3 for the body's going along k / 3
HD int turns(const float* B) { return B[B_TURNS] > 0.5f; }
HD V3 leant(const float* q, V3 x) { float c = cosf(q[40]), s = sinf(q[40]); return v3(c * x.x - s * x.z, x.y, s * x.x + c * x.z); }      // an axis of the body's own, in the box as the body is built
HD V3 attitude(const float* B, V3 x) { V3 u = v3(B[B_QUAT], B[B_QUAT + 1], B[B_QUAT + 2]), t = 2.0f * cross(u, x); return x + (1.0f + B[B_QUAT + 3]) * t + cross(u, t); }
HD V3 spun(V3 x, V3 w) { float a = sqrtf(dot(w, w)); return a > 0.0f ? about(x, (1.0f / a) * w, a) : x; }                    // x turned by w: about its line, by its length
// where a held point stands at the end of the step to time t, by its place at rest.  B: the body (it may turn about z, from time 0 on)
HD V3 held(const Shell& H, const float* P, int n, const float* B, float t) {
    V3 o = v3(H.root[0], H.root[1], H.root[2]), q = at(P + X00 * SN, n), x = q - o;
    float f = beat(H.flap, 1, H, since(B, t)), l = beat(H.lead, 1, H, since(B, t));
    const float more = wider(H, B), shift = shifted(H, B);
    if (shift != 0.0f || more != 0.0f) f = (1.0f + more) * f + shift;
    if (f != 0.0f || l != 0.0f) q = o + about(about(x, v3(H.e1[0], H.e1[1], H.e1[2]), l), v3(H.e2[0], H.e2[1], H.e2[2]), f);
    if (B[B_SPIN] != 0.0f) { V3 b = v3(B[B_AT] - B[B_OFF], B[B_AT + 1] - B[B_OFF + 1], B[B_AT + 2] - B[B_OFF + 2]); q = b + about(q - b, v3(0, 0, 1), B[B_SPIN] * t); }
    if (turns(B)) { V3 b = v3(B[B_AT] - B[B_OFF], B[B_AT + 1] - B[B_OFF + 1], B[B_AT + 2] - B[B_OFF + 2]); q = b + spun(attitude(B, q - b), v3(B[B_RATE], B[B_RATE + 1], B[B_RATE + 2])); }      // as the body will stand at the step's end
    return q + v3(B[B_OFF] + B[B_VEL], B[B_OFF + 1] + B[B_VEL + 1], B[B_OFF + 2] + B[B_VEL + 2]);
}

// second differences of A at point n: along i, along j, over the cell n is the first corner of (zero where the sheet ends).  Differences
// of neighbours first: those are exact, where the sum of two places far from the origin is not (so no compiler may regroup them)
HD void second(const float* A, int n, int i, int j, int n1, int n2, V3& c, V3& d, V3& e) {
    V3 x = at(A, n), z = v3(0, 0, 0);
    c = i > 0 && i < n1 - 1 ? (at(A, n + n2) - x) - (x - at(A, n - n2)) : z;
    d = j > 0 && j < n2 - 1 ? (at(A, n + 1) - x) - (x - at(A, n - 1)) : z;
    e = i < n1 - 1 && j < n2 - 1 ? (at(A, n + n2 + 1) - at(A, n + n2)) - (at(A, n + 1) - x) : z;
}
// the force of the moments M (nine numbers a point) on point n: minus the transpose of `second`
HD V3 undo(const float* M, int n, int i, int j, int n1, int n2) {
    const float *Mj = M + 3 * SN, *Mk = M + 6 * SN;
    V3 f = 2.0f * at(M, n) + 2.0f * at(Mj, n) - at(Mk, n);
    if (i > 0) f = f - at(M, n - n2) + at(Mk, n - n2);
    if (i < n1 - 1) f = f - at(M, n + n2);
    if (j > 0) f = f - at(Mj, n - 1) + at(Mk, n - 1);
    if (j < n2 - 1) f = f - at(Mj, n + 1);
    if (i > 0 && j > 0) f = f - at(Mk, n - n2 - 1);
    return f;
}
// spring q = 0 .. 7 of point n: the point at its other end (-1: none), its length at rest and its stiffness
HD int spring(const float* P, int q, int n, int i, int j, int n1, int n2, float& l0, float& k) {
    int di = q == 0 || q == 4 || q == 5 ? 1 : q == 1 || q == 6 || q == 7 ? -1 : 0, dj = q == 2 || q == 4 || q == 6 ? 1 : q == 3 || q == 5 || q == 7 ? -1 : 0;
    int a = i + di, b = j + dj;
    if (a < 0 || b < 0 || a >= n1 || b >= n2) return -1;
    int cell = (di < 0 ? a : i) * n2 + (dj < 0 ? b : j);
    l0 = P[(q < 2 ? L1 : q < 4 ? L2 : di == dj ? LD : LE) * SN + cell];
    k = P[(q < 2 ? KL1 : q < 4 ? KL2 : KD) * SN + cell];
    return a * n2 + b;
}

// The frame a rest shape is laid down in: e1 along A, nn across B and A, e2 = nn x e1.  The points that make A and B carry it, and it turns
// as they move: ia = 1 / |A|, b1 = B . e1 and ib2 = 1 / (B . e2) say by how much (`turned`)
struct Frame { V3 e1, e2, nn; float ia, b1, ib2; };
HD Frame frame_of(V3 A, V3 B) {
    Frame f;
    f.e1 = unit(A); f.nn = unit(cross(B, A)); f.e2 = cross(f.nn, f.e1);
    float a = dot(A, A), b = dot(B, f.e2);
    f.ia = a > 1e-20f ? 1.0f / sqrtf(a) : 0.0f; f.b1 = dot(B, f.e1); f.ib2 = b * b > 1e-20f ? 1.0f / b : 0.0f;
    return f;
}
// the frame at point n: A from the point below to the point above along the span, B from side to side along the chord (normal = chord x span)
HD Frame frame_at(const float* X, int n, int i, int j, int n1, int n2) {
    int up = i < n1 - 1 ? n + n2 : n, dn = i > 0 ? n - n2 : n, ri = j < n2 - 1 ? n + 1 : n, le = j > 0 ? n - 1 : n;
    return frame_of(at(X, up) - at(X, dn), at(X, ri) - at(X, le));
}
// the frame of the cell that n is the first corner of (the twist is laid down in it): A and B are the sums of its two sides either way
HD Frame frame_in(const float* X, int n, int n2) {
    V3 x = at(X, n), xu = at(X, n + n2), xr = at(X, n + 1), xx = at(X, n + n2 + 1);
    return frame_of(xu + xx - x - xr, xr + xx - x - xu);
}
// the small turn (a vector) of a frame whose A changes by dA and whose B by dB
HD V3 turned(const Frame& f, V3 dA, V3 dB) {
    float t2 = -f.ia * dot(f.nn, dA), t3 = f.ia * dot(f.e2, dA), t1 = f.ib2 * (dot(f.nn, dB) + f.b1 * t2);
    return t1 * f.e1 + t2 * f.e2 + t3 * f.nn;
}
// and the transpose of that: a moment T on the frame is the same work as gA on A and gB on B, for every move
HD void carried(const Frame& f, V3 T, V3& gA, V3& gB) {
    float t1 = f.ib2 * dot(T, f.e1);
    gA = f.ia * (dot(T, f.nn) * f.e2 - (t1 * f.b1 + dot(T, f.e2)) * f.nn);
    gB = t1 * f.nn;
}
// a rest second difference r (along e1, along e2, out of the sheet; the muscle adds to the last) as it lies in the frame now
HD V3 laid(const Frame& f, const float* r, float act) { return frame(f.e1, f.e2, f.nn, r[0], r[SN], r[2 * SN] + act); }
// What the turning of the frames gives point n.  Each moment in M pulls its second difference towards a rest shape that is laid in a frame, and
// the points that carry that frame feel it turn: the moment (moment x rest shape) of every frame that n helps to carry, as forces (`carried`).
// With this the elastic force is the slope of one energy, the sum of K |second difference - rest shape|^2 / 2 and the springs, and does no
// work round a closed path.  Without it (until 2026-12-23) the forces of a bent sheet had a moment left over, and a sheet that was turned
// while its bend changed was given energy by nothing: round one beat, 1.5 to 30 times the energy of the bend itself (hawkmoth)
HD V3 carry(const Shell& H, const float* P, const float* X, const float* act, const float* M, int n, int i, int j) {
    const int n1 = H.n1, n2 = H.n2;
    V3 f = v3(0, 0, 0), gA, gB;
    for (int q = 0; q < 5; q++) {                               // the frames of the points above, below and beside, and its own where the sheet ends
        int p = n, sA = 0, sB = 0;
        if (q == 0) { if (i == 0) continue; p = n - n2; sA = 1; }
        else if (q == 1) { if (i == n1 - 1) continue; p = n + n2; sA = -1; }
        else if (q == 2) { if (j == 0) continue; p = n - 1; sB = 1; }
        else if (q == 3) { if (j == n2 - 1) continue; p = n + 1; sB = -1; }
        else { sA = (i == n1 - 1) - (i == 0); sB = (j == n2 - 1) - (j == 0); if (!sA && !sB) continue; }
        Frame fr = frame_at(X, p, p / n2, p % n2, n1, n2);
        carried(fr, cross(at(M, p), laid(fr, P + R11 * SN + p, act[p])) + cross(at(M + 3 * SN, p), laid(fr, P + R22 * SN + p, act[SN + p])), gA, gB);
        f = f - (float)sA * gA - (float)sB * gB;
    }
    for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) {   // the frames of the cells it is a corner of
        if (i - a < 0 || j - b < 0 || i - a >= n1 - 1 || j - b >= n2 - 1) continue;
        int p = n - a * n2 - b;
        Frame fr = frame_in(X, p, n2);
        carried(fr, cross(at(M + 6 * SN, p), laid(fr, P + R12 * SN + p, act[2 * SN + p])), gA, gB);
        f = f - (a ? 1.0f : -1.0f) * gA - (b ? 1.0f : -1.0f) * gB;
    }
    return f;
}

// the elastic force F on every point from the places X and the muscles' state: minus the slope of the energy.  M: room for nine numbers a point
HD void elastic(const Shell& H, const float* P, const float* X, float* M, float* F, const float* act) {
    const int n1 = H.n1, n2 = H.n2, N = n1 * n2;
    PAR(n, N) {
        int j = n % n2, i = n / n2;
        V3 c, d, e;
        Frame f = frame_at(X, n, i, j, n1, n2);
        second(X, n, i, j, n1, n2, c, d, e);
        if (i > 0 && i < n1 - 1) c = P[K11 * SN + n] * (c - laid(f, P + R11 * SN + n, act[n]));
        if (j > 0 && j < n2 - 1) d = P[K22 * SN + n] * (d - laid(f, P + R22 * SN + n, act[SN + n]));
        if (i < n1 - 1 && j < n2 - 1) e = P[K12 * SN + n] * (e - laid(frame_in(X, n, n2), P + R12 * SN + n, act[2 * SN + n]));
        set(M, n, c); set(M + 3 * SN, n, d); set(M + 6 * SN, n, e);
    }
    SYNC
    PAR(n, N) {
        int j = n % n2, i = n / n2;
        V3 x = at(X, n), f = undo(M, n, i, j, n1, n2) + carry(H, P, X, act, M, n, i, j);
        for (int q = 0; q < 8; q++) {
            float l0, k;
            int o = spring(P, q, n, i, j, n1, n2, l0, k);
            if (o < 0) continue;
            V3 d = at(X, o) - x;
            float l = ROOT(d.x * d.x + d.y * d.y + d.z * d.z);
            if (l > 1e-6f) f = f + (k * (l - l0) / l) * d;
        }
        set(F, n, f);
    }
    SYNC
}
// K v: how the elastic force falls with a move v.  The second differences change and the frames turn (so a bent sheet that turns as a whole
// keeps its force with it, within the step); what the moments themselves would add is left out, so that K is never negative.  Springs pull
// along themselves, and across only when taut
HD void stiff(const Shell& H, const float* P, const float* X, const float* act, const float* v, float* M, float* Kv) {
    const int n1 = H.n1, n2 = H.n2, N = n1 * n2;
    PAR(n, N) {
        int j = n % n2, i = n / n2, up = i < n1 - 1 ? n + n2 : n, dn = i > 0 ? n - n2 : n, ri = j < n2 - 1 ? n + 1 : n, le = j > 0 ? n - 1 : n;
        V3 c, d, e, z = v3(0, 0, 0);
        second(v, n, i, j, n1, n2, c, d, e);
        Frame f = frame_at(X, n, i, j, n1, n2);
        V3 th = turned(f, at(v, up) - at(v, dn), at(v, ri) - at(v, le));
        c = i > 0 && i < n1 - 1 ? P[K11 * SN + n] * (c - cross(th, laid(f, P + R11 * SN + n, act[n]))) : z;
        d = j > 0 && j < n2 - 1 ? P[K22 * SN + n] * (d - cross(th, laid(f, P + R22 * SN + n, act[SN + n]))) : z;
        if (i < n1 - 1 && j < n2 - 1) {
            Frame g = frame_in(X, n, n2);
            V3 y = at(v, n), yu = at(v, n + n2), yr = at(v, n + 1), yy = at(v, n + n2 + 1);
            e = P[K12 * SN + n] * (e - cross(turned(g, yu + yy - y - yr, yr + yy - y - yu), laid(g, P + R12 * SN + n, act[2 * SN + n])));
        } else e = z;
        set(M, n, c); set(M + 3 * SN, n, d); set(M + 6 * SN, n, e);
    }
    SYNC
    PAR(n, N) {
        int j = n % n2, i = n / n2;
        V3 x = at(X, n), y = at(v, n), f = undo(M, n, i, j, n1, n2) + carry(H, P, X, act, M, n, i, j);
        for (int q = 0; q < 8; q++) {
            float l0, k;
            int o = spring(P, q, n, i, j, n1, n2, l0, k);
            if (o < 0) continue;
            V3 d = at(X, o) - x, w = at(v, o) - y;
            float l2 = dot(d, d) + 1e-12f, l = sqrtf(l2), g = l > l0 ? (l - l0) / l : 0.0f;
            f = f + (k * g) * w + (k * (1.0f - g) * dot(d, w) / l2) * d;
        }
        set(Kv, n, v3(-f.x, -f.y, -f.z));
    }
    SYNC
}
// the sum of 256 numbers, the same in every thread (also from the first 256 places of T itself).  T: room for 272 numbers
HD float gather(const float* A, float* T) {
    PAR(g, 16) { float q = 0; for (int n = 0; n < 16; n++) q += A[16 * g + n]; T[SN + g] = q; }
    SYNC
    float q = 0;
    for (int g = 0; g < 16; g++) q += T[SN + g];
    SYNC
    return q;
}
// the sum over the points of a . b, the same number in every thread.  T: room for 272 numbers
HD float inner(const float* A, const float* B, int N, float* T) {
    PAR(n, SN) T[n] = n < N ? dot(at(A, n), at(B, n)) : 0.0f;
    SYNC
    PAR(g, 16) { float q = 0; for (int n = 0; n < 16; n++) q += T[16 * g + n]; T[SN + g] = q; }
    SYNC
    float q = 0;
    for (int g = 0; g < 16; g++) q += T[SN + g];
    SYNC
    return q;
}

// where a deposit or a reading at node (i, j, k) of the box goes: into the box through its images.  R: vector there = R vector here
HD int into(const Level& L, const Sym& Y, int& i, int& j, int& k, float* R) {
    for (int p = 0; p < 9; p++) R[p] = p % 4 == 0;
    for (int turn = 0; turn < 3; turn++) {
        int f = i < 0 ? 0 : i >= L.NX ? 1 : j < 0 ? 2 : j >= L.NY ? 3 : k < 0 ? 4 : k >= L.NZ ? 5 : -1;
        if (f < 0) return 1;
        if (!Y.on[f]) return 0;
        const int* S = Y.S[f];
        int a = S[0] * i + S[1] * j + S[2] * k + Y.t[f][0], b = S[3] * i + S[4] * j + S[5] * k + Y.t[f][1], d = S[6] * i + S[7] * j + S[8] * k + Y.t[f][2];
        float B[B_OFF + 1];
        for (int p = 0; p < 3; p++) for (int q = 0; q < 3; q++) B[3 * p + q] = S[3 * p] * R[q] + S[3 * p + 1] * R[3 + q] + S[3 * p + 2] * R[6 + q];
        for (int p = 0; p < 9; p++) R[p] = B[p];
        i = a; j = b; k = d;
    }
    return inside(L, i, j, k);
}
HD V3 turn(const float* R, V3 v) { return v3(R[0] * v.x + R[1] * v.y + R[2] * v.z, R[3] * v.x + R[4] * v.y + R[5] * v.z, R[6] * v.x + R[7] * v.y + R[8] * v.z); }
HD V3 back(const float* R, V3 v) { return v3(R[0] * v.x + R[3] * v.y + R[6] * v.z, R[1] * v.x + R[4] * v.y + R[7] * v.z, R[2] * v.x + R[5] * v.y + R[8] * v.z); }

// the velocity of a node, and an impulse (a unit of the node's mass) given to it.  Packed, the three velocities are whole numbers in
// one word of 64 bits, so that impulses add up to the same whatever their order
#if PACK
HD V3 vel(const char* buf, i64 tile, int c) {
    unsigned long long w = ((const unsigned long long*)(buf + tile * TILE_BYTES))[c];
    const float k = 1.0f / 2097152.0f;
    return v3((float)((int)(w & 0x1fffff) - 1048576) * k, (float)((int)((w >> 21) & 0x1fffff) - 1048576) * k, (float)((int)((w >> 42) & 0x1fffff) - 1048576) * k);
}
HD float mass_at(const char* buf, i64 tile, int c) { return 1.0f + ((const float*)(buf + tile * TILE_BYTES + 8 * NC))[c]; }
HD void nudge(char* buf, i64 tile, int c, V3 v) {
    i64 d = (i64)iround(v.x * 2097152.0f) + ((i64)iround(v.y * 2097152.0f) << 21) + ((i64)iround(v.z * 2097152.0f) << 42);
    addl((i64*)(buf + tile * TILE_BYTES) + c, d);
}
#else
HD V3 vel(const char* buf, i64 tile, int c) { const float* b = (const float*)(buf + tile * TILE_BYTES) + c; return v3(b[NC], b[2 * NC], b[3 * NC]); }
HD float mass_at(const char* buf, i64 tile, int c) { return 1.0f + ((const float*)(buf + tile * TILE_BYTES))[c]; }
HD void nudge(char* buf, i64 tile, int c, V3 v) { float* b = (float*)(buf + tile * TILE_BYTES) + c; addf(b + NC, v.x); addf(b + 2 * NC, v.y); addf(b + 3 * NC, v.z); }
#endif

// an impulse p at x, on the eight nodes around it.  Returns 0 if some of it falls outside the box
// (SEA, where water and air stand in one box (cross3.h) and a node may weigh a thousandth of the next: each node takes by its weight, so that
// all eight gain the same velocity; in a fluid of one density that is the same as without.  A node of no mass takes nothing.)
HD int deposit(const Level& L, const Sym& Y, i64 base, char* buf, V3 x, V3 p) {
    int i0 = (int)floorf(x.x), j0 = (int)floorf(x.y), k0 = (int)floorf(x.z), ok = 1;
    float a = x.x - i0, b = x.y - j0, c = x.z - k0;
#ifdef SEA
    float heavy = 0.0f, all = 0.0f;
    for (int o = 0; o < 8; o++) {
        int i = i0 + (o & 1), j = j0 + ((o >> 1) & 1), k = k0 + (o >> 2), tile, q;
        float g = ((o & 1) ? a : 1 - a) * (((o >> 1) & 1) ? b : 1 - b) * ((o >> 2) ? c : 1 - c), R[9];
        if (g <= 0.0f || !into(L, Y, i, j, k, R) || on_rim(L, Y, i, j, k)) continue;
        locate(L, i, j, k, tile, q);
        heavy += g * mass_at(buf, base + tile, q); all += g;
    }
    const float light = heavy > 0.0f ? all / heavy : 0.0f;
#endif
    for (int o = 0; o < 8; o++) {
        int i = i0 + (o & 1), j = j0 + ((o >> 1) & 1), k = k0 + (o >> 2), tile, q;
        float g = ((o & 1) ? a : 1 - a) * (((o >> 1) & 1) ? b : 1 - b) * ((o >> 2) ? c : 1 - c), R[9];
        if (g <= 0.0f) continue;
        if (!into(L, Y, i, j, k, R) || on_rim(L, Y, i, j, k)) { ok = 0; continue; }
        V3 v = g * turn(R, p);
        locate(L, i, j, k, tile, q);
#ifdef SEA
        float im = mass_at(buf, base + tile, q) > 0.0f ? light : 0.0f;
#else
        float im = 1.0f / mass_at(buf, base + tile, q);
#endif
        nudge(buf, base + tile, q, im * v);
        // a node on a plane of images also gets what the image leaves there
        int I[3] = {i, j, k};
        for (int s = 1; s < 8; s++) {
            int J[3] = {i, j, k}, use = 1;
            V3 w = v;
            for (int e = 0; e < 3; e++) if ((s >> e) & 1) {
                if (!(Y.half[e] && I[e] == 0)) { use = 0; break; }
                const int* S = Y.S[2 * e];
                int A[3];
                for (int r = 0; r < 3; r++) A[r] = S[3 * r] * J[0] + S[3 * r + 1] * J[1] + S[3 * r + 2] * J[2] + Y.t[2 * e][r];
                w = v3(S[0] * w.x + S[1] * w.y + S[2] * w.z, S[3] * w.x + S[4] * w.y + S[5] * w.z, S[6] * w.x + S[7] * w.y + S[8] * w.z);
                J[0] = A[0]; J[1] = A[1]; J[2] = A[2];
            }
            if (use && inside(L, J[0], J[1], J[2])) { locate(L, J[0], J[1], J[2], tile, q); nudge(buf, base + tile, q, im * w); }
        }
    }
    return ok;
}
// the fluid's velocity at x  (SEA: each node counts by its weight, as it takes in `deposit`)
HD V3 sample(const Level& L, const Sym& Y, i64 base, const char* buf, V3 x) {
    int i0 = (int)floorf(x.x), j0 = (int)floorf(x.y), k0 = (int)floorf(x.z);
    float a = x.x - i0, b = x.y - j0, c = x.z - k0;
    V3 u = v3(0, 0, 0);
#ifdef SEA
    float heavy = 0.0f, all = 0.0f;
#endif
    for (int o = 0; o < 8; o++) {
        int i = i0 + (o & 1), j = j0 + ((o >> 1) & 1), k = k0 + (o >> 2), tile, q;
        float g = ((o & 1) ? a : 1 - a) * (((o >> 1) & 1) ? b : 1 - b) * ((o >> 2) ? c : 1 - c), R[9];
        if (g <= 0.0f || !into(L, Y, i, j, k, R)) continue;
        locate(L, i, j, k, tile, q);
#ifdef SEA
        float m = g * mass_at(buf, base + tile, q);
        heavy += m; all += g;
        u = u + m * back(R, vel(buf, base + tile, q));
#else
        u = u + g * back(R, vel(buf, base + tile, q));
#endif
    }
#ifdef SEA
    return heavy > 0.0f ? (all / heavy) * u : v3(0, 0, 0);
#else
    return u;
#endif
}

// marker p of a shell: its cell's corner point, the place in the cell, and the cubic and linear weights
struct Mark { int i, j; float f, g; };
HD Mark mark(const Shell& H, int p) {
    int m2 = (H.n2 - 1) * H.q2, a = p / m2, b = p - a * m2;
    Mark k;
    k.i = a / H.q1; k.j = b / H.q2;
    k.f = ((float)(a - k.i * H.q1) + 0.5f) / H.q1; k.g = ((float)(b - k.j * H.q2) + 0.5f) / H.q2;
    return k;
}
HD void cubic(float f, float* w) {
    float f2 = f * f, f3 = f2 * f;
    w[0] = -0.5f * f + f2 - 0.5f * f3; w[1] = 1 - 2.5f * f2 + 1.5f * f3; w[2] = 0.5f * f + 2 * f2 - 1.5f * f3; w[3] = -0.5f * f2 + 0.5f * f3;
}
HD V3 place(const Shell& H, const float* X, const Mark& k) {
    float a[4], b[4];
    cubic(k.f, a); cubic(k.g, b);
    if (k.i == 0) { a[1] += 2 * a[0]; a[2] -= a[0]; a[0] = 0; }              // past an edge the sheet goes on straight
    if (k.i == H.n1 - 2) { a[2] += 2 * a[3]; a[1] -= a[3]; a[3] = 0; }
    if (k.j == 0) { b[1] += 2 * b[0]; b[2] -= b[0]; b[0] = 0; }
    if (k.j == H.n2 - 2) { b[2] += 2 * b[3]; b[1] -= b[3]; b[3] = 0; }
    V3 x = v3(0, 0, 0);
    for (int p = 0; p < 4; p++) if (a[p] != 0.0f) for (int q = 0; q < 4; q++) if (b[q] != 0.0f) x = x + (a[p] * b[q]) * at(X, (k.i + p - 1) * H.n2 + k.j + q - 1);
    return x;
}
// the sheet's normal at a marker
HD V3 normal(const Shell& H, const float* X, const Mark& k) {
    int n = k.i * H.n2 + k.j;
    V3 a = at(X, n), b = at(X, n + 1), c = at(X, n + H.n2), d = at(X, n + H.n2 + 1);
    return unit(cross((1 - k.f) * (b - a) + k.f * (d - c), (1 - k.g) * (c - a) + k.g * (d - b)));
}
HD V3 bilinear(const Shell& H, const float* A, const Mark& k) {
    int n = k.i * H.n2 + k.j;
    return ((1 - k.f) * (1 - k.g)) * at(A, n) + ((1 - k.f) * k.g) * at(A, n + 1) + (k.f * (1 - k.g)) * at(A, n + H.n2) + (k.f * k.g) * at(A, n + H.n2 + 1);
}


// The exchange between sheet and fluid.  When the populations have arrived, the fluid at a marker moves at u.  Across the sheet the two
// are to move together; along it the fluid slides past and only rubs, as hard as the laminar layer does that a cell is much too coarse
// to show (held fast along the sheet as well, the fluid takes on a layer some cells thick, and a plate at 4 degrees loses two thirds of
// its lift).  With n the normal, a = OVER x cover and b = skin x root of the slip x cover, but at most a, a marker's exchange is
//     E = (a - b) n n' + b,
// and the sheet is moved together with the layers of fluid that hang on its markers:
//     (m + E + K) v1 = m v + E u + f(x) + contact,       x1 = x + v1,
// and the fluid is given E (v1 - u), marker by marker; what one gains the other loses.  The layers are in the sheet's own step, with the
// fluid's velocity of this very moment, so a sheet with no mass is as stable as a heavy one.  Seen over the step the fluid at the sheet
// moves at the mean of before and after: a pressure jump p lets about (1 / OVER - 1/2) p / rho through.
#ifndef OVER
#define OVER 1.5f
#endif

HD float heavy(const Shell& H, const float* P, int n) { return (P[MS * SN + n] + P[ME * SN + n]) * (1.0f + H.damp); }
// a symmetric matrix a point, kept as xx, yy, zz, xy, xz, yz
HD V3 sym(const float* S, int n, V3 v) {
    float a = S[3 * SN + n], b = S[4 * SN + n], c = S[5 * SN + n];
    return v3(S[n] * v.x + a * v.y + b * v.z, a * v.x + S[SN + n] * v.y + c * v.z, b * v.x + c * v.y + S[2 * SN + n] * v.z);
}
// the inverse of one: S and I are xx, yy, zz, xy, xz, yz
HD void invert(const float* S, float* I) {
    float a = S[1] * S[2] - S[5] * S[5], b = S[4] * S[5] - S[3] * S[2], c = S[3] * S[5] - S[4] * S[1], g = 1.0f / (S[0] * a + S[3] * b + S[4] * c);
    I[0] = g * a; I[1] = g * (S[0] * S[2] - S[4] * S[4]); I[2] = g * (S[0] * S[1] - S[3] * S[3]); I[3] = g * b; I[4] = g * c; I[5] = g * (S[3] * S[4] - S[0] * S[5]);
}
// What a residual r of the sheet's step is taken for, before the next search direction is made of it: z.
// pre [3 SN][3 SN] (index c SN + n) is the inverse of the step's matrix m + E + K at rest, each point's three numbers along its own frame
// (`machine3.Sheet.inverse`), and A [6][SN] holds e1 and the normal that every point carries now.  r is read in those frames, multiplied,
// and laid back: the matrix goes with the sheet as it turns and bends as a whole, so this stays close to its true inverse (its
// eigenvalues times the matrix's lie between 0.7 and 1.5 on the eleven starts' sheets through a beat), and the conjugate gradients end
// in two to six steps however stiff a point is.  Without pre: each point's own 3 x 3 part inverted, S [6][SN] in A's place, which took
// 250 to 1,000 steps on a stiff sheet in water at 72 cells.  M: room for six numbers a point.
HD void rested(const float* pre, const float* A, const float* r, float* M, float* z, int N) {
    if (!pre) {
        PAR(n, N) set(z, n, sym(A, n, at(r, n)));
        SYNC
        return;
    }
    PAR(n, N) { V3 e1 = at(A, n), nn = at(A + 3 * SN, n), q = at(r, n); set(M, n, v3(dot(e1, q), dot(cross(nn, e1), q), dot(nn, q))); }
    SYNC
    PAR(n, N) {
        float a[3];
        for (int c = 0; c < 3; c++) {
            const float* row = pre + (i64)(c * SN + n) * (3 * SN);
            float s = 0.0f;
            for (int d = 0; d < 3; d++) for (int o = 0; o < N; o++) s += row[d * SN + o] * M[d * SN + o];
            a[c] = s;
        }
        set(M + 3 * SN, n, v3(a[0], a[1], a[2]));
    }
    SYNC
    PAR(n, N) { V3 e1 = at(A, n), nn = at(A + 3 * SN, n), q = at(M + 3 * SN, n); set(z, n, q.x * e1 + q.y * cross(nn, e1) + q.z * nn); }
    SYNC
}
// what the layers of fluid that the sheet carries add to a point's momentum when the points move at v.  A layer hangs on a marker, not on
// the points: between a point and its neighbours it is shared as the markers' weights share it.  Put on the points alone it would hold a
// turning sheet back, by more than the flow itself does.  E: four matrices a point, with itself, with the next along i and along j, and
// across the cell it is the first corner of (the same for both diagonals)
enum { SE = 24 };
HD V3 layer(const Shell& H, const float* E, const float* v, int n) {
    const int n1 = H.n1, n2 = H.n2, j = n % n2, i = n / n2;
    const float *a = E + 6 * SN, *b = E + 12 * SN, *c = E + 18 * SN;
    V3 y = sym(E, n, at(v, n));
    if (i < n1 - 1) { y = y + sym(a, n, at(v, n + n2)); if (j < n2 - 1) y = y + sym(c, n, at(v, n + n2 + 1)); if (j > 0) y = y + sym(c, n - 1, at(v, n + n2 - 1)); }
    if (i > 0) { y = y + sym(a, n - n2, at(v, n - n2)); if (j < n2 - 1) y = y + sym(c, n - n2, at(v, n - n2 + 1)); if (j > 0) y = y + sym(c, n - n2 - 1, at(v, n - n2 - 1)); }
    if (j < n2 - 1) y = y + sym(b, n, at(v, n + 1));
    if (j > 0) y = y + sym(b, n - 1, at(v, n - 1));
    return y;
}
// the four matrices of point n from the markers of the cells around it.  ns [4][stride]: a marker's normal and its b
HD void share_out(const Shell& H, const float* mk, const float* ns, int stride, int n, float* E) {
    const int n1 = H.n1, n2 = H.n2, i = n / n2, j = n % n2;
    float S[SE];
    for (int q = 0; q < SE; q++) S[q] = 0.0f;
    for (int di = 0; di < 2; di++) for (int dj = 0; dj < 2; dj++) {          // the point is corner (di, dj) of cell (i - di, j - dj)
        if (i - di < 0 || j - dj < 0 || i - di >= n1 - 1 || j - dj >= n2 - 1) continue;
        for (int e = 0; e < H.q1; e++) for (int h = 0; h < H.q2; h++) {
            int p = ((i - di) * H.q1 + e) * (n2 - 1) * H.q2 + (j - dj) * H.q2 + h;
            float a = OVER * mk[p] * H.cover;
            if (a <= 0.0f) continue;
            float f = (e + 0.5f) / H.q1, g = (h + 0.5f) / H.q2, b = ns[3 * stride + p], x = ns[p], y = ns[stride + p], z = ns[2 * stride + p];
            float wi = di ? f : 1 - f, wj = dj ? g : 1 - g;
            a -= b;
            float T[6] = {a * x * x + b, a * y * y + b, a * z * z + b, a * x * y, a * x * z, a * y * z};
            float w[4] = {wi * wi * wj * wj, di ? 0.0f : f * (1 - f) * wj * wj, dj ? 0.0f : wi * wi * g * (1 - g), di || dj ? 0.0f : f * (1 - f) * g * (1 - g)};
            for (int r = 0; r < 4; r++) for (int q = 0; q < 6; q++) S[6 * r + q] += w[r] * T[q];
        }
    }
    for (int q = 0; q < SE; q++) E[q * SN + n] = S[q];
}
// what a marker of area c with normal n gives a fluid that it passes at r: b along it, a across
HD V3 exchange(V3 r, V3 n, float a, float b) { return ((a - b) * dot(r, n)) * n + b * r; }
HD float rub(float skin, V3 r, V3 n, float a) { V3 s = r - dot(r, n) * n; float b = skin * sqrtf(sqrtf(dot(s, s))); return b < a ? b : a; }
HD V3 ride(const float* B, V3 x) {
    V3 v = v3(B[B_VEL] - B[B_SPIN] * (x.y - B[B_AT + 1]), B[B_VEL + 1] + B[B_SPIN] * (x.x - B[B_AT]), B[B_VEL + 2]);
    return turns(B) ? v + cross(v3(B[B_RATE], B[B_RATE + 1], B[B_RATE + 2]), v3(x.x - B[B_AT], x.y - B[B_AT + 1], x.z - B[B_AT + 2])) : v;
}

// marker p of the rigid body, moving with it: where it is
HD V3 body_place(const float* B, const float* bm, int stride, int p) {
    float x = bm[p], y = bm[stride + p], c = cosf(B[B_ANGLE]), s = sinf(B[B_ANGLE]);
    if (turns(B)) { V3 r = attitude(B, v3(c * x - s * y, s * x + c * y, bm[2 * stride + p])); return v3(B[B_AT] + r.x, B[B_AT + 1] + r.y, B[B_AT + 2] + r.z); }
    return v3(B[B_AT] + c * x - s * y, B[B_AT + 1] + s * x + c * y, B[B_AT + 2] + bm[2 * stride + p]);
}
// what it gives a fluid that moves at u there (bm: place, area, normal, friction times area); v: its own velocity
HD V3 body_push(const float* B, const float* bm, int stride, int p, V3 x, V3 u, V3& v) {
    float a = bm[4 * stride + p], b = bm[5 * stride + p], c = cosf(B[B_ANGLE]), s = sinf(B[B_ANGLE]), over = OVER * bm[3 * stride + p];
    V3 n = v3(c * a - s * b, s * a + c * b, bm[6 * stride + p]);
    if (turns(B)) n = attitude(B, n);
    v = ride(B, x);
    return exchange(v - u, n, over, rub(bm[7 * stride + p], v - u, n, over));
}
// what a marker's impulse adds to the accumulators out[3 ..]: impulse on the fluid, its moment about the body's place, its work
HD void tally(i64* out, const float* B, V3 x, V3 J, V3 v) {
    V3 m = cross(v3(x.x - B[B_AT], x.y - B[B_AT + 1], x.z - B[B_AT + 2]), J);
    addl(out + 3, (i64)(J.x * QF)); addl(out + 4, (i64)(J.y * QF)); addl(out + 5, (i64)(J.z * QF));
    addl(out + 6, (i64)(m.x * QF)); addl(out + 7, (i64)(m.y * QF)); addl(out + 8, (i64)(m.z * QF)); addl(out + 9, (i64)(dot(J, v) * QF));
}

// One step of one shell: read the fluid, move, and say what each marker gives the fluid (js [3][stride] the impulses, xs [3][stride] where).
//   Hs, Ps [SHEETS][SF][SN], Ss [SHEETS][SS][SN]: the machine's sheets, their fixed numbers and their states before; me: which this is; S1: its state after
//   mk [stride]: cover of its markers (the area they stand for);  ns [4][stride], E [SE][SN]: room, for `share_out`
//   B: place, velocity and rate of turn about z of the body the clamped points ride on
//   far: of the design's far field; its frame's acceleration pulls at the sheet as it does at the fluid
//   out [NO]: work put in (positive parts of each drive: the bend, the camber and the twist of the sheet, the flap and the lead of its held
//   rows, the turn of the body; and net), markers outside the box, impulse on the fluid (3), its moment (3), its work, solver steps,
//   momentum gained by the sheet itself (3), its moment about the body's middle (3; of a body that may turn), and what a floor gave it (3)
//   pre: the inverse of its step's matrix at rest, if it has one (`rested`)
enum { NO = 20 };
struct Room { float X[3 * SN], V[3 * SN], F[3 * SN], M[9 * SN], A[6 * SN], C[3 * SN], Q[3 * SN], R[3 * SN], D[3 * SN], U[3 * SN], T[272]; int G[3 * SN]; };
HD void shell_step(const Level& L, const Sym& Y, i64 base, const char* buf, const Shell* Hs, const float* Ps, const float* Ss, int me, float* S1,
                   const float* mk, int stride, float* js, float* xs, float* ns, float* E, const float* far, const float* B, float t, i64* out, float* sn, const float* pre, Room& W) {
    const Shell H = Hs[me];
    if (!H.pre) pre = 0;
#ifdef SEA
    const float tick = far[7];                                 // how far the drives' clock goes in this step (cross3.py: slower in water, and under a ceiling of power)
#else
    const float tick = 1.0f;
#endif
    const float *P = Ps + (i64)me * SF * SN, *S0 = Ss + (i64)me * SS * SN;
    const int N = H.n1 * H.n2, marks = (H.n1 - 1) * H.q1 * (H.n2 - 1) * H.q2;
    const float QV = 16777216.0f;                              // 2^24 a unit of weight times velocity
    float *X = W.X, *V = W.V, *F = W.F, *M = W.M, *A = W.A, *C = W.C, *Q = W.Q, *R = W.R, *D = W.D, *U = W.U;   // U: the muscles' state at the step's end
    int* G = W.G;
    PAR(n, N) for (int c = 0; c < 3; c++) { X[c * SN + n] = S0[c * SN + n]; V[c * SN + n] = S0[(3 + c) * SN + n]; G[c * SN + n] = 0; }
    SYNC
    if (buf) PAR(p, marks) {
        float a = OVER * mk[p] * H.cover;
        if (a <= 0.0f) continue;
        Mark k = mark(H, p);
        V3 x = place(H, X, k), u = sample(L, Y, base, buf, x), nn = normal(H, X, k);
        float b = rub(H.skin * mk[p] * H.cover, bilinear(H, V, k) - u, nn, a);
        V3 w = exchange(u, nn, a, b);
        ns[p] = nn.x; ns[stride + p] = nn.y; ns[2 * stride + p] = nn.z; ns[3 * stride + p] = b;
        xs[p] = x.x; xs[stride + p] = x.y; xs[2 * stride + p] = x.z;
        js[p] = u.x; js[stride + p] = u.y; js[2 * stride + p] = u.z;                             // the fluid's velocity there, until the sheet's is known
        int n = k.i * H.n2 + k.j, o[4] = {n, n + 1, n + H.n2, n + H.n2 + 1};
        float g[4] = {(1 - k.f) * (1 - k.g), (1 - k.f) * k.g, k.f * (1 - k.g), k.f * k.g};
        for (int q = 0; q < 4; q++) { addi(G + o[q], iround(g[q] * w.x * QV)); addi(G + SN + o[q], iround(g[q] * w.y * QV)); addi(G + 2 * SN + o[q], iround(g[q] * w.z * QV)); }
    }
    SYNC
    PAR(n, N) {
        if (buf) share_out(H, mk, ns, stride, n, E);
        float ms = P[MS * SN + n] + P[ME * SN + n];
        V3 x = at(X, n), v = at(V, n), c = ms * (v + v3(far[3], far[4], far[5])) + (1.0f / QV) * v3(G[n], G[SN + n], G[2 * SN + n]);
        if (H.damp > 0.0f) c = c + (H.damp * ms) * ride(B, x);
        if (P[FIX * SN + n] > 0.5f && P[FIX * SN + n] < 1.5f) set(V, n, held(H, P, n, B, t + tick) - x);       // 2: the driver has written the velocity
        if (H.push > 0.0f) {                                   // what comes near: the other sheets, far parts of this one, and the images of all of them
            int j = n % H.n2, i = n / H.n2, reach1 = (int)(2.0f * H.gap / H.a1) + 1, reach2 = (int)(2.0f * H.gap / H.a2) + 1;
            int turn = Y.on[2] && Y.S[2][0] < 0;               // half a turn on stand the sheets' images
            // A sheet that stands for its image in a mirror (`wall`) is met as that image is: every point of the image pushes as a point of
            // another sheet does.  Until 2026-12-28 a mirror pushed by itself, as one point of the pushed point's own mass straight across
            // would: a machine built as a half was then another machine than the same one built whole (whole3.py), whose other side pushes
            // with every point within reach, the held ones at its root among them.  Where two wings clap that was 5 to 7 % of the lift and
            // half the drives' power at 48 cells (butterfly; RESULT_CHECK48.md, W).  An image is looked at only from within twice the gap of
            // its mirror: nothing behind the mirror is nearer than the mirror is, unless it has come through by more than the gap.
            for (int s = 0; s < SHEETS; s++) {
                if (!Hs[s].on) continue;
                const float *Q = Ss + (i64)s * SS * SN, *PQ = Ps + (i64)s * SF * SN;
                const int walls = (Hs[s].wall[0] ? 1 : 0) | (Hs[s].wall[1] ? 2 : 0) | (Hs[s].wall[2] ? 4 : 0);
                for (int g = 0; g <= turn; g++) for (int im = 0; im < 8; im++) {
                    if (im & ~walls) continue;                 // across the mirrors it stands for its image in, each alone and together
                    if (((im & 1) && x.x >= 2.0f * H.gap) || ((im & 2) && x.y >= 2.0f * H.gap) || ((im & 4) && x.z >= 2.0f * H.gap)) continue;
                    int side = s != me || g || im;
                    for (int o = 0, m = Hs[s].n1 * Hs[s].n2; o < m; o++) {
                        V3 y = g ? v3(Y.t[2][0] - Q[o], -Q[SN + o], Q[2 * SN + o]) : v3(Q[o], Q[SN + o], Q[2 * SN + o]);
                        if (im & 1) y.x = -y.x;
                        if (im & 2) y.y = -y.y;
                        if (im & 4) y.z = -y.z;
                        V3 r = x - y;
                        float q = dot(r, r);
                        if (q >= H.gap * H.gap || q < 1e-8f) continue;
                        if (!side) { int dj = o % H.n2 - j, di = o / H.n2 - i; if (di <= reach1 && di >= -reach1 && dj <= reach2 && dj >= -reach2) continue; }
                        float l = sqrtf(q), mo = PQ[MS * SN + o] + PQ[MA * SN + o] + PQ[ME * SN + o], mine = P[MS * SN + n] + P[MA * SN + n] + P[ME * SN + n];
                        c = c + (H.push * mo * mine / (mo + mine) * (H.gap - l) / l) * r;
                    }
                }
            }
        }
        set(C, n, c);                                          // all of the right-hand side but the elastic force
        for (int e = 0; e < 3; e++) U[e * SN + n] = flexed(P, n, e, H, t + tick, B);
    }
    SYNC
    elastic(H, P, X, M, F, U);
    if (out) {
        // the muscles' work: minus the moment as it stands now times the change of rest curvature from half a step ago to half a step on.
        // M was formed with the curvature of the step's end; what that adds, K x change, is taken off again
        PAR(n, SN) {
            set(D, n, v3(0, 0, 0));
            if (n < N) {
                int j = n % H.n2, i = n / H.n2, up = i < H.n1 - 1 ? n + H.n2 : n, dn = i > 0 ? n - H.n2 : n, ri = j < H.n2 - 1 ? n + 1 : n, le = j > 0 ? n - 1 : n;
                V3 nn = unit(cross(at(X, ri) - at(X, le), at(X, up) - at(X, dn)));
                for (int c = 0; c < 3; c++) {
                    if (c == 0 ? (i == 0 || i == H.n1 - 1) : c == 1 ? (j == 0 || j == H.n2 - 1) : (i == H.n1 - 1 || j == H.n2 - 1)) continue;
                    if (c == 2) { V3 x = at(X, n), xu = at(X, n + H.n2), xr = at(X, n + 1), xx = at(X, n + H.n2 + 1); nn = unit(cross(xr + xx - x - xu, xu + xx - x - xr)); }
                    float a1 = U[c * SN + n], a0 = flexed(P, n, c, H, t, B), before = t >= tick ? flexed(P, n, c, H, t - tick, B) : a0;       // (with what it is asked now: while that changes, the work booked is off by the change of a step)
                    D[c * SN + n] = -0.5f * (dot(at(M + 3 * c * SN, n), nn) + P[(K11 + c) * SN + n] * (a1 - a0)) * (a1 - before);
                }
            }
        }
        SYNC
        // what bends the sheet along its span, along its chord and in twist is one drive each: it cannot take back what it has once spent,
        // but within it one place helps another
        float net = 0, pos = 0;
        for (int c = 0; c < 3; c++) { float w = gather(D + c * SN, W.T); net += w; pos += w > 0 ? w : 0; }
        PAR(n, 1) { addl(out, (i64)(pos * QF)); addl(out + 1, (i64)(net * QF)); }
    }
    SYNC
    PAR(n, N) {                                                // the preconditioner: the frames the rest inverse is turned into (`rested`), or each point's own 3 x 3 part of m + E + K, inverted
        int j = n % H.n2, i = n / H.n2, n1 = H.n1, n2 = H.n2;
        if (pre) {
            Frame now = frame_at(X, n, i, j, n1, n2); set(A, n, now.e1); set(A + 3 * SN, n, now.nn);
            set(Q, n, at(V, n));
            continue;
        }
        const float *k1 = P + K11 * SN, *k2 = P + K22 * SN, *k3 = P + K12 * SN;
        float q = heavy(H, P, n), S[6];
        if (i > 0 && i < n1 - 1) q += 4 * k1[n];
        if (i > 1) q += k1[n - n2];
        if (i < n1 - 2) q += k1[n + n2];
        if (j > 0 && j < n2 - 1) q += 4 * k2[n];
        if (j > 1) q += k2[n - 1];
        if (j < n2 - 2) q += k2[n + 1];
        for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) if (i - a >= 0 && j - b >= 0 && i - a < n1 - 1 && j - b < n2 - 1) q += k3[n - a * n2 - b];
        for (int c = 0; c < 6; c++) S[c] = (buf ? E[c * SN + n] : 0.0f) + (c < 3 ? q : 0.0f);
        V3 x = at(X, n);
        for (int s = 0; s < 8; s++) {
            float l0, k;
            int o = spring(P, s, n, i, j, n1, n2, l0, k);
            if (o < 0) continue;
            V3 r = at(X, o) - x;
            k /= dot(r, r) + 1e-12f;
            S[0] += k * r.x * r.x; S[1] += k * r.y * r.y; S[2] += k * r.z * r.z; S[3] += k * r.x * r.y; S[4] += k * r.x * r.z; S[5] += k * r.y * r.z;
        }
        float I[6];
        invert(S, I);
        for (int c = 0; c < 6; c++) A[c * SN + n] = P[FIX * SN + n] > 0.5f ? 0.0f : I[c];
        set(Q, n, at(V, n));
    }
    SYNC
    stiff(H, P, X, U, Q, M, D);
    float* Z = (float*)G;                                      // the product, in the place of the whole numbers
    PAR(n, N) {
        V3 r = P[FIX * SN + n] > 0.5f ? v3(0, 0, 0) : at(F, n) + at(C, n) - at(D, n) - heavy(H, P, n) * at(Q, n);
        if (buf && P[FIX * SN + n] < 0.5f) r = r - layer(H, E, Q, n);
        set(R, n, r);
    }
    SYNC
    rested(pre, A, R, M, D, N);
    float rz = inner(R, D, N, W.T), r0 = rz;
    int done = 0;
    for (; done < H.iters && rz > H.tol * H.tol * r0 && rz > 1e-24f; done++) {
        stiff(H, P, X, U, D, M, Z);
        PAR(n, N) { V3 z = at(Z, n) + heavy(H, P, n) * at(D, n); if (buf) z = z + layer(H, E, D, n); set(Z, n, P[FIX * SN + n] > 0.5f ? v3(0, 0, 0) : z); }
        SYNC
        float al = rz / inner(D, Z, N, W.T);
        PAR(n, N) {
            V3 r = at(R, n) - al * at(Z, n);
            set(Q, n, at(Q, n) + al * at(D, n));
            set(R, n, r);
        }
        SYNC
        rested(pre, A, R, M, Z, N);
        float rn = inner(R, Z, N, W.T), be = rn / rz;
        rz = rn;
        PAR(n, N) set(D, n, at(Z, n) + be * at(D, n));
        SYNC
    }
    if (out && H.held) {
        // the held rows are moved by drives of their own: what the step's equation lacks at them is the force of the hand that holds them
        PAR(n, N) if (P[FIX * SN + n] > 0.5f) set(Q, n, at(V, n));
        SYNC
        stiff(H, P, X, U, Q, M, D);
        PAR(n, SN) {
            V3 f = v3(0, 0, 0), m = f;
            if (n < N && P[FIX * SN + n] > 0.5f && P[FIX * SN + n] < 1.5f) {
                f = at(D, n) + heavy(H, P, n) * at(Q, n) - at(F, n) - at(C, n);
                if (buf) f = f + layer(H, E, Q, n);
                m = v3(at(X, n).x - B[B_AT], at(X, n).y - B[B_AT + 1], at(X, n).z - B[B_AT + 2]);
            }
            Z[n] = dot(f, at(Q, n)); Z[SN + n] = m.x * f.y - m.y * f.x; Z[2 * SN + n] = turns(B) ? dot(f, v3(B[B_VEL], B[B_VEL + 1], B[B_VEL + 2]) + cross(v3(B[B_RATE], B[B_RATE + 1], B[B_RATE + 2]), m)) : dot(f, v3(B[B_VEL], B[B_VEL + 1], B[B_VEL + 2]));           // its work, its turn about the body's axis, and what of the work only carries it along
            V3 o = v3(H.root[0], H.root[1], H.root[2]), a = v3(H.e2[0], H.e2[1], H.e2[2]);
            if (B[B_SPIN] != 0.0f) { V3 b = v3(B[B_AT] - B[B_OFF], B[B_AT + 1] - B[B_OFF + 1], B[B_AT + 2] - B[B_OFF + 2]); o = b + about(o - b, v3(0, 0, 1), B[B_SPIN] * (t + 0.5f * tick)); a = about(a, v3(0, 0, 1), B[B_SPIN] * (t + 0.5f * tick)); }
            if (turns(B)) { V3 b = v3(B[B_AT] - B[B_OFF], B[B_AT + 1] - B[B_OFF + 1], B[B_AT + 2] - B[B_OFF + 2]), h = 0.5f * v3(B[B_RATE], B[B_RATE + 1], B[B_RATE + 2]); o = b + spun(attitude(B, o - b), h); a = spun(attitude(B, a), h); }
            o = o + v3(B[B_OFF] + 0.5f * B[B_VEL], B[B_OFF + 1] + 0.5f * B[B_VEL + 1], B[B_OFF + 2] + 0.5f * B[B_VEL + 2]);
            W.T[n] = dot(a, cross(at(X, n < N ? n : 0) - o, f));
        }
        SYNC
        float flap = gather(W.T, W.T) * (1.0f + wider(H, B)) * (beat(H.flap, 1, H, since(B, t + tick)) - beat(H.flap, 1, H, since(B, t)));
        float carry = gather(Z + 2 * SN, W.T), all = gather(Z, W.T) - carry, spin = gather(Z + SN, W.T) * B[B_SPIN] * tick, lead = all - flap - spin, net = all, pos = (flap > 0 ? flap : 0) + (lead > 0 ? lead : 0) + (spin > 0 ? spin : 0);
        PAR(n, 1) { addl(out, (i64)(pos * QF)); addl(out + 1, (i64)(net * QF)); }
        SYNC
    }
    // How what this sheet takes from its body goes with the body's velocity (`body_step`), sn [3][3]: the step once more for a body that moves one
    // cell a step along x, y or z and nothing else that pulls; what the fluid and the sheet's own mass then take.  One of the three a step, all
    // in the first step after the body is let go.
    // For a body that may turn there are three more: the body turning at one radian a step about x, y or z through its middle, so that a held
    // point goes at that axis cross its place from the middle; and of all six what the sheet then takes is told as a force and as its moment
    // about the body's middle.  sn [SNN]: [6 x column + row], and last the sheet's mass times where it stands from the body's middle (3).
    if (sn && B[B_SINCE] > 0.5f) for (int nc = turns(B) ? 6 : 3, col = B[B_SINCE] < 1.5f ? 0 : ((int)t) % nc, end = B[B_SINCE] < 1.5f ? nc : col + 1; col < end; col++) {
        const V3 e = v3(col % 3 == 0 ? 1.0f : 0.0f, col % 3 == 1 ? 1.0f : 0.0f, col % 3 == 2 ? 1.0f : 0.0f), mid = v3(B[B_AT], B[B_AT + 1], B[B_AT + 2]);
        const int round = col >= 3;
        float *Y = F, *Rs = C;
        PAR(n, N) set(Y, n, P[FIX * SN + n] > 0.5f && P[FIX * SN + n] < 1.5f ? (round ? cross(e, at(X, n) - mid) : e) : v3(0, 0, 0));
        SYNC
        stiff(H, P, X, U, Y, M, D);
        PAR(n, N) {
            V3 r = v3(0, 0, 0);
            if (P[FIX * SN + n] < 0.5f) { r = (H.damp * (P[MS * SN + n] + P[ME * SN + n])) * (round ? cross(e, at(X, n) - mid) : e) - at(D, n); if (buf) r = r - layer(H, E, Y, n); }
            set(Rs, n, r);
        }
        SYNC
        rested(pre, A, Rs, M, D, N);
        float sz = inner(Rs, D, N, W.T), s0 = sz;
        for (int it = 0; it < H.iters && sz > H.tol * H.tol * s0 && sz > 1e-24f; it++) {
            stiff(H, P, X, U, D, M, Z);
            PAR(n, N) { V3 z = at(Z, n) + heavy(H, P, n) * at(D, n); if (buf) z = z + layer(H, E, D, n); set(Z, n, P[FIX * SN + n] > 0.5f ? v3(0, 0, 0) : z); }
            SYNC
            float al = sz / inner(D, Z, N, W.T);
            PAR(n, N) {
                V3 r = at(Rs, n) - al * at(Z, n);
                set(Y, n, at(Y, n) + al * at(D, n));
                set(Rs, n, r);
            }
            SYNC
            rested(pre, A, Rs, M, Z, N);
            float rn = inner(Rs, Z, N, W.T), be = rn / sz;
            sz = rn;
            PAR(n, N) set(D, n, at(Z, n) + be * at(D, n));
            SYNC
        }
        PAR(n, SN) {
            V3 y = v3(0, 0, 0);
            if (n < N) { y = (P[MS * SN + n] + P[ME * SN + n]) * at(Y, n); if (buf) y = y + layer(H, E, Y, n); }
            Z[n] = y.x; Z[SN + n] = y.y; Z[2 * SN + n] = y.z;
        }
        SYNC
        float gx = gather(Z, W.T), gy = gather(Z + SN, W.T), gz = gather(Z + 2 * SN, W.T);
        PAR(n, 1) { sn[6 * col] = H.share * gx; sn[6 * col + 1] = H.share * gy; sn[6 * col + 2] = H.share * gz; }
        SYNC
        if (turns(B)) {
            PAR(n, SN) {
                V3 y = v3(0, 0, 0);
                if (n < N) { y = (P[MS * SN + n] + P[ME * SN + n]) * at(Y, n); if (buf) y = y + layer(H, E, Y, n); y = cross(at(X, n) - mid, y); }
                Z[n] = y.x; Z[SN + n] = y.y; Z[2 * SN + n] = y.z;
            }
            SYNC
            float lx = gather(Z, W.T), ly = gather(Z + SN, W.T), lz = gather(Z + 2 * SN, W.T);
            PAR(n, 1) { sn[6 * col + 3] = H.share * lx; sn[6 * col + 4] = H.share * ly; sn[6 * col + 5] = H.share * lz; }
            SYNC
        }
    }
    if (sn && turns(B)) {                                      // the sheet's mass times where it stands from the body's middle: what a pull on all of its mass alike turns the machine by
        PAR(n, SN) {
            V3 y = v3(0, 0, 0);
            if (n < N) y = (P[MS * SN + n] + P[ME * SN + n]) * (at(X, n) - v3(B[B_AT], B[B_AT + 1], B[B_AT + 2]));
            Z[n] = y.x; Z[SN + n] = y.y; Z[2 * SN + n] = y.z;
        }
        SYNC
        float dx = gather(Z, W.T), dy = gather(Z + SN, W.T), dz = gather(Z + 2 * SN, W.T);
        PAR(n, 1) { sn[36] = H.share * dx; sn[37] = H.share * dy; sn[38] = H.share * dz; }
        SYNC
    }
    // what the solution still lacks in momentum (the sum of the residual) goes to all points alike, unless the body holds the sheet
    V3 gone = v3(0, 0, 0);
    PAR(n, SN) {
        int in = n < N;
        W.T[n] = in ? P[FIX * SN + n] > 0.5f ? 1e12f : heavy(H, P, n) : 0.0f;
        set(D, n, in ? at(R, n) : gone);
        for (int c = 0; c < 6; c++) M[c * SN + n] = in && buf ? E[c * SN + n] + 2 * E[(6 + c) * SN + n] + 2 * E[(12 + c) * SN + n] + 4 * E[(18 + c) * SN + n] : 0.0f;      // all of E: every pair twice
    }
    SYNC
    float whole = gather(W.T, W.T);
    if (whole < 1e11f) {
        float S[6], I[6], r[3];
        for (int c = 0; c < 6; c++) S[c] = gather(M + c * SN, W.T) + (c < 3 ? whole : 0.0f);
        for (int c = 0; c < 3; c++) r[c] = gather(D + c * SN, W.T);
        invert(S, I);
        gone = v3(I[0] * r[0] + I[3] * r[1] + I[4] * r[2], I[3] * r[0] + I[1] * r[1] + I[5] * r[2], I[4] * r[0] + I[5] * r[1] + I[2] * r[2]);
    }
    PAR(n, N) {
        V3 x = at(X, n), v;
        if (P[FIX * SN + n] > 0.5f) { v = at(V, n); x = x + v; }
        else {                                                                                   // what is too slow to move the point at all stands still, and gives the fluid nothing
            V3 y;
            v = at(Q, n) + gone; y = x + v;
            v = v3(y.x == x.x ? 0.0f : v.x, y.y == x.y ? 0.0f : v.y, y.z == x.z ? 0.0f : v.z);
            x = y;
        }
        // A floor at z = 0 (H.ground): a point that the step has taken through it is set on it, and what that takes of its speed down
        // is what the floor bore of it in this step; along the floor it is slowed by H.grip times that and no more than stops there
        // (Coulomb: Bridson, Fedkiw & Anderson 2002 treat cloth so, after the step and not by a spring).  The floor stands still in
        // the world, so in the box it goes as the far field does.  What the floor gives is from without: the body is not owed it, so
        // what the sheet is counted to have gained (out[11 ..]) is by what the forces made of it, `was`, and the floor's own share is
        // told beside it (out[17 ..]).  A held point goes where its body takes it.
        V3 was = v;
        if (H.ground > 0.5f && P[FIX * SN + n] < 0.5f && x.z < 0.0f) {
            float up = -x.z, ux = v.x - far[0], uy = v.y - far[1], slip = sqrtf(ux * ux + uy * uy), lose = H.grip * up, keep = slip > lose ? (slip - lose) / slip : 0.0f;
            v = v3(far[0] + keep * ux, far[1] + keep * uy, v.z + up);
            x = x + (v - was);
            if (out) {
                float m = H.share * (P[MS * SN + n] + P[ME * SN + n]);
                addl(out + 17, (i64)(m * (v.x - was.x) * QF)); addl(out + 18, (i64)(m * (v.y - was.y) * QF)); addl(out + 19, (i64)(m * (v.z - was.z) * QF));
            }
        }
        if (out) {
            float m = H.share * (P[MS * SN + n] + P[ME * SN + n]);
            addl(out + 11, (i64)(m * (was.x - S0[3 * SN + n]) * QF)); addl(out + 12, (i64)(m * (was.y - S0[4 * SN + n]) * QF)); addl(out + 13, (i64)(m * (was.z - S0[5 * SN + n]) * QF));
            if (turns(B)) {                                    // and what it gained in moment of momentum about the body's middle: that of where it now is and how it
                // now goes, less that of where it was and how it went.  (Until 2026-12-30 its new place cross its gain of velocity, which leaves out
                // how far it went cross how it went before: of a point whose path bends, the third power of its speed over the bend's radius, a step,
                // always the same way round.  With no fluid the rotor start, free about its axis, came by a twelfth of its sheets' greatest in two beats.)
                V3 mid = v3(B[B_AT], B[B_AT + 1], B[B_AT + 2]), now = x - (v - was), old = at(S0, n);
                V3 l = m * (cross(now - mid, was) - cross(old - mid, v3(S0[3 * SN + n], S0[4 * SN + n], S0[5 * SN + n])));
                addl(out + 14, (i64)(l.x * QF)); addl(out + 15, (i64)(l.y * QF)); addl(out + 16, (i64)(l.z * QF));
            }
        }
        set(V, n, v);
        S1[n] = x.x; S1[SN + n] = x.y; S1[2 * SN + n] = x.z; S1[3 * SN + n] = v.x; S1[4 * SN + n] = v.y; S1[5 * SN + n] = v.z;
    }
    SYNC
    if (out) PAR(n, 1) addl(out + 10, done);
    if (buf) PAR(p, marks) {
        float a = OVER * mk[p] * H.cover;
        if (a <= 0.0f) { js[p] = js[stride + p] = js[2 * stride + p] = 0.0f; continue; }
        Mark k = mark(H, p);
        V3 v = bilinear(H, V, k), nn = v3(ns[p], ns[stride + p], ns[2 * stride + p]);
        V3 J = H.share * exchange(v - v3(js[p], js[stride + p], js[2 * stride + p]), nn, a, ns[3 * stride + p]);
        js[p] = J.x; js[stride + p] = J.y; js[2 * stride + p] = J.z;
        if (out) tally(out, B, v3(xs[p], xs[stride + p], xs[2 * stride + p]), J, v);
    }
}

// The machine as a body that is free to go along some of its axes, its attitude held.  It moves in its box as its sheets do: what its skin gives the fluid is
// in its own step, with the fluid's velocity of this very moment, so a body as light as the water it pushes aside is as stable as a heavy one.  Each step of
// the finest level, before the sheets move:
//     (Mb + A + C) v = p + b - r + C v(before),        A v - b: what its skin will give the fluid,  r: what its sheets took from it in the step before
//     p = p(before) - what the fluid and the sheets did take in that step + pull + (M far's acceleration)
// p, the momentum that is owed it, is kept whatever v comes out as, so what r foretells wrongly is put right a step later.
// As it is let go p is what makes the whole machine's momentum nought: minus what its sheets have at that moment (B[11 ..], and B[23 ..] about its
// middle, put there by `Batch.free`).  A hand that lets go of a body whose wings are in mid stroke leaves the machine the wings' momentum of that
// moment, which nothing takes from it in a vacuum and the fluid only slowly: the alcid start went off at 0.23 m/s in its first free beat and its
// drives spent the flight on that (2026-12-29, RESULT_STEER3.md).  A machine that had been flying has none to keep.  (Until then p began at nought.)  C v is how much more the sheets
// take the faster the body goes, as `shell_step` has found it (sn; across a sheet much, along it its mass and little more), times a little over one.
// Written out, it is  A v + C (v - 2 v(1) + v(2)) + R (2 v(1) - v(2)) = b - (2 s(1) - s(2)) + ..., with (1), (2) one and two steps ago, R what C stands
// for and s what the sheets take whatever the body does: with C = R the body answers at once, with less than three quarters of R it would run away,
// with twice or four times R it swings for some steps and settles.
// (Until 2026-12-23 the box itself was the body and moved once a step of the coarsest level by the force of the steps before, held back by eight times the fluid
// that moves with the machine: the body answered up to a hundred of those steps late, and what a spring pulls back late gains by it.  Machines with their
// drives still shook their own wings and swam off at 0.07 m/s, and beating ones swam a tenth to a half too fast.)
//   q [QN]: 1 if free, M the whole mass, C over what was found, copies, which axes (3, 0 or 1), a steady pull (3), steps of the finest level in one of the coarsest, Mb the mass without its sheets
//   and of a body that may turn: which axes it may turn about (3, 0 or 1), its own moments of inertia about its axes (3), the acceleration of the pull
//   that is its weight (3); [21 .. 39] what `steer` goes by; [40] by how far the body's own axes, about which q[15 ..] are its moments, lean about y
//   from the box's as it is built (radians, as `design3.turn_y` turns it: a body that leans has a product of inertia between x and z in the box)
//   [41] 1 if a floor stands at z = 0 of the box (2026-12-29): the box then follows the body along the floor and not off it, and the body, an
//   ellipsoid of half axes q[43 ..] about its own axes, does not pass it and is held along it by q[42] of what the floor bears (Coulomb)
//   sn [SHEETS][SNN]: what `shell_step` found of each sheet
//   last [6]: what the sums were: the sheets' (3), the body's (3)
// What a machine that is free to pitch asks of its drives, a step: the plainest rule that holds an attitude and goes where it is told.
// Up is against its weight (q[18 ..]), ahead is what a pitch about +y leans the lift towards (y cross up), the side is up cross ahead.
// A machine that may turn about every axis (built whole, whole3.py) is held by which way its own up points, not by three angles: its pitch is
// how far its up leans the way it now heads, its roll how far it leans to the side of that (about the way it heads, by the right hand), and
// which way it heads is left to it (2026-12-29).  That is the reduced-attitude rule of multirotors (the thrust's direction is held, the turn
// about it only damped or left: Lee, Leok & McClamroch 2010; Brescianini, Hehn & D'Andrea 2013), and what the first controlled flapping
// flights did, roll by flapping wider on one side than on the other and yaw left alone (Ma, Chirarattananon, Fuller & Wood 2013).
//   the pitch it wants:  q[23] (its speed ahead - q[25] the speed asked for), no further than q[30] either way
//   the shift of the flaps' middle:  q[21] (its pitch - the pitch it wants) + q[22] its rate of pitch, no further than q[28]
//   more or less flap:  q[24] (its speed upward - q[26] the speed asked for), no wider than q[29] and no narrower than q[34] (2026-12-29: a machine that
//                       lifts twice its weight as it is built carries itself with flaps some three tenths narrower, and q[29] the other way was 0.3)
//   each from where the machine is in trim, as it was read while held: q[32] the shift at which nothing pitches it, q[31] the widening at which it carries itself and no more
//   the lean it wants to the side:  q[37] (its speed to the side - q[38] the speed asked for), no further than q[30] either way
//   what stands ahead wider and what stands behind narrower (B[B_WIDER_FORE]), in the place of the shift:  the same rule as the shift's, no further than q[46];
//                       q[46] nought: its pitch is held by the shift
//   one side's flaps wider and the other's narrower (B[B_WIDER_APART]):  q[35] (its roll - the roll it wants) + q[36] its rate of roll, no further than q[39];
//                       q[39] nought: it has no hold on its roll and B[B_WIDER_APART] is left as it is
//   What it wants is a lean of its up in the box, towards ahead and towards the side as they were when it was let go; what it asks of its drives is by
//   how that lies to the way it now heads, so a machine that has turned about its up still goes where it was sent.
// It goes by the mean of the beat just past (q[33] steps): within a beat a light body rocks against its own wings by more than it pitches
// from beat to beat, and drives that answered that would beat against themselves (the hawkmoth start, 2026-12-26: its body rocked 0.4
// radians a beat to and fro and the shift asked for swung from one end of its reach to the other in every beat).  The mean is of the last
// sixteen sixteenths of a beat and is taken anew at every sixteenth, so that what it goes by is half a beat old; when it read itself once a
// beat and asked once a beat it was a beat and a half old, and no setting held the hawkmoth's pitch (2026-12-26, PREREG_RUN2.md).  The rate
// of pitch is the change of that mean over a quarter of a beat.  The drives go a share q[27] of the way to what is asked in every step, so
// that nothing jumps.  The gains carry the signs: which way a shifted flap pitches this machine is read of the machine itself before it is
// let go (`trial3.flown`).
HD float kept_in(float x, float most) { return x > most ? most : x < -most ? -most : x; }
HD float kept_between(float x, float least, float most) { return x > most ? most : x < least ? least : x; }
enum { PARTS = 16, RING = 20 };                                 // parts of a beat it reads itself by; and how many it keeps: a beat, and the four before it for the rate
HD void steer(const float* q, float* B, const float* far) {
    V3 g = v3(q[18], q[19], q[20]);
    float gn = sqrtf(dot(g, g)), part = q[33] / PARTS;
    V3 up = gn > 0.0f ? (-1.0f / gn) * g : v3(0, 0, 1), ahead = v3(up.z, 0.0f, -up.x), side = cross(up, ahead), v = v3(B[B_VEL] - far[0], B[B_VEL + 1] - far[1], B[B_VEL + 2] - far[2]);
    V3 own = attitude(B, up), nose = attitude(B, ahead), flat = nose - dot(nose, up) * up;      // its own up and ahead as they now point; its ahead laid flat
    float fl = sqrtf(dot(flat, flat));
    V3 heads = fl > 1e-6f ? (1.0f / fl) * flat : ahead, beside = cross(up, heads);
    B[B_PART] += 1.0f; B[B_SUM_STEPS] += 1.0f; B[B_SUMS] += atan2f(dot(own, heads), dot(own, up)); B[B_SUMS + 1] += dot(v, ahead); B[B_SUMS + 2] += dot(v, up);
    B[B_SUMS_SIDE] += atan2f(-dot(own, beside), dot(own, up)); B[B_SUMS_SIDE + 1] += dot(v, side);
    if (B[B_PART] >= part) {                                       // a part of a beat is over: its means go into the ring, and it asks anew
        int at = (int)(B[B_RING_AT] + 0.5f);
        for (int c = 0; c < 3; c++) B[B_RING + 3 * at + c] = B[B_SUMS + c] / B[B_SUM_STEPS];
        for (int c = 0; c < 2; c++) B[B_RING_SIDE + 2 * at + c] = B[B_SUMS_SIDE + c] / B[B_SUM_STEPS];
        at = (at + 1) % RING;
        B[B_RING_AT] = (float)at; B[B_PARTS] += 1.0f; B[B_PART] -= part; B[B_SUM_STEPS] = B[B_SUMS] = B[B_SUMS + 1] = B[B_SUMS + 2] = B[B_SUMS_SIDE] = B[B_SUMS_SIDE + 1] = 0.0f;
        {                                                      // (a part it has not read yet is of the machine held: no pitch, no speed)
            float now[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, was[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int k = 1; k <= PARTS; k++) {
                int a = (at - k + 2 * RING) % RING, b = (at - k - (RING - PARTS) + 2 * RING) % RING;
                for (int c = 0; c < 3; c++) { now[c] += B[B_RING + 3 * a + c] / PARTS; was[c] += B[B_RING + 3 * b + c] / PARTS; }
                for (int c = 0; c < 2; c++) { now[3 + c] += B[B_RING_SIDE + 2 * a + c] / PARTS; was[3 + c] += B[B_RING_SIDE + 2 * b + c] / PARTS; }
            }
            float rate = (now[0] - was[0]) / ((RING - PARTS) * part), rolls = (now[3] - was[3]) / ((RING - PARTS) * part);
            V3 want = kept_in(q[23] * (now[1] - q[25]), q[30]) * ahead + kept_in(q[37] * (now[4] - q[38]), q[30]) * side;      // the lean it wants, in the box
            float pitching = q[21] * (now[0] - dot(want, heads)) + q[22] * rate;
            if (q[46] > 0.0f) { B[B_ASK_SHIFT] = kept_in(q[32], q[28]); B[B_ASK_FORE] = kept_in(pitching, q[46]); }      // (its pitch held by its fore and aft told apart: the shift stays in trim)
            else B[B_ASK_SHIFT] = kept_in(q[32] + pitching, q[28]);
            B[B_ASK_WIDER] = kept_between(q[31] + q[24] * (now[2] - q[26]), q[34], q[29]);
            B[B_ASK_APART] = kept_in(q[35] * (now[3] + dot(want, beside)) + q[36] * rolls, q[39]);      // (a roll about the way it heads leans its up from the side: the roll it wants is minus the lean to the side)
        }
    }
    if (B[B_PARTS] < 0.5f) { B[B_ASK_SHIFT] = kept_in(q[32], q[28]); B[B_ASK_WIDER] = kept_between(q[31], q[34], q[29]); B[B_ASK_APART] = 0.0f; B[B_ASK_FORE] = 0.0f; }      // until its first part is read: as it is in trim
    B[B_SHIFT] += q[27] * (B[B_ASK_SHIFT] - B[B_SHIFT]); B[B_WIDER] += q[27] * (B[B_ASK_WIDER] - B[B_WIDER]);
    if (q[39] > 0.0f) B[B_WIDER_APART] += q[27] * (B[B_ASK_APART] - B[B_WIDER_APART]);
    if (q[46] > 0.0f) B[B_WIDER_FORE] += q[27] * (B[B_ASK_FORE] - B[B_WIDER_FORE]);
}
HD void body_step(const Level& L, const Sym& Y, i64 base, const char* buf, const float* q, float* B0, const float* bm, int stride, int marks, const float* sn, const i64* o, const i64* bo, i64* last, const float* far, i64* acc) {
    float B[BN];
    for (int c = 0; c < BN; c++) B[c] = B0[c];
    for (int c = 0; c < 3; c++) { B[c] += B[B_VEL + c]; B[B_OFF + c] += B[B_VEL + c]; }
    const int turn = q[12] + q[13] + q[14] > 0.5f;
    B[B_TURNS] = turn ? 1.0f : 0.0f;
    if (turn) {                                                // and turns on by the rate it had: the turn of this step before the attitude it stood at
        V3 w = v3(B[B_RATE], B[B_RATE + 1], B[B_RATE + 2]), u = v3(B[B_QUAT], B[B_QUAT + 1], B[B_QUAT + 2]);
        float a = sqrtf(dot(w, w));
        if (a > 0.0f) {
            float c = cosf(0.5f * a), qw = 1.0f + B[B_QUAT + 3];
            V3 d = (sinf(0.5f * a) / a) * w, nu = c * u + qw * d + cross(d, u);
            float nw = c * qw - dot(d, u), one = 1.0f / sqrtf(nw * nw + dot(nu, nu));
            B[B_QUAT] = one * nu.x; B[B_QUAT + 1] = one * nu.y; B[B_QUAT + 2] = one * nu.z; B[B_QUAT + 3] = one * nw - 1.0f;
        }
    }
    PAR(n, AN) acc[n] = 0;
    SYNC
    if (buf) PAR(p, marks) {
        V3 u = sample(L, Y, base, buf, body_place(B, bm, stride, p)), v = ride(B, body_place(B, bm, stride, p));
        float c = cosf(B[B_ANGLE]), s = sinf(B[B_ANGLE]), a = OVER * bm[3 * stride + p];
        V3 n = v3(c * bm[4 * stride + p] - s * bm[5 * stride + p], s * bm[4 * stride + p] + c * bm[5 * stride + p], bm[6 * stride + p]);
        if (turn) n = attitude(B, n);
        float b = rub(bm[7 * stride + p], v - u, n, a);
        V3 w = exchange(u, n, a, b);
        a -= b;
        float T[9] = {a * n.x * n.x + b, a * n.y * n.y + b, a * n.z * n.z + b, a * n.x * n.y, a * n.x * n.z, a * n.y * n.z, w.x, w.y, w.z};
        for (int k = 0; k < 9; k++) addl(acc + k, (i64)(T[k] * QF));
        if (turn) {
            // what the marker gives for the body turning at one about each axis (it then goes at that axis cross its place from the middle), as a
            // force [9 + 3 axis + row] and as that force's moment about the middle [18 ..: xx, yy, zz, xy, xz, yz]; and the moment of w [24 ..]
            V3 x = body_place(B, bm, stride, p), r = v3(x.x - B[B_AT], x.y - B[B_AT + 1], x.z - B[B_AT + 2]), m = cross(r, w), H[3];
            for (int k = 0; k < 3; k++) {
                V3 g = cross(v3(k == 0 ? 1.0f : 0.0f, k == 1 ? 1.0f : 0.0f, k == 2 ? 1.0f : 0.0f), r), h = (a * dot(n, g)) * n + b * g;
                addl(acc + 9 + 3 * k, (i64)(h.x * QF)); addl(acc + 10 + 3 * k, (i64)(h.y * QF)); addl(acc + 11 + 3 * k, (i64)(h.z * QF));
                H[k] = cross(r, h);
            }
            float R[9] = {H[0].x, H[1].y, H[2].z, 0.5f * (H[1].x + H[0].y), 0.5f * (H[2].x + H[0].z), 0.5f * (H[2].y + H[1].z), m.x, m.y, m.z};
            for (int k = 0; k < 9; k++) addl(acc + 18 + k, (i64)(R[k] * QF));
        }
    }
    SYNC
    PAR(n, 1) {
        float per = 1.0f / q[3], since = B[B_SINCE], r[3], S[6], C[6], I[6], g[3];
        for (int c = 0; c < 3; c++) {
            i64 sum = 0;
            for (int s = 0; s < SHEETS; s++) sum += o[s * NO + 3 + c] + o[s * NO + 11 + c];
            r[c] = (float)((double)(sum - last[c]) / QF);
            float took = r[c] + (float)((double)(bo[3 + c] - last[3 + c]) / QF);
            last[c] = sum; last[3 + c] = bo[3 + c];
            if (since < 0.5f) continue;                        // the last step of the hand that holds it: from it, what the sheets take
            B[B_OWED + c] = q[4 + c] * ((since > 1.5f ? B[B_OWED + c] - took : B[B_OWED + c]) + per * (q[7 + c] + q[1] * far[3 + c]));      // (its first step: what it is owed as it is let go, see below)
        }
        float ra[3] = {0.0f, 0.0f, 0.0f};
        if (turn) {
            // The same for the turn, about the body's own middle: what its sheets took in moment of momentum (what they gave the fluid and what they
            // gained themselves, about that middle), what its skin gave, and what turns it from without: the frame's acceleration pulls at the sheets'
            // mass where that stands (on the body's own it pulls at the middle), and so does the weight, which is hung on the body as one pull
            // (q[7 ..]) though the sheets' share of it hangs where they are.  q[18 ..]: the acceleration of that pull.
            V3 lever = v3(0, 0, 0);
            for (int s = 0; s < SHEETS; s++) lever = lever + v3(sn[SNN * s + 36], sn[SNN * s + 37], sn[SNN * s + 38]);
            V3 from = cross(lever, v3(far[3] + q[18], far[4] + q[19], far[5] + q[20]));
            float fr[3] = {from.x, from.y, from.z};
            for (int c = 0; c < 3; c++) {
                i64 sum = 0;
                for (int s = 0; s < SHEETS; s++) sum += o[s * NO + 6 + c] + o[s * NO + 14 + c];
                ra[c] = (float)((double)(sum - last[6 + c]) / QF);
                float took = ra[c] + (float)((double)(bo[6 + c] - last[9 + c]) / QF);
                last[6 + c] = sum; last[9 + c] = bo[6 + c];
                if (since < 0.5f) continue;
                B[B_OWED_TURN + c] = q[12 + c] * ((since > 1.5f ? B[B_OWED_TURN + c] - took : B[B_OWED_TURN + c]) + fr[c]);
            }
        }
        if (since > 0.5f && turn) {
            // (Mb + A + C) (v, w) = (p, l) + b - r + C (v, w)(before), six numbers: the velocity and the rate of turn at once, since a sheet that
            // is carried along pulls at the body off its middle and one that is turned pushes it aside.  Mb: the mass, and the body's own
            // moments of inertia (q[15 ..], about its axes) as it now stands.
            double A[6][6], g[6], was[6] = {B[B_VEL], B[B_VEL + 1], B[B_VEL + 2], B[B_RATE], B[B_RATE + 1], B[B_RATE + 2]};
            float f[6] = {q[4], q[5], q[6], q[12], q[13], q[14]};
            const int at[3][3] = {{0, 3, 4}, {3, 1, 5}, {4, 5, 2}};
            for (int i = 0; i < 6; i++) for (int j = 0; j < 6; j++) {
                double k = 0.0;
                for (int s = 0; s < SHEETS; s++) k += 0.5 * ((double)sn[SNN * s + 6 * j + i] + (double)sn[SNN * s + 6 * i + j]);
                A[i][j] = q[2] * k;
            }
            for (int i = 0; i < 6; i++) { g[i] = 0.0; for (int j = 0; j < 6; j++) g[i] += A[i][j] * was[j]; }
            for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
                A[i][j] += (double)acc[at[i][j]] / QF;
                A[3 + i][3 + j] += (double)acc[18 + at[i][j]] / QF;
                A[i][3 + j] += (double)acc[9 + 3 * j + i] / QF;
                A[3 + j][i] += (double)acc[9 + 3 * j + i] / QF;
            }
            for (int k = 0; k < 3; k++) {
                V3 e = attitude(B, leant(q, v3(k == 0 ? 1.0f : 0.0f, k == 1 ? 1.0f : 0.0f, k == 2 ? 1.0f : 0.0f)));
                double ek[3] = {e.x, e.y, e.z};
                A[k][k] += per * q[11];
                for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) A[3 + i][3 + j] += per * q[15 + k] * ek[i] * ek[j];
            }
            for (int c = 0; c < 3; c++) {
                g[c] += B[B_OWED + c] + (double)acc[6 + c] / QF - r[c];
                g[3 + c] += B[B_OWED_TURN + c] + (double)acc[24 + c] / QF - ra[c];
            }
            // A floor at z = 0 (q[41]): where the body's ellipsoid stands lowest, and what a unit push there along each axis would be to
            // the six numbers, so that the push that keeps it off the floor can be found in the same solve.
            double U[3][6];
            V3 arm = v3(0, 0, 0);
            const int grounded = q[41] > 0.5f;
            if (grounded) {
                V3 sum = v3(0, 0, 0);
                float n2 = 0.0f;
                for (int k = 0; k < 3; k++) {
                    V3 e = attitude(B, leant(q, v3(k == 0 ? 1.0f : 0.0f, k == 1 ? 1.0f : 0.0f, k == 2 ? 1.0f : 0.0f)));
                    float w = q[43 + k] * q[43 + k] * e.z;
                    sum = sum + w * e; n2 += w * e.z;
                }
                arm = n2 > 0.0f ? (-1.0f / sqrtf(n2)) * sum : v3(0, 0, 0);
            }
            for (int k = 0; k < 3; k++) {
                V3 e = v3(k == 0 ? 1.0f : 0.0f, k == 1 ? 1.0f : 0.0f, k == 2 ? 1.0f : 0.0f), m = cross(arm, e);
                U[k][0] = e.x; U[k][1] = e.y; U[k][2] = e.z; U[k][3] = m.x; U[k][4] = m.y; U[k][5] = m.z;
            }
            for (int i = 0; i < 6; i++) {                      // what is held stays: its row and its column are taken out
                if (f[i] > 0.5f) continue;
                for (int j = 0; j < 6; j++) A[i][j] = A[j][i] = 0.0;
                A[i][i] = 1.0; g[i] = 0.0;
                for (int k = 0; k < 3; k++) U[k][i] = 0.0;
            }
            for (int i = 0; i < 6; i++) {                      // Gauss, the greatest of a column first
                int best = i;
                for (int k = i + 1; k < 6; k++) if (fabs(A[k][i]) > fabs(A[best][i])) best = k;
                for (int j = 0; j < 6; j++) { double t = A[i][j]; A[i][j] = A[best][j]; A[best][j] = t; }
                double t = g[i]; g[i] = g[best]; g[best] = t;
                for (int c = 0; c < 3; c++) { t = U[c][i]; U[c][i] = U[c][best]; U[c][best] = t; }
                for (int k = i + 1; k < 6; k++) {
                    double m = A[k][i] / A[i][i];
                    for (int j = i; j < 6; j++) A[k][j] -= m * A[i][j];
                    g[k] -= m * g[i];
                    for (int c = 0; c < 3; c++) U[c][k] -= m * U[c][i];
                }
            }
            for (int i = 5; i >= 0; i--) {
                for (int j = i + 1; j < 6; j++) { g[i] -= A[i][j] * g[j]; for (int c = 0; c < 3; c++) U[c][i] -= A[i][j] * U[c][j]; }
                g[i] /= A[i][i];
                for (int c = 0; c < 3; c++) U[c][i] /= A[i][i];
            }
            if (grounded) {
                // How its lowest point would go against the floor (which goes as the far field does) with no push: u; and by a unit
                // push along k: K[.][k].  It may not be under the floor after this step.  First the push that leaves it no slip at all;
                // if that pulls down there is none, and if it asks for more along the floor than q[42] times what the floor bears, the
                // floor bears what keeps the point on it and holds along itself by q[42] of that, against the slip (Coulomb).  One that
                // is under the floor already is stopped there, and is moved a fifth of the way out a step, by its place and not by a speed:
                // a speed given to bring it out stays with it once it is out (until 2026-12-29 it did, and a body set a cell into a floor
                // with nothing pulling it down went up off it for good).
                double K[3][3], u[3], J[3] = {0.0, 0.0, 0.0};
                const double ar[3] = {arm.x, arm.y, arm.z};
                for (int k = 0; k < 3; k++) {
                    K[0][k] = U[k][0] + U[k][4] * ar[2] - U[k][5] * ar[1];
                    K[1][k] = U[k][1] + U[k][5] * ar[0] - U[k][3] * ar[2];
                    K[2][k] = U[k][2] + U[k][3] * ar[1] - U[k][4] * ar[0];
                }
                u[0] = g[0] + g[4] * ar[2] - g[5] * ar[1] - far[0];
                u[1] = g[1] + g[5] * ar[0] - g[3] * ar[2] - far[1];
                u[2] = g[2] + g[3] * ar[1] - g[4] * ar[0];
                const double low = (double)B[B_AT + 2] + ar[2], want = low < 0.0 ? 0.0 : -low;
                if (low + u[2] < 0.0 && K[2][2] > 0.0) {
                    const double d[3] = {-u[0], -u[1], want - u[2]};
                    const double det = K[0][0] * (K[1][1] * K[2][2] - K[1][2] * K[2][1]) - K[0][1] * (K[1][0] * K[2][2] - K[1][2] * K[2][0]) + K[0][2] * (K[1][0] * K[2][1] - K[1][1] * K[2][0]);
                    int sticks = 0;
                    if (fabs(det) > 1e-30) {
                        J[0] = (d[0] * (K[1][1] * K[2][2] - K[1][2] * K[2][1]) - K[0][1] * (d[1] * K[2][2] - K[1][2] * d[2]) + K[0][2] * (d[1] * K[2][1] - K[1][1] * d[2])) / det;
                        J[1] = (K[0][0] * (d[1] * K[2][2] - K[1][2] * d[2]) - d[0] * (K[1][0] * K[2][2] - K[1][2] * K[2][0]) + K[0][2] * (K[1][0] * d[2] - d[1] * K[2][0])) / det;
                        J[2] = (K[0][0] * (K[1][1] * d[2] - d[1] * K[2][1]) - K[0][1] * (K[1][0] * d[2] - d[1] * K[2][0]) + d[0] * (K[1][0] * K[2][1] - K[1][1] * K[2][0])) / det;
                        sticks = J[2] > 0.0 && J[0] * J[0] + J[1] * J[1] <= (double)q[42] * q[42] * J[2] * J[2];
                    }
                    if (!sticks) {
                        double sl = sqrt(u[0] * u[0] + u[1] * u[1]), tx = 0.0, ty = 0.0;
                        if (sl > 1e-12) { tx = -u[0] / sl; ty = -u[1] / sl; }
                        else { double jl = sqrt(J[0] * J[0] + J[1] * J[1]); if (jl > 1e-30) { tx = J[0] / jl; ty = J[1] / jl; } }
                        const double along = K[2][2] + (double)q[42] * (K[2][0] * tx + K[2][1] * ty), bears = along > 0.0 ? (want - u[2]) / along : 0.0;
                        J[2] = bears > 0.0 ? bears : 0.0; J[0] = q[42] * J[2] * tx; J[1] = q[42] * J[2] * ty;
                    }
                    for (int i = 0; i < 6; i++) g[i] += J[0] * U[0][i] + J[1] * U[1][i] + J[2] * U[2][i];
                    B[B_OWED] += (float)J[0]; B[B_OWED + 1] += (float)J[1]; B[B_OWED + 2] += (float)J[2];
                    B[B_OWED_TURN] += (float)(ar[1] * J[2] - ar[2] * J[1]); B[B_OWED_TURN + 1] += (float)(ar[2] * J[0] - ar[0] * J[2]); B[B_OWED_TURN + 2] += (float)(ar[0] * J[1] - ar[1] * J[0]);
                    B[B_BORE] = (float)J[2]; B[B_BORE_ALL] += (float)J[2];  // what the floor bore of the body in this step, and in all: told, nothing goes by it
                } else B[B_BORE] = 0.0f;
                if (low < 0.0) { B[B_AT + 2] -= (float)(0.2 * low); B[B_OFF + 2] -= (float)(0.2 * low); }
            }
            if (B[B_FAST] > 0.5f) for (int i = 0; i < 6; i++) { g[i] = 0.0; B[B_OWED + i % 3] = 0.0f; B[B_OWED_TURN + i % 3] = 0.0f; }
            B[B_VEL] = (float)g[0]; B[B_VEL + 1] = (float)g[1]; B[B_VEL + 2] = (float)g[2]; B[B_RATE] = (float)g[3]; B[B_RATE + 1] = (float)g[4]; B[B_RATE + 2] = (float)g[5];
        }
        if (since > 0.5f && !turn) {
            float Rm[9];
            for (int k = 0; k < 9; k++) { Rm[k] = 0.0f; for (int s = 0; s < SHEETS; s++) Rm[k] += slope(sn, s, k); }
            C[0] = Rm[0]; C[1] = Rm[4]; C[2] = Rm[8]; C[3] = 0.5f * (Rm[1] + Rm[3]); C[4] = 0.5f * (Rm[2] + Rm[6]); C[5] = 0.5f * (Rm[5] + Rm[7]);
            for (int k = 0; k < 6; k++) { C[k] *= q[2]; S[k] = (float)((double)acc[k] / QF) + C[k]; }
            float cv[3] = {C[0] * B[B_VEL] + C[3] * B[B_VEL + 1] + C[4] * B[B_VEL + 2], C[3] * B[B_VEL] + C[1] * B[B_VEL + 1] + C[5] * B[B_VEL + 2], C[4] * B[B_VEL] + C[5] * B[B_VEL + 1] + C[2] * B[B_VEL + 2]};
            for (int c = 0; c < 3; c++) { S[c] = q[4 + c] > 0.5f ? S[c] + per * q[11] : 1.0f; g[c] = q[4 + c] * (B[B_OWED + c] + (float)((double)acc[6 + c] / QF) - r[c] + cv[c]); }
            S[3] *= q[4] * q[5]; S[4] *= q[4] * q[6]; S[5] *= q[5] * q[6];
            invert(S, I);
            V3 v = v3(I[0] * g[0] + I[3] * g[1] + I[4] * g[2], I[3] * g[0] + I[1] * g[1] + I[5] * g[2], I[4] * g[0] + I[5] * g[1] + I[2] * g[2]);
            if (B[B_FAST] > 0.5f) { v = v3(0, 0, 0); B[B_OWED] = B[B_OWED + 1] = B[B_OWED + 2] = 0.0f; }
            B[B_VEL] = v.x; B[B_VEL + 1] = v.y; B[B_VEL + 2] = v.z;
        }
        if (q[27] > 0.0f) steer(q, B, far);                    // (one that may not pitch still widens its flaps to rise)
        B[B_SINCE] = since < 2.0f ? since + 1.0f : since;
        for (int c = 0; c < BN; c++) B0[c] = B[c];
    }
}
// The box goes after the body, so that it stays in the middle: the far field streams by at minus the box's velocity, and everything in it, body, sheets and fluid,
// is pulled by minus the box's acceleration.  Whatever the box does the machine's own motion is the same.  Once a step of the coarsest level.
//   way [4]: how far the box has gone (3)
// Faster than TOP, half the speed of sound, the lattice says nothing true any more (what drags starts to push), so there it goes on as it is
#define TOP 0.29f
#define CHASE 8.0f                                             // steps of the coarsest level in which the box catches up
HD void let_go(const float* q, float* B, float* far, float* way) {
    if (q[0] < 0.5f) return;
    float n = q[10], h = 1.0f / (CHASE * n), was[3] = {far[0], far[1], far[2]};
    for (int c = 0; c < 3; c++) {
        way[c] -= n * far[c];
        float a = (c == 2 && q[41] > 0.5f ? 0.0f : q[4 + c]) * h * (2.0f * B[B_VEL + c] + h * (B[B_OFF + c] + B[B_VEL + c]));      // (over a floor the box goes along it with the body, and not off it)
        far[3 + c] = -a; far[c] -= n * a;
    }
    if (far[0] * far[0] + far[1] * far[1] + far[2] * far[2] > TOP * TOP) { for (int c = 0; c < 3; c++) { far[c] = was[c]; far[3 + c] = 0.0f; } B[B_FAST] = 1.0f; }
}

// ---------------------------------------------------------------- on the GPU
#ifdef __CUDACC__
extern "C" __global__ void g_free(int designs, const float* q, float* bodies, float* fars, float* way) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < designs) let_go(q + QN * d, bodies + BN * d, fars + FAR * d, way + 4 * d);
}
extern "C" __global__ void g_ride(const Level L, const Sym* Y, const char* buf, const float* q, float* bodies, const float* bm, const int* bn, int bstride, const float* sn, const i64* out, const i64* bout, i64* last, const float* fars) {
    __shared__ i64 acc[AN];
    int d = blockIdx.x;
    if (q[QN * d] > 0.5f) body_step(L, Y[d], (i64)d * L.nt, buf, q + QN * d, bodies + BN * d, bm + (i64)d * 8 * bstride, bstride, bn[d], sn + SNN * SHEETS * d, out + SHEETS * NO * d, bout + NO * d, last + LN * d, fars + FAR * d, acc);
}
extern "C" __global__ void __launch_bounds__(256) g_step(const char* src, char* dst, const Level L0, const Sym* Ys, const float* fars, const float* r0, const float* r1, float w, int patches) {
    __shared__ float fs[27 * NC];
    int d = blockIdx.x / L0.nt, tile = blockIdx.x - d * L0.nt, tx = tile % L0.nx, ty = (tile / L0.nx) % L0.ny, tz = tile / (L0.nx * L0.ny);
    const Level L = of_design(L0, fars + FAR * d);
    Rim rim = {r0 + (i64)d * patches * 640, r1 + (i64)d * patches * 640, w};
    if (!tile_in_hole(L, tx, ty, tz)) tile_step(src, dst, L, Ys[d], fars + FAR * d, rim, (i64)d * L.nt, tile, tx, ty, tz, fs);
}

extern "C" __global__ void __launch_bounds__(256) g_shells(const Level L, const Sym* Y, const char* buf, const Shell* H, const float* P, const float* S0, float* S1, const float* mk, int stride,
                                                            float* js, float* xs, float* ns, float* E, const float* fars, const float* bodies, const float* t, i64* out, float* sn, const float* pre) {
    __shared__ Room W;
    int q = blockIdx.x, d = q / SHEETS, f = d * SHEETS;            // f: the machine's first sheet
    if (!H[q].on) return;
    shell_step(L, Y[d], (i64)d * L.nt, buf, H + f, P + (i64)f * SF * SN, S0 + (i64)f * SS * SN, q - f, S1 + (i64)q * SS * SN,
               mk + (i64)q * stride, stride, js + (i64)q * 3 * stride, xs + (i64)q * 3 * stride, ns + (i64)q * 4 * stride, E + (i64)q * SE * SN, fars + FAR * d, bodies + BN * d, t[d], out ? out + NO * q : 0, sn ? sn + SNN * q : 0, pre ? pre + (i64)q * 9 * SN * SN : 0, W);
}
// what the shells' markers give the fluid, a sheet's markers shared out over ``parts`` blocks; then the rigid bodies, in two passes (all their markers read before any gives)
extern "C" __global__ void g_give(const Level L, const Sym* Y, char* buf, const Shell* H, const float* mk, int stride, const float* js, const float* xs, i64* out, int parts) {
    int q = blockIdx.x / parts, d = q / SHEETS;
    if (!H[q].on) return;
    const float *j = js + (i64)q * 3 * stride, *x = xs + (i64)q * 3 * stride, *c = mk + (i64)q * stride;
    int marks = (H[q].n1 - 1) * H[q].q1 * (H[q].n2 - 1) * H[q].q2;
    for (int p = blockIdx.x % parts * blockDim.x + threadIdx.x; p < marks; p += parts * blockDim.x) if (c[p] > 0.0f)
        if (!deposit(L, Y[d], (i64)d * L.nt, buf, v3(x[p], x[stride + p], x[2 * stride + p]), v3(j[p], j[stride + p], j[2 * stride + p]))) addl(out + NO * q + 2, 1);
}
extern "C" __global__ void g_body(const Level L, const Sym* Y, char* buf, const float* bodies, const float* bm, const int* bn, int bstride, float* bj, i64* out, int give) {
    int d = blockIdx.x;
    const float *B = bodies + BN * d, *b = bm + (i64)d * 8 * bstride;
    float* j = bj + (i64)d * 3 * bstride;
    for (int p = threadIdx.x; p < bn[d]; p += blockDim.x) {
        V3 x = body_place(B, b, bstride, p);
        if (give) { if (!deposit(L, Y[d], (i64)d * L.nt, buf, x, v3(j[p], j[bstride + p], j[2 * bstride + p]))) addl(out + NO * d + 2, 1); }
        else {
            V3 v, J = body_push(B, b, bstride, p, x, sample(L, Y[d], (i64)d * L.nt, buf, x), v);
            j[p] = J.x; j[bstride + p] = J.y; j[2 * bstride + p] = J.z;
            tally(out + NO * d, B, x, J, v);
        }
    }
}

extern "C" __global__ void __launch_bounds__(64) g_rim(float* out, const char* cb, const Level F, const Level C, const Sym* Yf, const Sym* Yc, const float* fars, const int* list, int count, int o0, int o1, int o2) {
    __shared__ float W[490];
    int d = blockIdx.x / count, q = blockIdx.x - d * count, off[3] = {o0, o1, o2};
    rim_patch(out + (i64)blockIdx.x * 640, cb, of_design(F, fars + FAR * d), of_design(C, fars + FAR * d), Yf[d], Yc[d], (i64)d * C.nt, off, list[q], W);
}

extern "C" __global__ void __launch_bounds__(256) g_restrict(char* cb, const char* fb, const Level F, const Level C, const Sym* Yf, const float* fars, const int* list, int count, int o0, int o1, int o2) {
    __shared__ float W[2430];
    int d = blockIdx.x / count, off[3] = {o0, o1, o2};
    band_patch(cb, fb, of_design(F, fars + FAR * d), of_design(C, fars + FAR * d), Yf[d], (i64)d * F.nt, (i64)d * C.nt, off, list[blockIdx.x - d * count], W);
}
#endif

// ---------------------------------------------------------------- the step of one tile, on the machine without a GPU
#ifndef __CUDACC__
static void tile_fast(const char* src, char* dst, const Level& L, const Sym& Y, const float* far, const Rim& rim, i64 base, int tx, int ty, int tz) {
    static thread_local float H[10][NH], G[27][NH];
    int tile = (tz * L.ny + ty) * L.nx + tx;
    for (int c = 0, n = 0; c < HZ; c++) for (int b = 0; b < HY; b++) for (int a = 0; a < HX; a++, n++) {
        St s = fetch(src, L, Y, base, tx * TX + a - 1, ty * TY + b - 1, tz * TZ + c - 1);
        H[0][n] = s.r; H[1][n] = s.x; H[2][n] = s.y; H[3][n] = s.z; H[4][n] = s.xx; H[5][n] = s.yy; H[6][n] = s.zz; H[7][n] = s.xy; H[8][n] = s.xz; H[9][n] = s.yz;
    }
    const float tau0 = L.tau0, smag = L.smag;
#pragma GCC ivdep
    for (int n = 0; n < NH; n++) {
        St s = {H[0][n], H[1][n], H[2][n], H[3][n], H[4][n], H[5][n], H[6][n], H[7][n], H[8][n], H[9][n]};
        float f[27];
        post27(s, tau0, smag, f);
        G[0][n] = f[0]; G[1][n] = f[1]; G[2][n] = f[2]; G[3][n] = f[3]; G[4][n] = f[4]; G[5][n] = f[5]; G[6][n] = f[6]; G[7][n] = f[7]; G[8][n] = f[8];
        G[9][n] = f[9]; G[10][n] = f[10]; G[11][n] = f[11]; G[12][n] = f[12]; G[13][n] = f[13]; G[14][n] = f[14]; G[15][n] = f[15]; G[16][n] = f[16]; G[17][n] = f[17];
        G[18][n] = f[18]; G[19][n] = f[19]; G[20][n] = f[20]; G[21][n] = f[21]; G[22][n] = f[22]; G[23][n] = f[23]; G[24][n] = f[24]; G[25][n] = f[25]; G[26][n] = f[26];
    }
    for (int c = 0; c < NC; c++) {
        int lx = c & 7, ly = (c >> 3) & 7, lz = c >> 6, i = tx * TX + lx, j = ty * TY + ly, k = tz * TZ + lz;
        if (!inside(L, i, j, k)) continue;
        if (in_hole(L, i, j, k)) continue;
        if (L.outer && on_rim(L, Y, i, j, k)) { put(dst, base + tile, c, rim_state(L, Y, far, rim, i, j, k)); continue; }
        float f[27];
        int n = ((lz + 1) * HY + ly + 1) * HX + lx + 1;
        for (int d = 0; d < 27; d++) f[d] = G[d][n - ((d / 9 - 1) * HY + (d / 3) % 3 - 1) * HX - (d % 3 - 1)];
        put(dst, base + tile, c, settle(collect(f), L, Y, far, i, j, k));
    }
}

extern "C" {
int c_sizes(int* out) { out[0] = sizeof(Sym); out[1] = sizeof(Level); out[2] = TILE_BYTES; out[3] = sizeof(Shell); return PACK; }

void c_step(const char* src, char* dst, const Level* L, const Sym* Y, const float* far, int designs, const float* r0, const float* r1, float w, int patches) {
#pragma omp parallel for collapse(2) schedule(static)
    for (int d = 0; d < designs; d++) for (int tz = 0; tz < L->nz; tz++) for (int ty = 0; ty < L->ny; ty++) for (int tx = 0; tx < L->nx; tx++)
        if (!tile_in_hole(*L, tx, ty, tz)) { Rim q = {r0 + (i64)d * patches * 640, r1 + (i64)d * patches * 640, w}; tile_fast(src, dst, of_design(*L, far + FAR * d), Y[d], far + FAR * d, q, (i64)d * L->nt, tx, ty, tz); }
}
// the same by the card's way of doing it (slow here; for the comparison)
void c_step_card(const char* src, char* dst, const Level* L, const Sym* Y, const float* far, int designs, const float* r0, const float* r1, float w, int patches) {
#pragma omp parallel for collapse(2) schedule(static)
    for (int d = 0; d < designs; d++) for (int tz = 0; tz < L->nz; tz++) for (int ty = 0; ty < L->ny; ty++) for (int tx = 0; tx < L->nx; tx++) {
        static thread_local float fs[27 * NC];
        Rim q = {r0 + (i64)d * patches * 640, r1 + (i64)d * patches * 640, w};
        if (!tile_in_hole(*L, tx, ty, tz)) tile_step(src, dst, of_design(*L, far + FAR * d), Y[d], far + FAR * d, q, (i64)d * L->nt, (tz * L->ny + ty) * L->nx + tx, tx, ty, tz, fs);
    }
}

// every shell and rigid body of every design against the fluid in `buf` (null: no fluid).  shells: [design][SHEETS]; bodies: [design][BN]; bm: [design][8][bstride] place, area, normal, friction
void c_shells(char* buf, const Level* L, const Sym* Y, int designs, const Shell* H, const float* P, const float* S0, float* S1, const float* mk, int stride, float* js, float* xs,
              float* ns, float* E, const float* far, const float* bodies, const float* bm, const int* bn, int bstride, float* bj, const float* t, i64* out, i64* bout, float* sn, const float* pre) {
#pragma omp parallel for schedule(dynamic, 1)
    for (int d = 0; d < designs; d++) {
        static thread_local Room W;
        i64 base = (i64)d * L->nt;
        const float *B = bodies + BN * d, *b = bm + (i64)d * 8 * bstride;
        float* bJ = bj + (i64)d * 3 * bstride;
        for (int s = 0; s < SHEETS; s++) {
            i64 f = (i64)SHEETS * d, q = f + s;
            if (H[q].on) shell_step(*L, Y[d], base, buf, H + f, P + f * SF * SN, S0 + f * SS * SN, s, S1 + q * SS * SN,
                                    mk + q * stride, stride, js + q * 3 * stride, xs + q * 3 * stride, ns + q * 4 * stride, E + q * SE * SN, far + FAR * d, B, t[d], out ? out + NO * q : 0, sn ? sn + SNN * q : 0, pre ? pre + q * 9 * SN * SN : 0, W);
        }
        if (!buf) continue;
        for (int s = 0; s < SHEETS; s++) {
            i64 q = (i64)SHEETS * d + s;
            if (!H[q].on) continue;
            const float *j = js + q * 3 * stride, *x = xs + q * 3 * stride, *c = mk + q * stride;
            int marks = (H[q].n1 - 1) * H[q].q1 * (H[q].n2 - 1) * H[q].q2;
            for (int p = 0; p < marks; p++) if (c[p] > 0.0f && !deposit(*L, Y[d], base, buf, v3(x[p], x[stride + p], x[2 * stride + p]), v3(j[p], j[stride + p], j[2 * stride + p]))) out[NO * q + 2]++;
        }
        for (int p = 0; p < bn[d]; p++) {                      // the rigid body after the shells: where both stand they do not push twice
            V3 x = body_place(B, b, bstride, p), v, J = body_push(B, b, bstride, p, x, sample(*L, Y[d], base, buf, x), v);
            bJ[p] = J.x; bJ[bstride + p] = J.y; bJ[2 * bstride + p] = J.z;
            tally(bout + NO * d, B, x, J, v);
        }
        for (int p = 0; p < bn[d]; p++) if (!deposit(*L, Y[d], base, buf, body_place(B, b, bstride, p), v3(bJ[p], bJ[bstride + p], bJ[2 * bstride + p]))) bout[NO * d + 2]++;
    }
}

void c_free(int designs, const float* q, float* bodies, float* far, float* way) {
    for (int d = 0; d < designs; d++) let_go(q + QN * d, bodies + BN * d, far + FAR * d, way + 4 * d);
}
void c_ride(const char* buf, const Level* L, const Sym* Y, int designs, const float* q, float* bodies, const float* bm, const int* bn, int bstride, const float* sn, const i64* out, const i64* bout, i64* last, const float* far) {
#pragma omp parallel for schedule(dynamic, 1)
    for (int d = 0; d < designs; d++) {
        i64 acc[AN];
        if (q[QN * d] > 0.5f) body_step(*L, Y[d], (i64)d * L->nt, buf, q + QN * d, bodies + BN * d, bm + (i64)d * 8 * bstride, bstride, bn[d], sn + SNN * SHEETS * d, out + SHEETS * NO * d, bout + NO * d, last + LN * d, far + FAR * d, acc);
    }
}

// the elastic force alone (for the modes of a sheet)
void c_elastic(const Shell* H, const float* P, const float* X, const float* act, float* F) { static thread_local float M[9 * SN]; elastic(*H, P, X, M, F, act); }
void c_stiff(const Shell* H, const float* P, const float* X, const float* act, const float* v, float* Kv) { static thread_local float M[9 * SN]; stiff(*H, P, X, act, v, M, Kv); }

// the rim of the finer level from the coarser, patch by patch
void c_rim(float* out, const char* cb, const Level* F, const Level* C, const Sym* Yf, const Sym* Yc, const float* far, const int* list, int count, const int* off, int designs) {
#pragma omp parallel for collapse(2) schedule(static)
    for (int d = 0; d < designs; d++) for (int q = 0; q < count; q++) { float W[490]; rim_patch(out + ((i64)d * count + q) * 640, cb, of_design(*F, far + FAR * d), of_design(*C, far + FAR * d), Yf[d], Yc[d], (i64)d * C->nt, off, list[q], W); }
}

// the coarser nodes in a band inside the finer box, from it
void c_restrict(char* cb, const char* fb, const Level* F, const Level* C, const Sym* Yf, const float* far, const int* list, int count, const int* off, int designs) {
#pragma omp parallel for collapse(2) schedule(static)
    for (int d = 0; d < designs; d++) for (int q = 0; q < count; q++) { float W[2430]; band_patch(cb, fb, of_design(*F, far + FAR * d), of_design(*C, far + FAR * d), Yf[d], (i64)d * F->nt, (i64)d * C->nt, off, list[q], W); }
}

}
#endif

#endif

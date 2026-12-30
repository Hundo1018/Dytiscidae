// SURF3: a water surface in FLOW3's fluid.  The method of fs2d.py (Koerner et al. 2005, Thuerey 2007) on flow3.h's 27 directions and
// ten numbers a node; one grid, no levels.  Compiled by g++ for this machine (surf3.py).  The passes over the nodes are written as
// flow3.h's are, each node from its neighbours as the pass before left them, so that they can be launched on a card as they stand
// (`g_sea`); that has not been tried, and a rigid body's cells are placed by this machine alone (`c_place`).
//
// Every node is gas, water or face (or body).  A face node carries a mass beside its ten numbers; mass passes only between water and
// face nodes, with what the populations carry; what would arrive from the gas is made up from the equilibrium at the gas's density;
// a face node that fills becomes water and its gas neighbours face, one that empties becomes gas and its water neighbours face, and
// what was over or missing is shared among the face nodes next to it.  The gas has no motion of its own and no surface tension acts.
// A box's sides are walls (half a cell outside the outermost nodes) but where `Sym` puts an image.  Every sum over a node's neighbours is
// taken in an order that a mirror does not change (`cut`, `even27`), so that half a tank against a mirror is the whole tank to the last bit.
// Water that has come loose (a face node with no water node beside it and nothing under it) is a drop: a mass that flies (`drop_fly`).
//
// A step, each pass reading what the pass before left:
//   (place   where the rigid body stands now: cells it takes drop their water, cells it leaves are filled from beside)
//   fly      face nodes that have come loose become drops, drops fly on and land    settle    they change
//   post     the populations after collision, weight included        link    what the body's links will hand it, and how that goes with its velocity
//   move     they arrive; the face nodes' masses change               mark    which face nodes are full or empty
//   keep     an empty one beside a full one stays                     turn    the kinds change
//   count    how many face nodes a changed one has beside it          share   they take what is over
#ifndef SURF3_H
#define SURF3_H
#include "flow3.h"

// How a surface node weighs, and where the gas's pressure holds (2026-12-30).  Until then a surface node weighed its fill of g and the gas's
// density stood at its links: water at rest was exact, but a node's populations go as if it were full, so a blob in the air fell at its mean
// fill of g (balls of 3, 5, 8 nodes' radius: 0.63, 0.75, 0.83 g).  Weighing every node whole lets them fall (0.94, 0.98, 0.99) and makes each
// surface node hold up the water under it as if full: a tank's depth read half a node off, and rang.  So the gas's density is carried from the
// surface, which stands e - 1/2 of a node out from the node's middle, to each link along the slope of the water's own density (a plane
// through the water nodes within two steps): water at rest has the slope of its weight and a blob in fall has none.  RESULT_SURF3.md.
// Behind -DSURF3_PLACED and not the way things are done yet: with it a tank's first wave swings 3 % faster than it should on a coarse grid
// (RESULT_SURF3.md, last section).  -DSURF3_TRY_G, -DSURF3_TRY_N: the slope of the weight alone, straight up for the way out, to tell what does that.
enum { S_GAS = 0, S_WATER = 1, S_FACE = 2, S_BODY = 4, S_DROP = 8 };         // `kind & 3`: wet; `kind & 11`: it holds water.  To the water round it a drop is gas
#ifndef KAPPA
#define KAPPA 1e-3f                                             // how far past full or empty a node goes before it changes
#endif

// a design's arrays, [tile][256] from its first tile on
struct Sea {
    char *src, *dst;                                           // the ten numbers before and after a step
    unsigned char *kind, *next, *mark, *keep, *busy;           // kinds before and after; 1 full, 2 empty; the same less the empty ones that stay; [tile]: 1 it has wet nodes, 2 a face node is in it or beside it
    float *m, *n;                                              // mass before and after (water: its density)
    float *F, *give;                                           // [tile][27][256] populations after collision; what a changed node gives
};
// what the passes add up for a design, as whole numbers: 0 mass that found no face node beside it, 1 face nodes, 2 .. 4 what the links gave the body,
// 5 mass the body took with the cells it covered, 6 mass made in those it left, 7 water in the slivers its whole cells miss,
// 8 .. 10 what the links give it at rest, 11 .. 16 and take off for its velocity (xx yy zz xy xz yz), 17 .. 19 the water the wall that moves
// passes through them for each unit of its velocity;  20 the water that wall did send into the tank;  and of a body that turns, about its middle:
// 21 .. 23 the moment the links give it at rest, 24 .. 32 how the force goes with its rate of turn [3 x force + turn], 33 .. 38 the moment with it
// (as 11 .. 16), 39 the water the wall passes through its links at the velocity before, 40 .. 42 that times its place, 43 .. 48 times (r.r - r r),
// 49 .. 51 the water in the slivers times its place
enum { SEA_SUMS = 52, WBN = 20 };                               // WBN: numbers of a rigid body (`body_of`)
#define MF 1099511627776.0                                     // 2^40 a unit of mass

// Sums that come out the same whichever way round they are taken: in whole numbers, 2^-37 a unit.  ``h``: the share of the node that is in the
// box (1, 1/2, 1/4 or 1/8), so that half a tank's sums are half the whole's exactly
HD i64 cut(double v) { return (i64)(v * (MF * 0.125)); }
HD i64 part_of(i64 v, float h) { return v * (i64)(8.0f * h); }
HD double real(i64 v) { return (double)v / (MF * 0.125); }

// `collect` of flow3.h with each pair of opposite populations taken together first: a mirror changes signs and nothing else
HD St even27(const float* f) {
    float R[3], X[3], Y[3], XX[3], YY[3], XY[3];
    for (int k = 0; k < 3; k++) {
        float s0[3], s1[3], s2[3];
        for (int j = 0; j < 3; j++) { float m = f[3 * j + 9 * k], o = f[1 + 3 * j + 9 * k], p = f[2 + 3 * j + 9 * k]; s1[j] = p - m; s2[j] = p + m; s0[j] = s2[j] + o; }
        R[k] = (s0[0] + s0[2]) + s0[1]; X[k] = (s1[0] + s1[2]) + s1[1]; XX[k] = (s2[0] + s2[2]) + s2[1];
        Y[k] = s0[2] - s0[0]; YY[k] = s0[2] + s0[0]; XY[k] = s1[2] - s1[0];
    }
    float r = (R[0] + R[2]) + R[1], x = (X[0] + X[2]) + X[1], y = (Y[0] + Y[2]) + Y[1], z = R[2] - R[0], ir = 1.0f / r;
    St s;
    s.r = r - 1.0f; s.x = x * ir; s.y = y * ir; s.z = z * ir;
    s.xx = ((XX[0] + XX[2]) + XX[1]) - x * s.x - CS2 * r; s.yy = ((YY[0] + YY[2]) + YY[1]) - y * s.y - CS2 * r; s.zz = (R[2] + R[0]) - z * s.z - CS2 * r;
    s.xy = ((XY[0] + XY[2]) + XY[1]) - x * s.y; s.xz = (X[2] - X[0]) - x * s.z; s.yz = (Y[2] - Y[0]) - y * s.z;
    return s;
}

HD int dirs(int q, int a) { return (a == 0 ? q : a == 1 ? q / 3 : q / 9) % 3 - 1; }
HD float weigh_of(int q) { int n = (dirs(q, 0) != 0) + (dirs(q, 1) != 0) + (dirs(q, 2) != 0); return n == 0 ? 8.0f / 27 : n == 1 ? 2.0f / 27 : n == 2 ? 1.0f / 54 : 1.0f / 216; }

// the node at (i, j, k): 0 if a wall is there; q: a direction, as the image there has it
HD int beside(const Level& L, const Sym& Y, int i, int j, int k, i64& at, int& q) {
    int tile, c;
    if (!inside(L, i, j, k)) {
        float R[9];
        if (!into(L, Y, i, j, k, R)) return 0;
        V3 d = turn(R, v3((float)dirs(q, 0), (float)dirs(q, 1), (float)dirs(q, 2)));
        q = iround(d.x) + 1 + 3 * (iround(d.y) + 1) + 9 * (iround(d.z) + 1);
    }
    locate(L, i, j, k, tile, c);
    at = (i64)tile * NC + c;
    return 1;
}
HD int c_of(i64 at) { return (int)(at % NC); }
HD i64 pop(i64 at, int q) { return (at / NC) * 27 * NC + (i64)q * NC + at % NC; }
HD float fill_of(int kind, float m, float rho) { float e = m / rho; return kind == S_WATER ? 1.0f : kind == S_FACE ? (e < 0 ? 0.0f : e > 1 ? 1.0f : e) : 0.0f; }

// ---- post: ``g`` the pull of gravity (a velocity a step); a face node weighs what it holds
HD void sea_post(const Level& L, const Sea& S, const float* g, i64 at) {
    int k = S.kind[at];
    if (!(k & 3)) return;
    St s = get(S.src, at / NC, (int)(at % NC));
#ifdef SURF3_PLACED
    float e = 1.0f, f[27];
#else
    float e = fill_of(k, S.m[at], 1.0f + s.r), f[27];
#endif
    s.x += e * g[0]; s.y += e * g[1]; s.z += e * g[2];
    post27(s, L.tau0, L.smag, f);
#ifndef SURF3_LOOSE_MASS
    double sum = 0;                                            // what leaves is the node's mass to the last bit: in single numbers the 27 add up to it only within
    for (int q = 0; q < 27; q++) sum += f[q];                  // 1e-7, and not evenly: a tank at rest lost 2.2e-5 of its water in 8,000 steps (2026-12-23)
    f[13] += (float)(1.0 + (double)s.r - sum);
#endif
    float* F = S.F + (at / NC) * 27 * NC + at % NC;
    for (int q = 0; q < 27; q++) F[(i64)q * NC] = f[q];
}

// ---- link: what a wet node's links to the body will hand it over the pressure of still air, the body at rest (sums 8 .. 10), and what goes off
// that for each unit of the body's velocity (11 .. 16): the wall that moves sends 6 w rho (c . u) more along the link.  That water moves with
// the body, so its momentum is no force on it (GALILEI in fs2d.py): 17 .. 19 is how much of it there is for each unit of velocity
HD int whirls(const float* b) { return b[17] > 0.5f; }           // (``b``: a body's numbers from its place on: place 0, velocity 3, rate of turn 10, 17 whether it turns)
HD V3 wall_goes(const float* b, V3 r) { V3 v = v3(b[3], b[4], b[5]); return whirls(b) ? v + cross(v3(b[10], b[11], b[12]), r) : v; }     // ``r``: from the body's middle
HD void sea_link(const Level& L, const Sym& Y, const Sea& S, const float* B, i64* sums, i64 at, int i, int j, int k) {
    int kind = S.kind[at];
    if (!(kind & 3)) return;
    float rho = 0, part = 1;
    const int turn = whirls(B);
    i64 T[SEA_SUMS - 8];                                       // (the sums from 8 on)
    int have = 0;
    for (int q = 0; q < 27; q++) if (q != 13) {
        int cx = dirs(q, 0), cy = dirs(q, 1), cz = dirs(q, 2), p = q;
        i64 nb;
        if (!beside(L, Y, i - cx, j - cy, k - cz, nb, p) || S.kind[nb] != S_BODY) continue;
        if (!have) { St s = get(S.src, at / NC, (int)(at % NC)); rho = 1.0f + s.r; part = kind == S_FACE ? fill_of(kind, S.m[at], rho) : 1.0f; for (int n = 0; n < SEA_SUMS - 8; n++) T[n] = 0; have = 1; }
        float w = weigh_of(q), a = 2.0f * (S.F[pop(at, 26 - q)] - w) * part, b = 6.0f * w * rho * part;
        i64 ia = cut(a), ib = cut(b);
        T[0] -= cx * ia; T[1] -= cy * ia; T[2] -= cz * ia;
        T[3] += ib * (cx * cx); T[4] += ib * (cy * cy); T[5] += ib * (cz * cz); T[6] += ib * (cx * cy); T[7] += ib * (cx * cz); T[8] += ib * (cy * cz);
        T[9] += cx * ib; T[10] += cy * ib; T[11] += cz * ib;
        if (turn) {                                            // the link's wall stands half way to the body's cell
            V3 c = v3((float)cx, (float)cy, (float)cz), r = v3(i - 0.5f * cx - B[0], j - 0.5f * cy - B[1], k - 0.5f * cz - B[2]), t = cross(r, c);
            float m = b * dot(c, wall_goes(B, r)), cc[3] = {c.x, c.y, c.z}, tt[3] = {t.x, t.y, t.z}, rr = dot(r, r);
            for (int n = 0; n < 3; n++) { T[13 + n] -= cut(a * tt[n]); for (int o = 0; o < 3; o++) T[16 + 3 * n + o] += cut(b * cc[n] * tt[o]); }
            float ww[6] = {t.x * t.x, t.y * t.y, t.z * t.z, t.x * t.y, t.x * t.z, t.y * t.z}, in[6] = {rr - r.x * r.x, rr - r.y * r.y, rr - r.z * r.z, -r.x * r.y, -r.x * r.z, -r.y * r.z};
            for (int n = 0; n < 6; n++) { T[25 + n] += cut(b * ww[n]); T[35 + n] += cut(m * in[n]); }
            T[31] += cut(m); T[32] += cut(m * r.x); T[33] += cut(m * r.y); T[34] += cut(m * r.z);
        }
    }
    if (!have) return;
    float h = share_of(Y, i, j, k);
    for (int n = 0; n < (turn ? 41 : 12); n++) if (n != 12) addl(sums + 8 + n, part_of(T[n], h));
}

// x of A x = b for a symmetric A = (xx, yy, zz, xy, xz, yz).
// A way the nodes do not reach along has no slope to tell: a thousandth of A's mean diagonal is added to it, so that what is found there is
// nothing and not the quotient of two rounding errors (a body afloat was thrown out of the water by such a slope, 2026-12-30).
HD void solve3(const double* A_, const double* b, double* x) {
    double lift = 1e-3 * (A_[0] + A_[1] + A_[2]) / 3.0, A[6] = {A_[0] + lift, A_[1] + lift, A_[2] + lift, A_[3], A_[4], A_[5]};
    double det = A[0] * (A[1] * A[2] - A[5] * A[5]) - A[3] * (A[3] * A[2] - A[5] * A[4]) + A[4] * (A[3] * A[5] - A[1] * A[4]);
    x[0] = x[1] = x[2] = 0.0;
    if (!(lift > 0.0) || !(det > 0.0)) return;
    x[0] = (b[0] * (A[1] * A[2] - A[5] * A[5]) - A[3] * (b[1] * A[2] - A[5] * b[2]) + A[4] * (b[1] * A[5] - A[1] * b[2])) / det;
    x[1] = (A[0] * (b[1] * A[2] - A[5] * b[2]) - b[0] * (A[3] * A[2] - A[5] * A[4]) + A[4] * (A[3] * b[2] - b[1] * A[4])) / det;
    x[2] = (A[0] * (A[1] * b[2] - b[1] * A[5]) - A[3] * (A[3] * b[2] - b[1] * A[4]) + b[0] * (A[3] * A[5] - A[1] * A[4])) / det;
}
// The slope (x, y, z) of the plane r = r0 + slope . d through points, from the sums M (the upper half of sum c c', c = (1, dx, dy, dz), row by
// row) and v (sum c r).  A way the points do not reach along gets a thousandth of the mean diagonal, as in `solve3`; no points: no slope.
HD void plane4(const double* M, const double* v, double* x) {
    double A[4][5] = {{M[0], M[1], M[2], M[3], v[0]}, {M[1], M[4], M[5], M[6], v[1]}, {M[2], M[5], M[7], M[8], v[2]}, {M[3], M[6], M[8], M[9], v[3]}};
    double lift = 1e-3 * (M[4] + M[7] + M[9]) / 3.0;
    x[0] = x[1] = x[2] = 0.0;
    if (!(M[0] > 0.0) || !(lift > 0.0)) return;
    for (int a = 1; a < 4; a++) A[a][a] += lift;
    for (int a = 0; a < 4; a++) {                              // symmetric and positive: no rows need changing places
        if (!(A[a][a] > 0.0)) return;
        for (int r = a + 1; r < 4; r++) { double m = A[r][a] / A[a][a]; for (int c = a; c < 5; c++) A[r][c] -= m * A[a][c]; }
    }
    double y[4];
    for (int a = 3; a >= 0; a--) { double t = A[a][4]; for (int c = a + 1; c < 4; c++) t -= A[a][c] * y[c]; y[a] = t / A[a][a]; }
    x[0] = y[1]; x[1] = y[2]; x[2] = y[3];
}
// ---- move.  ``B``: the body's place, velocity, ..
HD void sea_move(const Level& L, const Sym& Y, const Sea& S, const float* g, const float* B, i64* sums, i64 at, int i, int j, int k) {
    int kind = S.kind[at];
    if (kind == S_DROP) { S.n[at] = S.m[at]; put(S.dst, at / NC, (int)(at % NC), get(S.src, at / NC, (int)(at % NC))); return; }
    if (!(kind & 3)) { S.n[at] = 0.0f; return; }
    St s = get(S.src, at / NC, (int)(at % NC));
    float rho = 1.0f + s.r, e = fill_of(kind, S.m[at], rho), f[27], E[27], part = kind == S_FACE ? e : 1.0f;
    int have = 0, touch = 0;
#ifdef SURF3_PLACED
    float slope[3] = {0, 0, 0}, out_[3] = {0, 0, 0};
#endif
    i64 dm = 0, sent = 0, push[3] = {0, 0, 0};
    f[13] = S.F[pop(at, 13)];
    for (int q = 0; q < 27; q++) if (q != 13) {
        int cx = dirs(q, 0), cy = dirs(q, 1), cz = dirs(q, 2), p = q;
        i64 nb;
        float back_ = S.F[pop(at, 26 - q)];                    // what left this node the other way
        if (!beside(L, Y, i - cx, j - cy, k - cz, nb, p)) { f[q] = back_; continue; }
        int kn = S.kind[nb];
        if (kn & 3) {
            f[q] = S.F[pop(nb, p)];
            if (kind == S_FACE) dm += cut((kn == S_WATER ? 1.0f : 0.5f * (e + fill_of(kn, S.m[nb], mass_at(S.src, nb / NC, (int)(nb % NC))))) * (f[q] - back_));
        } else if (kn == S_BODY) {                             // a wall that moves; the momentum is counted as the body sees it (fs2d.py, GALILEI)
            V3 go = wall_goes(B, v3(i - 0.5f * cx - B[0], j - 0.5f * cy - B[1], k - 0.5f * cz - B[2]));
            float w = weigh_of(q), more = 6.0f * w * rho * (cx * go.x + cy * go.y + cz * go.z);
            f[q] = back_ + more;
            float over = (back_ + f[q] - 2.0f * w) * part;
#ifdef SURF3_NO_GALILEI
            push[0] += cut(-cx * over); push[1] += cut(-cy * over); push[2] += cut(-cz * over);
#else
            push[0] += cut(more * part * go.x - cx * over); push[1] += cut(more * part * go.y - cy * over); push[2] += cut(more * part * go.z - cz * over);
#endif
            sent += cut(more * part);
            touch = 1;
        } else {                                               // from the gas: the equilibrium at its density and this node's velocity, both ways, less what left
#ifdef SURF3_PLACED
            // The gas's pressure holds at the surface, which stands 1 - e of a step short of where this link meets the gas: what the link is
            // given is the gas's density carried on to there along the water's own slope (this node's density less that of the wet node
            // behind it).  Water at rest has the slope of its weight and a falling blob none, so every node can weigh all it would full.
            if (!have) { St a = {0, s.x + 0.5f * g[0], s.y + 0.5f * g[1], s.z + 0.5f * g[2], 0, 0, 0, 0, 0, 0}; post27(a, L.tau0, L.smag, E); have = 1; }
            if (have == 1) {                                   // once a node: the slope of the water's density about it, and the way out of the water (the fill's slope, turned round)
                // The slope: a plane through the densities of the nodes within two steps that are water through and through.  Not this node's own density
                // nor its fellow surface nodes': those are what the links set.  A film on a body's flank has no such node near, and no slope.
                double M[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, v[4] = {0, 0, 0, 0}, C[6] = {0, 0, 0, 0, 0, 0}, d[3] = {0, 0, 0}, G[3];
                for (int dz = -2; dz <= 2; dz++) for (int dy = -2; dy <= 2; dy++) for (int dx = -2; dx <= 2; dx++) if (dx | dy | dz) {
                    int pu = 13, near = (dx >= -1 && dx <= 1 && dy >= -1 && dy <= 1 && dz >= -1 && dz <= 1);
                    i64 nu;
                    if (!beside(L, Y, i + dx, j + dy, k + dz, nu, pu) || S.kind[nu] == S_BODY) continue;      // a wall or a body: nothing is known there, and the fits do without it
                    if (S.kind[nu] == S_WATER) {
                        double r = mass_at(S.src, nu / NC, (int)(nu % NC)) - 1.0, c[4] = {1.0, (double)dx, (double)dy, (double)dz};
                        for (int a = 0, n = 0; a < 4; a++) { v[a] += c[a] * r; for (int bb = a; bb < 4; bb++) M[n++] += c[a] * c[bb]; }
                    }
                    if (!near) continue;
                    double w = weigh_of((dz + 1) * 9 + (dy + 1) * 3 + dx + 1), fe = ((S.kind[nu] & 3) ? fill_of(S.kind[nu], S.m[nu], mass_at(S.src, nu / NC, (int)(nu % NC))) : 0.0) - e;
                    C[0] += w * dx * dx; C[1] += w * dy * dy; C[2] += w * dz * dz; C[3] += w * dx * dy; C[4] += w * dx * dz; C[5] += w * dy * dz;
                    d[0] += w * dx * fe; d[1] += w * dy * fe; d[2] += w * dz * fe;
                }
                plane4(M, v, G); slope[0] = (float)G[0]; slope[1] = (float)G[1]; slope[2] = (float)G[2];
#ifdef SURF3_TRY_G
                slope[0] = 3.0f * rho * g[0]; slope[1] = 3.0f * rho * g[1]; slope[2] = 3.0f * rho * g[2];
#endif
                solve3(C, d, G);
                double len = sqrt(G[0] * G[0] + G[1] * G[1] + G[2] * G[2]);
                for (int c3 = 0; c3 < 3; c3++) out_[c3] = len > 1e-12 ? (float)(-G[c3] / len) : 0.0f;
#ifdef SURF3_TRY_N
                out_[0] = out_[1] = 0.0f; out_[2] = 1.0f;
#endif
                have = 2;
            }
            // the surface stands e - 1/2 out from this node's middle, the link half a step towards the gas: the gas's density carried from the one to the other
            float on = slope[0] * (-0.5f * cx - (e - 0.5f) * out_[0]) + slope[1] * (-0.5f * cy - (e - 0.5f) * out_[1]) + slope[2] * (-0.5f * cz - (e - 0.5f) * out_[2]);
            f[q] = (1.0f + on) * (E[q] + E[26 - q]) - back_;
#else
            if (!have) { St a = {0, s.x + 0.5f * e * g[0], s.y + 0.5f * e * g[1], s.z + 0.5f * e * g[2], 0, 0, 0, 0, 0, 0}; post27(a, L.tau0, L.smag, E); have = 1; }
            f[q] = E[q] + E[26 - q] - back_;
#endif
        }
    }
    St t = even27(f);
#ifndef SURF3_LOOSE_MASS
    double sum = 0;
    for (int q = 0; q < 27; q++) sum += f[q];
    t.r = (float)(sum - 1.0);                                  // (the same, of what arrives)
#endif
    put(S.dst, at / NC, (int)(at % NC), t);
    S.n[at] = kind == S_FACE ? (float)((double)S.m[at] + real(dm + sent)) : 1.0f + t.r;
    if (touch) { float h = share_of(Y, i, j, k); for (int c = 0; c < 3; c++) addl(sums + 2 + c, part_of(push[c], h)); addl(sums + 20, part_of(sent, h)); }
}

// whether a node of a kind stands beside this one (a drop counts as gas); ``a``: the array looked at
HD int round_(const Level& L, const Sym& Y, const unsigned char* a, int i, int j, int k, int what) {
    for (int q = 0; q < 27; q++) if (q != 13) {
        i64 nb;
        int p = q;
        if (beside(L, Y, i + dirs(q, 0), j + dirs(q, 1), k + dirs(q, 2), nb, p) && (a[nb] == what || (what == S_GAS && a[nb] == S_DROP))) return 1;
    }
    return 0;
}

HD void sea_mark(const Level& L, const Sym& Y, const Sea& S, i64 at, int i, int j, int k) {
    S.mark[at] = 0; S.give[at] = 0.0f;
    if (S.kind[at] != S_FACE) return;
    float rho = mass_at(S.dst, at / NC, (int)(at % NC)), m = S.n[at];
    if (m > (1.0f + KAPPA) * rho || !round_(L, Y, S.kind, i, j, k, S_GAS)) S.mark[at] = 1;
    else if (m < -KAPPA * rho || (m < 0.1f * rho && !round_(L, Y, S.kind, i, j, k, S_WATER))) S.mark[at] = 2;
}
HD void sea_keep(const Level& L, const Sym& Y, const Sea& S, i64 at, int i, int j, int k) {
    int m = S.mark[at];
    S.keep[at] = (unsigned char)(m == 2 && round_(L, Y, S.mark, i, j, k, 1) ? 0 : m);
}
HD void sea_turn(const Level& L, const Sym& Y, const Sea& S, i64 at, int i, int j, int k) {
    int kind = S.kind[at], to = kind, tile = (int)(at / NC), c = (int)(at % NC);
    if (kind == S_FACE && S.keep[at]) {
        float rho = mass_at(S.dst, tile, c);
        if (S.keep[at] == 1) { to = S_WATER; S.give[at] = S.n[at] - rho; S.n[at] = rho; }
        else { to = S_GAS; S.give[at] = S.n[at]; S.n[at] = 0.0f; }
    } else if (kind == S_DROP && round_(L, Y, S.keep, i, j, k, 1)) {                             // the water has come up to it: a face node with what it holds, going as it goes
        St a = get(S.dst, tile, c), t = {0, a.x, a.y, a.z, 0, 0, 0, 0, 0, 0};
        put(S.dst, tile, c, t);
        to = S_FACE;
    } else if (kind == S_GAS && round_(L, Y, S.keep, i, j, k, 1)) {                              // it begins at its wet neighbours' mean, with nothing in it
        St a = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        i64 A[4] = {0, 0, 0, 0};
        double n = 0.0, P[6] = {0, 0, 0, 0, 0, 0};          // (the neighbours' second moments, for a node that weighs whole from its first step)
        for (int q = 0; q < 27; q++) if (q != 13) {
            i64 nb;
            int p = q, ii = i + dirs(q, 0), jj = j + dirs(q, 1), kk = k + dirs(q, 2);
            if (!beside(L, Y, ii, jj, kk, nb, p) || !(S.kind[nb] & 3)) continue;
            St b = fetch(S.dst, L, Y, 0, ii, jj, kk);
#ifdef SURF3_PLACED
            { i64 n2; int p2 = q, i2 = i + 2 * dirs(q, 0), j2 = j + 2 * dirs(q, 1), k2 = k + 2 * dirs(q, 2);        // the water's density carried on to here along its own slope: at its
              if (beside(L, Y, i2, j2, k2, n2, p2) && (S.kind[n2] & 3)) b.r = 2.0f * b.r - fetch(S.dst, L, Y, 0, i2, j2, k2).r; }   // neighbours' mean a new node stood a step deeper than it is, and the tank rang
#endif
            A[0] += cut(b.r); A[1] += cut(b.x); A[2] += cut(b.y); A[3] += cut(b.z); n += 1.0;
            P[0] += b.xx; P[1] += b.yy; P[2] += b.zz; P[3] += b.xy; P[4] += b.xz; P[5] += b.yz;
        }
        n = 1.0 / (n > 0 ? n : 1.0);
        a.r = (float)(n * real(A[0])); a.x = (float)(n * real(A[1])); a.y = (float)(n * real(A[2])); a.z = (float)(n * real(A[3]));
#ifdef SURF3_PLACED
        a.xx = (float)(n * P[0]); a.yy = (float)(n * P[1]); a.zz = (float)(n * P[2]); a.xy = (float)(n * P[3]); a.xz = (float)(n * P[4]); a.yz = (float)(n * P[5]);
#endif
        put(S.dst, tile, c, a);
        to = S_FACE; S.n[at] = 0.0f;
    } else if (kind == S_WATER && round_(L, Y, S.keep, i, j, k, 2)) to = S_FACE;
    S.next[at] = (unsigned char)to;
}
HD void sea_count(const Level& L, const Sym& Y, const Sea& S, i64* sums, i64 at, int i, int j, int k) {
    float h = share_of(Y, i, j, k);
    if (S.next[at] == S_FACE) addl(sums + 1, (i64)((double)h * 1048576.0));
    if (S.give[at] == 0.0f) return;
    int n = 0;
    for (int q = 0; q < 27; q++) if (q != 13) { i64 nb; int p = q; n += beside(L, Y, i + dirs(q, 0), j + dirs(q, 1), k + dirs(q, 2), nb, p) && S.next[nb] == S_FACE; }
    if (n) S.give[at] /= n;
    else { addl(sums, part_of(cut(S.give[at]), h)); S.give[at] = 0.0f; }
}
// ``rest``: what each face node takes of the mass that had none beside it
HD void sea_share(const Level& L, const Sym& Y, const Sea& S, float rest, i64 at, int i, int j, int k) {
    if (S.next[at] != S_FACE) return;
    i64 m = 0;
    for (int q = 0; q < 27; q++) if (q != 13) { i64 nb; int p = q; if (beside(L, Y, i + dirs(q, 0), j + dirs(q, 1), k + dirs(q, 2), nb, p)) m += cut(S.give[nb]); }
    S.n[at] = (float)((double)S.n[at] + rest + real(m));
}

// ---- rest: what is still to be shared among all the face nodes of a design, and what each takes of it in this step (grav[3]):
//   - what was over when a changed node found no face node beside it;
//   - what the body's moving made or lost.  The wall that moves sends water ahead of it and takes it in behind (20), a little every step; the cells it
//     covers drop theirs (5) and those it leaves are made up from beside (6), a cell at a time.  The water outside the body's true outline stays the
//     same, so what stands in the cells may change only by the water in the slivers between that outline and the whole cells (7); the rest of it is
//     a mistake, and is put back.  (Until 2026-12-28 it was not: a tank with a body in it gained or lost up to a hundredth of its water.)
// No face node takes more than KAPPA in a step, by which it is not told full from not full; what is left over waits, and is counted (rest[0]).
//   rest [4] (double): what is still to be shared, how much has been shared so far, the water in the slivers a step ago, 1 from its first step on
HD void sea_rest(const i64* sums, float* grav, double* rest) {
    double lost = (double)sums[0] / MF + rest[0], faces = (double)sums[1] / 1048576.0, sliver = (double)sums[7] / MF;
#ifndef SURF3_BODY_LEAKS
    lost -= (double)sums[20] / MF;
    if (rest[3] > 0.5) lost += sliver - rest[2] - (double)(sums[6] - sums[5]) / MF;      // (the cells a body takes where it is put down were never water)
#endif
    rest[2] = sliver; rest[3] = 1.0;
    double each = faces > 0.0 ? lost / (faces > 1.0 ? faces : 1.0) : 0.0;
    grav[3] = (float)(each > KAPPA ? KAPPA : each < -KAPPA ? -KAPPA : each);
    double went = (double)grav[3] * faces;
    rest[0] = lost - went; rest[1] += went < 0 ? -went : went;
}

// ---------------------------------------------------------------- drops
// Mass passes between nodes by what their populations carry, and to a gas node by nothing: water that is one node thick, with no water node beside
// it, has nowhere to go and hung where it was left.  A piece that small has no flow of its own; what it does is fall.  So a face node with no
// water node beside it and nothing under it becomes a drop: a mass with a velocity and a place, as Thuerey, Ruede and Stamminger (2006) take drops
// out of the water as particles and give their mass back where they come down.  Here the particle is kept in the node it is in (its mass in `m`, its
// velocity in the ten numbers, how far it stands from the node's middle in the places of xx, yy, zz), so no list is needed, on the card either.
// It takes g a step and nothing else (no drag); where it is past half way to the next node it goes over; two that meet are one; on a face node it
// adds its mass and momentum to that node's; at a wall or a body it stops and is a face node again.
HD int under_(const float* g) {                                // the direction gravity pulls in, as a node beside (13: none)
    float a[3] = {fabsf(g[0]), fabsf(g[1]), fabsf(g[2])};
    int n = a[0] >= a[1] && a[0] >= a[2] ? 0 : a[1] >= a[2] ? 1 : 2, by = n == 0 ? 1 : n == 1 ? 3 : 9;
    return a[n] == 0.0f ? 13 : 13 + (g[n] > 0 ? by : -by);
}
HD int is_loose(const Level& L, const Sym& Y, const Sea& S, const float* g, i64 at, int i, int j, int k) {
    if (S.kind[at] != S_FACE || !(S.m[at] > 0.0f)) return 0;
    const int u = under_(g);
    if (u != 13) {
        i64 nb;
        int p = u;
        if (!beside(L, Y, i + dirs(u, 0), j + dirs(u, 1), k + dirs(u, 2), nb, p) || (S.kind[nb] != S_GAS && S.kind[nb] != S_DROP)) return 0;
        return !round_(L, Y, S.kind, i, j, k, S_WATER);
    }
    for (int q = 0; q < 27; q++) if (q != 13) {                // no weight: only what touches nothing at all
        i64 nb;
        int p = q;
        if (!beside(L, Y, i + dirs(q, 0), j + dirs(q, 1), k + dirs(q, 2), nb, p) || (S.kind[nb] != S_GAS && S.kind[nb] != S_DROP)) return 0;
    }
    return 1;
}
// a drop a step later, in its own node's axes: 13 it stays in its node, 27 something stops it, else the direction in which it leaves
HD int flown(const Level& L, const Sym& Y, const Sea& S, const float* g, i64 at, St& s) {
    int tile = (int)(at / NC), c = (int)(at % NC), i = (tile % L.nx) * TX + (c & 7), j = (tile / L.nx) % L.ny * TY + ((c >> 3) & 7), k = tile / (L.nx * L.ny) * TZ + (c >> 6);
    s = get(S.src, tile, c);
    s.x += g[0]; s.y += g[1]; s.z += g[2];
    s.xx += s.x; s.yy += s.y; s.zz += s.z;
    int d[3] = {s.xx > 0.5f ? 1 : s.xx < -0.5f ? -1 : 0, s.yy > 0.5f ? 1 : s.yy < -0.5f ? -1 : 0, s.zz > 0.5f ? 1 : s.zz < -0.5f ? -1 : 0};
    int q = 13 + d[0] + 3 * d[1] + 9 * d[2], p = q;
    i64 nb;
    if (q == 13) return 13;
    if (beside(L, Y, i + d[0], j + d[1], k + d[2], nb, p) && S.kind[nb] != S_BODY) { s.xx -= d[0]; s.yy -= d[1]; s.zz -= d[2]; return q; }
    int stop[3] = {0, 0, 0}, any = 0;
    for (int a = 0; a < 3; a++) if (d[a]) { p = 13; if (!beside(L, Y, i + (a == 0 ? d[0] : 0), j + (a == 1 ? d[1] : 0), k + (a == 2 ? d[2] : 0), nb, p) || S.kind[nb] == S_BODY) stop[a] = any = 1; }
    if (stop[0] || (!any && d[0])) s.x = 0.0f;
    if (stop[1] || (!any && d[1])) s.y = 0.0f;
    if (stop[2] || (!any && d[2])) s.z = 0.0f;
    return 27;
}
// what stands in a node once every drop has flown: its own (if it stays) and those that come over (into `next`, `n` and `dst`; 255: no change)
HD void drop_fly(const Level& L, const Sym& Y, const Sea& S, const float* g, i64 at, int i, int j, int k) {
    const int kind = S.kind[at], tile = (int)(at / NC), near = S.busy[tile] & 16;
    S.next[at] = 255;
#ifndef SURF3_DROPS_HANG
    if (kind == S_BODY || kind == S_WATER) return;             // (no gas node, and so no drop, stands beside a water node)
    int to = kind, change = 0;
    i64 M = 0, V[3] = {0, 0, 0}, O[3] = {0, 0, 0};
    St own = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    if (kind == S_FACE) {
        own = get(S.src, tile, c_of(at));
        if (is_loose(L, Y, S, g, at, i, j, k)) { to = S_DROP; change = 1; }
        float m = S.m[at] > 0.0f ? S.m[at] : 0.0f;
        M = cut(m); V[0] = cut(m * own.x); V[1] = cut(m * own.y); V[2] = cut(m * own.z);
    } else if (kind == S_DROP) {
        int go = flown(L, Y, S, g, at, own);
        float m = S.m[at];
        change = 1; to = go == 13 ? S_DROP : go == 27 ? S_FACE : S_GAS;
        if (to != S_GAS) { M = cut(m); V[0] = cut(m * own.x); V[1] = cut(m * own.y); V[2] = cut(m * own.z); if (to == S_DROP) { O[0] = cut(m * own.xx); O[1] = cut(m * own.yy); O[2] = cut(m * own.zz); } }
    }
    double came = 0.0;
    if (near) for (int q = 0; q < 27; q++) if (q != 13) {
        i64 nb;
        int p = q, ii = i - dirs(q, 0), jj = j - dirs(q, 1), kk = k - dirs(q, 2);
        if (!beside(L, Y, ii, jj, kk, nb, p) || S.kind[nb] != S_DROP) continue;
        St s;
        if (flown(L, Y, S, g, nb, s) != p) continue;
        V3 v = v3(s.x, s.y, s.z), o = v3(s.xx, s.yy, s.zz);
        if (!inside(L, ii, jj, kk)) {                          // (it comes through an image: from its axes to this node's)
            float R[9];
            into(L, Y, ii, jj, kk, R);
            v = back(R, v); o = back(R, o);
        }
        float m = S.m[nb];
        M += cut(m); V[0] += cut(m * v.x); V[1] += cut(m * v.y); V[2] += cut(m * v.z); O[0] += cut(m * o.x); O[1] += cut(m * o.y); O[2] += cut(m * o.z);
        came += m; change = 1;
        if (to == S_GAS) to = S_DROP;
    }
    if (!change) return;
    double one = M > 0 ? 1.0 / real(M) : 0.0;
    St t = {0, (float)(one * real(V[0])), (float)(one * real(V[1])), (float)(one * real(V[2])), 0, 0, 0, 0, 0, 0};
    if (to == S_DROP) { t.xx = (float)(one * real(O[0])); t.yy = (float)(one * real(O[1])); t.zz = (float)(one * real(O[2])); }
    if (kind == S_FACE && to == S_FACE) { t.r = own.r; t.xx = own.xx; t.yy = own.yy; t.zz = own.zz; t.xy = own.xy; t.xz = own.xz; t.yz = own.yz; }
    S.next[at] = (unsigned char)to;
    S.n[at] = to == S_GAS ? 0.0f : kind == S_FACE ? (float)((double)S.m[at] + came) : (float)real(M);
    put(S.dst, tile, c_of(at), t);
#endif
}
HD void drop_settle(const Sea& S, i64 at) {
    if (S.next[at] == 255) return;
    S.kind[at] = S.next[at]; S.m[at] = S.n[at];
    put(S.src, at / NC, c_of(at), get(S.dst, at / NC, c_of(at)));
}

// ---------------------------------------------------------------- a rigid body
// its shape: 0 none, 1 a box, 2 an ellipsoid, 3 a cylinder along y; half-axes a, b, c along its own axes, which stand turned about y by its lean
// (nose down, as `design3.turn_y` turns a machine's body); the share of a cell it covers, from 4 x 4 x 4 points.  One that may turn (cross3.h)
// has beside its lean an attitude, a unit quaternion as flow3.h keeps it, and a rate of turn
//   [WBN]: shape, place (3), velocity (3), half-axes (3), lean in radians, rate of turn (3), the quaternion's vector (3) and its scalar less one, 1 if it turns
struct Rigid { int shape; float x, y, z, u, v, w, a, b, c, co, si; int turn; float ox, oy, oz, R[9]; };        // R: from the box's axes to its own
HD float reach_of(const Rigid& B, int axis) {                  // how far it goes along x, y, z at most
    float m = B.a > B.c ? B.a : B.c;
    if (B.turn) return m > B.b ? m : B.b;
    return axis == 1 ? B.b : B.si == 0.0f ? (axis == 0 ? B.a : B.c) : m;
}
HD V3 goes_at(const Rigid& B, int i, int j, int k) { V3 v = v3(B.u, B.v, B.w); return B.turn ? v + cross(v3(B.ox, B.oy, B.oz), v3(i - B.x, j - B.y, k - B.z)) : v; }
HD float covered(const Rigid& B, int i, int j, int k) {
    float dx = i - B.x, dy = j - B.y, dz = k - B.z;
    if (fabsf(dx) > reach_of(B, 0) + 1 || fabsf(dy) > reach_of(B, 1) + 1 || fabsf(dz) > reach_of(B, 2) + 1) return 0.0f;
    int n = 0;
    for (int p = 0; p < 64; p++) {
        float X = dx + ((p & 3) + 0.5f) * 0.25f - 0.5f, Z = dz + ((p >> 4) + 0.5f) * 0.25f - 0.5f;
        float x = (B.co * X + B.si * Z) / B.a, y = (dy + (((p >> 2) & 3) + 0.5f) * 0.25f - 0.5f) / B.b, z = (B.co * Z - B.si * X) / B.c;
        if (B.turn) { const float Y = dy + (((p >> 2) & 3) + 0.5f) * 0.25f - 0.5f; x = (B.R[0] * X + B.R[1] * Y + B.R[2] * Z) / B.a; y = (B.R[3] * X + B.R[4] * Y + B.R[5] * Z) / B.b; z = (B.R[6] * X + B.R[7] * Y + B.R[8] * Z) / B.c; }
        n += B.shape == 1 ? fabsf(x) <= 1 && fabsf(y) <= 1 && fabsf(z) <= 1 : B.shape == 2 ? x * x + y * y + z * z <= 1 : x * x + z * z <= 1 && fabsf(y) <= 1;
    }
    return n / 64.0f;
}
HD Rigid body_of(const float* b) {
    Rigid B;
    B.shape = (int)b[0]; B.x = b[1]; B.y = b[2]; B.z = b[3]; B.u = b[4]; B.v = b[5]; B.w = b[6]; B.a = b[7]; B.b = b[8]; B.c = b[9];
    B.co = 1.0f; B.si = 0.0f; B.turn = b[18] > 0.5f; B.ox = b[11]; B.oy = b[12]; B.oz = b[13];
    if (!B.shape) return B;
    B.co = cosf(b[10]); B.si = sinf(b[10]);
    if (B.turn) {                                              // the attitude undone, then the lean
        V3 u = v3(b[14], b[15], b[16]);
        float w = 1.0f + b[17];
        for (int c = 0; c < 3; c++) {                          // column c: where the box's axis c lies in the body's axes
            V3 x = v3(c == 0 ? 1.0f : 0.0f, c == 1 ? 1.0f : 0.0f, c == 2 ? 1.0f : 0.0f), t = -2.0f * cross(u, x), q = x + w * t - cross(u, t);
            B.R[c] = B.co * q.x + B.si * q.z; B.R[3 + c] = q.y; B.R[6 + c] = B.co * q.z - B.si * q.x;
        }
    }
    return B;
}

// ---- the body's cells for where it now stands, in four passes (8 .. 11), each reading what the one before left:
//   decide   which nodes it takes and which it leaves, all from the kinds as they are (into `next`, `n` and `mark`; a node it leaves gets its
//            numbers from the wet nodes beside it, into `dst`);   apply   they change
//   face     no water node is left touching the gas (gas does not change here, so each node can be done where it stands)
//   sliver   the body's cells are whole cells, its true edge lies up to half a cell off: the water in that sliver is lift that the cells miss
// (`c_place` below runs the four over the nodes near the body alone: surf3.py's tank uses it.)
HD int near_body(const Level& L, const Rigid& B, int i, int j, int k, int pad) {
    float c[3] = {B.x, B.y, B.z}, r[3] = {reach_of(B, 0), reach_of(B, 1), reach_of(B, 2)};
    int N[3] = {L.NX, L.NY, L.NZ}, q[3] = {i, j, k};
    for (int a = 0; a < 3; a++) {
        float l = c[a] - r[a] - pad, h = c[a] + r[a] + pad;
        int lo = l < 0 ? 0 : (int)floorf(l), hi = h > N[a] - 1 ? N[a] - 1 : (int)ceilf(h);
        if (q[a] < lo || q[a] > hi) return 0;
    }
    return 1;
}
HD void place_decide(const Level& L, const Sym& Y, const Sea& S, const Rigid& B, i64* sums, i64 at, int i, int j, int k) {
    if (!B.shape || !near_body(L, B, i, j, k, 2)) return;
    int tile = (int)(at / NC), c = (int)(at % NC), kind = S.kind[at];
    float e = covered(B, i, j, k), h = share_of(Y, i, j, k);
    S.next[at] = 255; S.mark[at] = 0;
    if (e >= 0.5f && kind != S_BODY) {
        if (kind & 11) addl(sums + 5, part_of(cut(S.m[at]), h));
        S.next[at] = S_BODY; S.n[at] = 0.0f;
    } else if (e < 0.5f && kind == S_BODY) {
        float n = 0, r = 0, f = 0;
        i64 rs = 0, fs = 0;
        int gas = 0;
        for (int q = 0; q < 27; q++) if (q != 13) {
            i64 nb;
            int p = q, ii = i + dirs(q, 0), jj = j + dirs(q, 1), kk = k + dirs(q, 2);
            if (!beside(L, Y, ii, jj, kk, nb, p)) continue;
            int kn = S.kind[nb];
            if (kn == S_GAS || kn == S_DROP) gas = 1;
            if (!(kn & 3) || covered(B, ii, jj, kk) >= 0.5f) continue;
            float rn = mass_at(S.src, nb / NC, (int)(nb % NC));
            n += 1; rs += cut(rn - 1.0f); fs += cut(fill_of(kn, S.m[nb], rn));
        }
        if (n > 0) { r = (float)(real(rs) / n); f = (float)(real(fs) / n); }
        int to = n == 0 ? S_GAS : gas ? S_FACE : S_WATER;
        V3 u = goes_at(B, i, j, k);
        St t = {n > 0 ? r : 0.0f, u.x, u.y, u.z, 0, 0, 0, 0, 0, 0};
        float m = to == S_WATER ? 1.0f + r : to == S_FACE ? (1.0f + r) * f : 0.0f;
        addl(sums + 6, part_of(cut(m), h));
        S.next[at] = (unsigned char)to; S.n[at] = m; S.mark[at] = 1;
        put(S.dst, tile, c, t);
    }
}
HD void place_apply(const Level& L, const Sea& S, const Rigid& B, i64 at, int i, int j, int k) {
    if (!B.shape || !near_body(L, B, i, j, k, 2) || S.next[at] == 255) return;
    S.kind[at] = S.next[at]; S.m[at] = S.n[at];
    if (S.mark[at]) put(S.src, at / NC, (int)(at % NC), get(S.dst, at / NC, (int)(at % NC)));
}
HD void place_face(const Level& L, const Sym& Y, const Sea& S, const Rigid& B, i64 at, int i, int j, int k) {
    if (!B.shape || !near_body(L, B, i, j, k, 4)) return;
    if (S.kind[at] == S_WATER && round_(L, Y, S.kind, i, j, k, S_GAS)) S.kind[at] = S_FACE;
}
HD void place_sliver(const Level& L, const Sym& Y, const Sea& S, const Rigid& B, i64* sums, i64 at, int i, int j, int k) {
    if (!B.shape || !near_body(L, B, i, j, k, 2)) return;
    int kind = S.kind[at];
    float dd = covered(B, i, j, k) - (kind == S_BODY ? 1.0f : 0.0f);
    if (dd == 0.0f) return;
    float wet;
    if (kind != S_BODY) wet = fill_of(kind, S.m[at], mass_at(S.src, at / NC, (int)(at % NC)));
    else {
        float n = 0;
        i64 f = 0;
        for (int q = 0; q < 27; q++) if (q != 13) {
            i64 nb;
            int p = q;
            if (!beside(L, Y, i + dirs(q, 0), j + dirs(q, 1), k + dirs(q, 2), nb, p) || S.kind[nb] == S_BODY) continue;
            n += 1; f += cut(fill_of(S.kind[nb], S.m[nb], mass_at(S.src, nb / NC, (int)(nb % NC))));
        }
        wet = n > 0 ? (float)(real(f) / n) : 0.0f;
    }
    float h = share_of(Y, i, j, k);
    addl(sums + 7, part_of(cut(dd * wet), h));
    if (B.turn) { addl(sums + 49, part_of(cut(dd * wet * (i - B.x)), h)); addl(sums + 50, part_of(cut(dd * wet * (j - B.y)), h)); addl(sums + 51, part_of(cut(dd * wet * (k - B.z)), h)); }
}

// ---------------------------------------------------------------- the passes, here and on the card
HD Sea sea_of(const Sea& S, const Level& L, int d) {
    i64 t = (i64)d * L.nt, n = t * NC;
    Sea R = {S.src + t * TILE_BYTES, S.dst + t * TILE_BYTES, S.kind + n, S.next + n, S.mark + n, S.keep + n, S.busy + t, S.m + n, S.n + n, S.F + 27 * n, S.give + n};
    return R;
}
// which tiles have anything to do (`busy`): 1 wet nodes in it; 2 a face node in it or in a tile beside it (round the box too: more than is
// needed, never less); 4 a face node or a drop in it; 8 a drop in it; 16 a drop in it or in a tile beside it
HD void scan_one(const Sea& S, int t) {
    int wet = 0, f = 0, drop = 0;
    const unsigned char* k = S.kind + (i64)t * NC;
    for (int c = 0; c < NC; c++) { wet |= k[c] & 11; f |= k[c] & (S_FACE | S_DROP); drop |= k[c] & S_DROP; }
    S.busy[t] = (unsigned char)((wet ? 1 : 0) | (f ? 4 : 0) | (drop ? 8 : 0));
}
HD void scan_two(const Level& L, const Sea& S, int t) {
    int x = t % L.nx, y = (t / L.nx) % L.ny, z = t / (L.nx * L.ny), more = 0;
    for (int a = -1; a <= 1; a++) for (int b = -1; b <= 1; b++) for (int c = -1; c <= 1; c++)
        more |= S.busy[((z + c + L.nz) % L.nz * L.ny + (y + b + L.ny) % L.ny) * L.nx + (x + a + L.nx) % L.nx];
    if (more & 12) S.busy[t] |= (unsigned char)((more & 4 ? 2 : 0) | (more & 8 ? 16 : 0));
}
// a tile with nothing to do in a pass: what the pass leaves behind there all the same.  (The body's passes look where the body is themselves.)
HD int sea_idle(int pass, const Sea& S, int tile, i64 at) {
    int busy = S.busy[tile];
    if (pass >= 12) return !(busy & 2);                        // (drops: neither pass looks at a tile with no face node and no drop near)
    if (pass >= 8) return 0;
    if (pass <= 1 || pass == 7) { if (busy & 1) return 0; if (pass == 1) S.n[at] = 0.0f; return 1; }
    if (busy & 2) return 0;                                    // no face node near: nothing is marked, nothing changes
    if (pass == 2) { S.mark[at] = 0; S.give[at] = 0.0f; } else if (pass == 3) S.keep[at] = 0; else if (pass == 4) S.next[at] = S.kind[at];
    return 1;
}
// one pass over a node of design d.  ``grav`` [4]: gravity, and what each face node takes of the rest;  ``b``: the design's ``bodies`` [WBN]
// (`body_of`) from its place on
HD void sea_node(int pass, const Level& L, const Sym& Y, const Sea& S, const float* g, const float* b, i64* sums, int tile, int c) {
    int i = (tile % L.nx) * TX + (c & 7), j = (tile / L.nx) % L.ny * TY + ((c >> 3) & 7), k = tile / (L.nx * L.ny) * TZ + (c >> 6);
    i64 at = (i64)tile * NC + c;
    if (sea_idle(pass, S, tile, at) || !inside(L, i, j, k)) return;
    if (pass == 0) sea_post(L, S, g, at);
    else if (pass == 1) sea_move(L, Y, S, g, b, sums, at, i, j, k);
    else if (pass == 2) sea_mark(L, Y, S, at, i, j, k);
    else if (pass == 3) sea_keep(L, Y, S, at, i, j, k);
    else if (pass == 4) sea_turn(L, Y, S, at, i, j, k);
    else if (pass == 5) sea_count(L, Y, S, sums, at, i, j, k);
    else if (pass == 6) sea_share(L, Y, S, g[3], at, i, j, k);
    else if (pass == 7) sea_link(L, Y, S, b, sums, at, i, j, k);
    else if (pass == 8) place_decide(L, Y, S, body_of(b - 1), sums, at, i, j, k);
    else if (pass == 9) place_apply(L, S, body_of(b - 1), at, i, j, k);
    else if (pass == 10) place_face(L, Y, S, body_of(b - 1), at, i, j, k);
    else if (pass == 11) place_sliver(L, Y, S, body_of(b - 1), sums, at, i, j, k);
    else if (pass == 12) drop_fly(L, Y, S, g, at, i, j, k);
    else if (pass == 13) drop_settle(S, at);
}

#ifdef __CUDACC__
// a block a tile, a thread a node
extern "C" __global__ void g_sea(int pass, const Level L0, const Sym* Y, const Sea S, const float* fars, const float* grav, const float* bodies, i64* sums) {
    int d = blockIdx.x / L0.nt;
    const Level L = of_design(L0, fars + FAR * d);
    sea_node(pass, L, Y[d], sea_of(S, L, d), grav + 4 * d, bodies + WBN * d + 1, sums + SEA_SUMS * d, blockIdx.x % L0.nt, threadIdx.x);
}
// a thread a tile
extern "C" __global__ void g_scan(int part, const Level L, const Sea S, int designs) {
    i64 q = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= (i64)designs * L.nt) return;
    if (part) scan_two(L, sea_of(S, L, (int)(q / L.nt)), (int)(q % L.nt)); else scan_one(sea_of(S, L, (int)(q / L.nt)), (int)(q % L.nt));
}
extern "C" __global__ void g_rest(const i64* sums, float* grav, double* rest, int designs) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < designs) sea_rest(sums + SEA_SUMS * d, grav + 4 * d, rest + 4 * d);
}
#else
#include <vector>
#include <xmmintrin.h>
// numbers too small to be kept as others are make this processor many times slower (a thin tank at rest ran at a twentieth of its speed): they count as nothing
static inline void no_tiny() { _mm_setcsr(_mm_getcsr() | 0x8040); }
extern "C" {

int c_sea_sizes(int* n) { n[0] = (int)sizeof(Sea); n[1] = SEA_SUMS; n[2] = TILE_BYTES; return (int)sizeof(Level); }

void c_scan(const Level* L, const Sea* S0, int designs) {
    for (int part = 0; part < 2; part++)
#pragma omp parallel for schedule(static)
        for (int q = 0; q < designs * L->nt; q++) { const Sea S = sea_of(*S0, *L, q / L->nt); if (part) scan_two(*L, S, q % L->nt); else scan_one(S, q % L->nt); }
}

void c_sea(int pass, const Level* L0, const Sym* Y, const Sea* S0, const float* fars, const float* grav, const float* bodies, i64* sums, int designs) {
#pragma omp parallel
    {
        no_tiny();
        std::vector<i64> mine((size_t)designs * SEA_SUMS, 0);
#pragma omp for schedule(dynamic, 4)
        for (int b = 0; b < designs * L0->nt; b++) {
            int d = b / L0->nt, t = b % L0->nt;
            const Level L = of_design(*L0, fars + FAR * d);
            Sea S = sea_of(*S0, L, d);
            for (int c = 0; c < NC; c++) sea_node(pass, L, Y[d], S, grav + 4 * d, bodies + WBN * d + 1, mine.data() + SEA_SUMS * d, t, c);
        }
#pragma omp critical
        for (int q = 0; q < designs * SEA_SUMS; q++) sums[q] += mine[q];
    }
}

// The body's cells for where it now stands, of one design (`place_decide` .. `place_sliver` over the nodes near it)
static void bbox(const Level& L, const Rigid& B, int* lo, int* hi, int pad) {
    float c[3] = {B.x, B.y, B.z}, r[3] = {reach_of(B, 0), reach_of(B, 1), reach_of(B, 2)};
    int N[3] = {L.NX, L.NY, L.NZ};
    for (int a = 0; a < 3; a++) {
        float l = c[a] - r[a] - pad, h = c[a] + r[a] + pad;
        lo[a] = l < 0 ? 0 : (int)floorf(l);
        hi[a] = h > N[a] - 1 ? N[a] - 1 : (int)ceilf(h);
    }
}
void c_rest(const i64* sums, float* grav, double* rest, int designs) { for (int d = 0; d < designs; d++) sea_rest(sums + SEA_SUMS * d, grav + 4 * d, rest + 4 * d); }

void c_place(const Level* L0, const Sym* Ys, const Sea* S0, const float* fars, const float* bodies, i64* sums_, int d) {
    const Level L = of_design(*L0, fars + FAR * d);
    const Sym& Y = Ys[d];
    Sea S = sea_of(*S0, L, d);
    const Rigid B = body_of(bodies + WBN * d);
    i64* sums = sums_ + SEA_SUMS * d;
    if (!B.shape) return;
    no_tiny();
    for (int part = 0; part < 4; part++) {
        int lo[3], hi[3];
        bbox(L, B, lo, hi, part == 2 ? 4 : 2);
        for (int k = lo[2]; k <= hi[2]; k++) for (int j = lo[1]; j <= hi[1]; j++) for (int i = lo[0]; i <= hi[0]; i++) {
            int tile, c;
            locate(L, i, j, k, tile, c);
            i64 at = (i64)tile * NC + c;
            if (part == 0) place_decide(L, Y, S, B, sums, at, i, j, k);
            else if (part == 1) place_apply(L, S, B, at, i, j, k);
            else if (part == 2) place_face(L, Y, S, B, at, i, j, k);
            else place_sliver(L, Y, S, B, sums, at, i, j, k);
        }
    }
}
void c_places(const Level* L, const Sym* Y, const Sea* S, const float* fars, const float* bodies, i64* sums, int designs) { for (int d = 0; d < designs; d++) c_place(L, Y, S, fars, bodies, sums, d); }

}
#endif
#endif

// SURF3: a water surface in FLOW3's fluid.  The method of fs2d.py (Koerner et al. 2005, Thuerey 2007) on flow3.h's 27 directions and
// ten numbers a node; one grid, no levels.  Compiled by g++ for this machine (surf3.py).  The passes over the nodes are written as
// flow3.h's are, each node from its neighbours as the pass before left them, so that they can be launched on a card as they stand
// (`g_sea`); that has not been tried, and a rigid body's cells are placed by this machine alone (`c_place`).
//
// Every node is gas, water or face (or body).  A face node carries a mass beside its ten numbers; mass passes only between water and
// face nodes, with what the populations carry; what would arrive from the gas is made up from the equilibrium at the gas's density;
// a face node that fills becomes water and its gas neighbours face, one that empties becomes gas and its water neighbours face, and
// what was over or missing is shared among the face nodes next to it.  The gas has no motion of its own and no surface tension acts.
// A box's sides are walls (half a cell outside the outermost nodes) but where `Sym` puts an image; with images only the periodic ones
// have been tried.
//
// A step, each pass reading what the pass before left:
//   (place   where the rigid body stands now: cells it takes drop their water, cells it leaves are filled from beside)
//   post     the populations after collision, weight included        link    what the body's links will hand it, and how that goes with its velocity
//   move     they arrive; the face nodes' masses change               mark    which face nodes are full or empty
//   keep     an empty one beside a full one stays                     turn    the kinds change
//   count    how many face nodes a changed one has beside it          share   they take what is over
#ifndef SURF3_H
#define SURF3_H
#include "flow3.h"

enum { S_GAS = 0, S_WATER = 1, S_FACE = 2, S_BODY = 4 };         // `kind & 3`: wet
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
// passes through them for each unit of its velocity
enum { SEA_SUMS = 20 };
#define MF 1099511627776.0                                     // 2^40 a unit of mass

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
HD i64 pop(i64 at, int q) { return (at / NC) * 27 * NC + (i64)q * NC + at % NC; }
HD float fill_of(int kind, float m, float rho) { float e = m / rho; return kind == S_WATER ? 1.0f : kind == S_FACE ? (e < 0 ? 0.0f : e > 1 ? 1.0f : e) : 0.0f; }

// ---- post: ``g`` the pull of gravity (a velocity a step); a face node weighs what it holds
HD void sea_post(const Level& L, const Sea& S, const float* g, i64 at) {
    int k = S.kind[at];
    if (!(k & 3)) return;
    St s = get(S.src, at / NC, (int)(at % NC));
#ifdef SURF3_WHOLE_WEIGHT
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
HD void sea_link(const Level& L, const Sym& Y, const Sea& S, i64* sums, i64 at, int i, int j, int k) {
    int kind = S.kind[at];
    if (!(kind & 3)) return;
    float rho = 0, part = 1, h = 1, f0[3] = {0, 0, 0}, K[6] = {0, 0, 0, 0, 0, 0}, C[3] = {0, 0, 0};
    int have = 0;
    for (int q = 0; q < 27; q++) if (q != 13) {
        int cx = dirs(q, 0), cy = dirs(q, 1), cz = dirs(q, 2), p = q;
        i64 nb;
        if (!beside(L, Y, i - cx, j - cy, k - cz, nb, p) || S.kind[nb] != S_BODY) continue;
        if (!have) { St s = get(S.src, at / NC, (int)(at % NC)); rho = 1.0f + s.r; part = kind == S_FACE ? fill_of(kind, S.m[at], rho) : 1.0f; h = share_of(Y, i, j, k); have = 1; }
        float w = weigh_of(q), a = 2.0f * (S.F[pop(at, 26 - q)] - w) * part * h, b = 6.0f * w * rho * part * h;
        f0[0] -= cx * a; f0[1] -= cy * a; f0[2] -= cz * a;
        K[0] += b * cx * cx; K[1] += b * cy * cy; K[2] += b * cz * cz; K[3] += b * cx * cy; K[4] += b * cx * cz; K[5] += b * cy * cz;
        C[0] += b * cx; C[1] += b * cy; C[2] += b * cz;
    }
    if (!have) return;
    for (int c = 0; c < 3; c++) addl(sums + 8 + c, (i64)((double)f0[c] * QF));
    for (int c = 0; c < 6; c++) addl(sums + 11 + c, (i64)((double)K[c] * QF));
    for (int c = 0; c < 3; c++) addl(sums + 17 + c, (i64)((double)C[c] * QF));
}

// ---- move.  ``B`` [6]: the body's place and velocity
HD void sea_move(const Level& L, const Sym& Y, const Sea& S, const float* g, const float* B, i64* sums, i64 at, int i, int j, int k) {
    int kind = S.kind[at];
    if (!(kind & 3)) { S.n[at] = 0.0f; return; }
    St s = get(S.src, at / NC, (int)(at % NC));
    float rho = 1.0f + s.r, e = fill_of(kind, S.m[at], rho), f[27], E[27], dm = 0.0f, part = kind == S_FACE ? e : 1.0f;
    int have = 0, touch = 0;
    V3 push = v3(0, 0, 0);
    f[13] = S.F[pop(at, 13)];
    for (int q = 0; q < 27; q++) if (q != 13) {
        int cx = dirs(q, 0), cy = dirs(q, 1), cz = dirs(q, 2), p = q;
        i64 nb;
        float back_ = S.F[pop(at, 26 - q)];                    // what left this node the other way
        if (!beside(L, Y, i - cx, j - cy, k - cz, nb, p)) { f[q] = back_; continue; }
        int kn = S.kind[nb];
        if (kn & 3) {
            f[q] = S.F[pop(nb, p)];
            if (kind == S_FACE) dm += (kn == S_WATER ? 1.0f : 0.5f * (e + fill_of(kn, S.m[nb], mass_at(S.src, nb / NC, (int)(nb % NC))))) * (f[q] - back_);
        } else if (kn == S_BODY) {                             // a wall that moves; the momentum is counted as the body sees it (fs2d.py, GALILEI)
            float w = weigh_of(q), more = 6.0f * w * rho * (cx * B[3] + cy * B[4] + cz * B[5]);
            f[q] = back_ + more;
            float over = (back_ + f[q] - 2.0f * w) * part;
#ifdef SURF3_NO_GALILEI
            push = push + v3(-cx * over, -cy * over, -cz * over);
#else
            push = push + v3(more * part * B[3] - cx * over, more * part * B[4] - cy * over, more * part * B[5] - cz * over);
#endif
            if (kind == S_FACE) dm += more * part;
            touch = 1;
        } else {                                               // from the gas: the equilibrium at its density and this node's velocity, both ways, less what left
            if (!have) { St a = {0, s.x + 0.5f * e * g[0], s.y + 0.5f * e * g[1], s.z + 0.5f * e * g[2], 0, 0, 0, 0, 0, 0}; post27(a, L.tau0, L.smag, E); have = 1; }
            f[q] = E[q] + E[26 - q] - back_;
        }
    }
    St t = collect(f);
#ifndef SURF3_LOOSE_MASS
    double sum = 0;
    for (int q = 0; q < 27; q++) sum += f[q];
    t.r = (float)(sum - 1.0);                                  // (the same, of what arrives)
#endif
    put(S.dst, at / NC, (int)(at % NC), t);
    S.n[at] = kind == S_FACE ? S.m[at] + dm : 1.0f + t.r;
    if (touch) { float h = share_of(Y, i, j, k); addl(sums + 2, (i64)((double)(h * push.x) * QF)); addl(sums + 3, (i64)((double)(h * push.y) * QF)); addl(sums + 4, (i64)((double)(h * push.z) * QF)); }
}

// whether a node of a kind stands beside this one; ``a``: the array looked at
HD int round_(const Level& L, const Sym& Y, const unsigned char* a, int i, int j, int k, int what) {
    for (int q = 0; q < 27; q++) if (q != 13) {
        i64 nb;
        int p = q;
        if (beside(L, Y, i + dirs(q, 0), j + dirs(q, 1), k + dirs(q, 2), nb, p) && a[nb] == what) return 1;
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
    } else if (kind == S_GAS && round_(L, Y, S.keep, i, j, k, 1)) {                              // it begins at its wet neighbours' mean, with nothing in it
        St a = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        float n = 0.0f;
        for (int q = 0; q < 27; q++) if (q != 13) {
            i64 nb;
            int p = q, ii = i + dirs(q, 0), jj = j + dirs(q, 1), kk = k + dirs(q, 2);
            if (!beside(L, Y, ii, jj, kk, nb, p) || !(S.kind[nb] & 3)) continue;
            St b = fetch(S.dst, L, Y, 0, ii, jj, kk);
            a.r += b.r; a.x += b.x; a.y += b.y; a.z += b.z; n += 1.0f;
        }
        n = 1.0f / (n > 0 ? n : 1.0f);
        a.r *= n; a.x *= n; a.y *= n; a.z *= n;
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
    else { addl(sums, (i64)((double)(h * S.give[at]) * MF)); S.give[at] = 0.0f; }
}
// ``rest``: what each face node takes of the mass that had none beside it
HD void sea_share(const Level& L, const Sym& Y, const Sea& S, float rest, i64 at, int i, int j, int k) {
    if (S.next[at] != S_FACE) return;
    float m = S.n[at] + rest;
    for (int q = 0; q < 27; q++) if (q != 13) { i64 nb; int p = q; if (beside(L, Y, i + dirs(q, 0), j + dirs(q, 1), k + dirs(q, 2), nb, p)) m += S.give[nb]; }
    S.n[at] = m;
}

// what is over when a changed node finds no face node beside it is shared among all the face nodes of its design in the next step.
//   rest [2] (double): what is still to be shared, and how much has been shared so far;  grav[3]: what each face node takes
HD void sea_rest(const i64* sums, float* grav, double* rest) {
    double lost = (double)sums[0] / MF + rest[0], faces = (double)sums[1] / 1048576.0;
    if (faces > 0.0) { grav[3] = (float)(lost / (faces > 1.0 ? faces : 1.0)); rest[1] += lost < 0 ? -lost : lost; rest[0] = 0.0; }
    else { grav[3] = 0.0f; rest[0] = lost; }
}

// ---------------------------------------------------------------- a rigid body that does not turn
// its shape: 0 none, 1 a box, 2 an ellipsoid, 3 a cylinder along y; half-axes a, b, c along its own axes, which stand turned about y by its lean
// (nose down, as `design3.turn_y` turns a machine's body); the share of a cell it covers, from 4 x 4 x 4 points
struct Rigid { int shape; float x, y, z, u, v, w, a, b, c, co, si; };
HD float reach_of(const Rigid& B, int axis) { float m = B.a > B.c ? B.a : B.c; return axis == 1 ? B.b : B.si == 0.0f ? (axis == 0 ? B.a : B.c) : m; }      // how far it goes along x, y, z at most
HD float covered(const Rigid& B, int i, int j, int k) {
    float dx = i - B.x, dy = j - B.y, dz = k - B.z;
    if (fabsf(dx) > reach_of(B, 0) + 1 || fabsf(dy) > B.b + 1 || fabsf(dz) > reach_of(B, 2) + 1) return 0.0f;
    int n = 0;
    for (int p = 0; p < 64; p++) {
        float X = dx + ((p & 3) + 0.5f) * 0.25f - 0.5f, Z = dz + ((p >> 4) + 0.5f) * 0.25f - 0.5f;
        float x = (B.co * X + B.si * Z) / B.a, y = (dy + (((p >> 2) & 3) + 0.5f) * 0.25f - 0.5f) / B.b, z = (B.co * Z - B.si * X) / B.c;
        n += B.shape == 1 ? fabsf(x) <= 1 && fabsf(y) <= 1 && fabsf(z) <= 1 : B.shape == 2 ? x * x + y * y + z * z <= 1 : x * x + z * z <= 1 && fabsf(y) <= 1;
    }
    return n / 64.0f;
}
HD Rigid body_of(const float* b) { Rigid B = {(int)b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], cosf(b[10]), sinf(b[10])}; return B; }

// ---- the body's cells for where it now stands, in four passes (8 .. 11), each reading what the one before left:
//   decide   which nodes it takes and which it leaves, all from the kinds as they are (into `next`, `n` and `mark`; a node it leaves gets its
//            numbers from the wet nodes beside it, into `dst`);   apply   they change
//   face     no water node is left touching the gas (gas does not change here, so each node can be done where it stands)
//   sliver   the body's cells are whole cells, its true edge lies up to half a cell off: the water in that sliver is lift that the cells miss
// (`c_place` below is the same on this machine alone, node after node: surf3.py's tank uses it.)
HD int near_body(const Level& L, const Rigid& B, int i, int j, int k, int pad) {
    float c[3] = {B.x, B.y, B.z}, r[3] = {reach_of(B, 0), B.b, reach_of(B, 2)};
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
        if (kind & 3) addl(sums + 5, (i64)((double)(h * S.m[at]) * MF));
        S.next[at] = S_BODY; S.n[at] = 0.0f;
    } else if (e < 0.5f && kind == S_BODY) {
        float n = 0, r = 0, f = 0;
        int gas = 0;
        for (int q = 0; q < 27; q++) if (q != 13) {
            i64 nb;
            int p = q, ii = i + dirs(q, 0), jj = j + dirs(q, 1), kk = k + dirs(q, 2);
            if (!beside(L, Y, ii, jj, kk, nb, p)) continue;
            int kn = S.kind[nb];
            if (kn == S_GAS) gas = 1;
            if (!(kn & 3) || covered(B, ii, jj, kk) >= 0.5f) continue;
            float rn = mass_at(S.src, nb / NC, (int)(nb % NC));
            n += 1; r += rn - 1.0f; f += fill_of(kn, S.m[nb], rn);
        }
        if (n > 0) { r /= n; f /= n; }
        int to = n == 0 ? S_GAS : gas ? S_FACE : S_WATER;
        St t = {n > 0 ? r : 0.0f, B.u, B.v, B.w, 0, 0, 0, 0, 0, 0};
        float m = to == S_WATER ? 1.0f + r : to == S_FACE ? (1.0f + r) * f : 0.0f;
        addl(sums + 6, (i64)((double)(h * m) * MF));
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
        float n = 0, f = 0;
        for (int q = 0; q < 27; q++) if (q != 13) {
            i64 nb;
            int p = q;
            if (!beside(L, Y, i + dirs(q, 0), j + dirs(q, 1), k + dirs(q, 2), nb, p) || S.kind[nb] == S_BODY) continue;
            n += 1; f += fill_of(S.kind[nb], S.m[nb], mass_at(S.src, nb / NC, (int)(nb % NC)));
        }
        wet = n > 0 ? f / n : 0.0f;
    }
    addl(sums + 7, (i64)((double)(share_of(Y, i, j, k) * dd * wet) * MF));
}

// ---------------------------------------------------------------- the passes, here and on the card
HD Sea sea_of(const Sea& S, const Level& L, int d) {
    i64 t = (i64)d * L.nt, n = t * NC;
    Sea R = {S.src + t * TILE_BYTES, S.dst + t * TILE_BYTES, S.kind + n, S.next + n, S.mark + n, S.keep + n, S.busy + t, S.m + n, S.n + n, S.F + 27 * n, S.give + n};
    return R;
}
// which tiles have anything to do (`busy`): 1 wet nodes in it; 2 a face node in it or in a tile beside it (round the box too: more than is
// needed, never less); 4 a face node in it
HD void scan_one(const Sea& S, int t) {
    int wet = 0, f = 0;
    const unsigned char* k = S.kind + (i64)t * NC;
    for (int c = 0; c < NC; c++) { wet |= k[c] & 3; f |= k[c] & S_FACE; }
    S.busy[t] = (unsigned char)((wet ? 1 : 0) | (f ? 4 : 0));
}
HD void scan_two(const Level& L, const Sea& S, int t) {
    int x = t % L.nx, y = (t / L.nx) % L.ny, z = t / (L.nx * L.ny);
    for (int a = -1; a <= 1; a++) for (int b = -1; b <= 1; b++) for (int c = -1; c <= 1; c++)
        if (S.busy[((z + c + L.nz) % L.nz * L.ny + (y + b + L.ny) % L.ny) * L.nx + (x + a + L.nx) % L.nx] & 4) { S.busy[t] |= 2; return; }
}
// a tile with nothing to do in a pass: what the pass leaves behind there all the same.  (The body's passes look where the body is themselves.)
HD int sea_idle(int pass, const Sea& S, int tile, i64 at) {
    int busy = S.busy[tile];
    if (pass >= 8) return 0;
    if (pass <= 1 || pass == 7) { if (busy & 1) return 0; if (pass == 1) S.n[at] = 0.0f; return 1; }
    if (busy & 2) return 0;                                    // no face node near: nothing is marked, nothing changes
    if (pass == 2) { S.mark[at] = 0; S.give[at] = 0.0f; } else if (pass == 3) S.keep[at] = 0; else if (pass == 4) S.next[at] = S.kind[at];
    return 1;
}
// one pass over a node of design d.  ``grav`` [4]: gravity, and what each face node takes of the rest;  ``b``: the design's ``bodies`` [16]
// (shape, place, velocity, half-axes, lean in radians) from its place on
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
    else if (pass == 7) sea_link(L, Y, S, sums, at, i, j, k);
    else if (pass == 8) place_decide(L, Y, S, body_of(b - 1), sums, at, i, j, k);
    else if (pass == 9) place_apply(L, S, body_of(b - 1), at, i, j, k);
    else if (pass == 10) place_face(L, Y, S, body_of(b - 1), at, i, j, k);
    else if (pass == 11) place_sliver(L, Y, S, body_of(b - 1), sums, at, i, j, k);
}

#ifdef __CUDACC__
// a block a tile, a thread a node
extern "C" __global__ void g_sea(int pass, const Level L0, const Sym* Y, const Sea S, const float* fars, const float* grav, const float* bodies, i64* sums) {
    int d = blockIdx.x / L0.nt;
    const Level L = of_design(L0, fars + FAR * d);
    sea_node(pass, L, Y[d], sea_of(S, L, d), grav + 4 * d, bodies + 16 * d + 1, sums + SEA_SUMS * d, blockIdx.x % L0.nt, threadIdx.x);
}
// a thread a tile
extern "C" __global__ void g_scan(int part, const Level L, const Sea S, int designs) {
    i64 q = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= (i64)designs * L.nt) return;
    if (part) scan_two(L, sea_of(S, L, (int)(q / L.nt)), (int)(q % L.nt)); else scan_one(sea_of(S, L, (int)(q / L.nt)), (int)(q % L.nt));
}
extern "C" __global__ void g_rest(const i64* sums, float* grav, double* rest, int designs) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < designs) sea_rest(sums + SEA_SUMS * d, grav + 4 * d, rest + 2 * d);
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
            for (int c = 0; c < NC; c++) sea_node(pass, L, Y[d], S, grav + 4 * d, bodies + 16 * d + 1, mine.data() + SEA_SUMS * d, t, c);
        }
#pragma omp critical
        for (int q = 0; q < designs * SEA_SUMS; q++) sums[q] += mine[q];
    }
}

// The body's cells for where it now stands, of one design, in place: a cell it takes drops its water, a cell it leaves is filled from the wet
// cells beside it (all from the kinds as they were), and no water node is left touching the gas.  box [6]: the nodes looked at
static void bbox(const Level& L, const Rigid& B, int* lo, int* hi, int pad) {
    float c[3] = {B.x, B.y, B.z}, r[3] = {reach_of(B, 0), B.b, reach_of(B, 2)};
    int N[3] = {L.NX, L.NY, L.NZ};
    for (int a = 0; a < 3; a++) {
        float l = c[a] - r[a] - pad, h = c[a] + r[a] + pad;
        lo[a] = l < 0 ? 0 : (int)floorf(l);
        hi[a] = h > N[a] - 1 ? N[a] - 1 : (int)ceilf(h);
    }
}
void c_rest(const i64* sums, float* grav, double* rest, int designs) { for (int d = 0; d < designs; d++) sea_rest(sums + SEA_SUMS * d, grav + 4 * d, rest + 2 * d); }

void c_place(const Level* L0, const Sym* Ys, const Sea* S0, const float* fars, const float* bodies, i64* sums_, int d) {
    const Level L = of_design(*L0, fars + FAR * d);
    const Sym& Y = Ys[d];
    Sea S = sea_of(*S0, L, d);
    const Rigid B = body_of(bodies + 16 * d);
    i64* sums = sums_ + SEA_SUMS * d;
    if (!B.shape) return;
    no_tiny();
    int lo[3], hi[3];
    bbox(L, B, lo, hi, 2);
    struct Change { i64 at; int to; float m; St s; int fresh; };
    std::vector<Change> todo;
    for (int k = lo[2]; k <= hi[2]; k++) for (int j = lo[1]; j <= hi[1]; j++) for (int i = lo[0]; i <= hi[0]; i++) {
        int tile, c;
        locate(L, i, j, k, tile, c);
        i64 at = (i64)tile * NC + c;
        int kind = S.kind[at];
        float e = covered(B, i, j, k), h = share_of(Y, i, j, k);
        if (e >= 0.5f && kind != S_BODY) {
            if (kind & 3) sums[5] += (i64)((double)(h * S.m[at]) * MF);
            Change q = {at, S_BODY, 0.0f, get(S.src, tile, c), 0};
            todo.push_back(q);
        } else if (e < 0.5f && kind == S_BODY) {
            float n = 0, r = 0, f = 0;
            int gas = 0;
            for (int q = 0; q < 27; q++) if (q != 13) {
                i64 nb;
                int p = q, ii = i + dirs(q, 0), jj = j + dirs(q, 1), kk = k + dirs(q, 2);
                if (!beside(L, Y, ii, jj, kk, nb, p)) continue;
                int kn = S.kind[nb];
                if (kn == S_GAS) gas = 1;
                if (!(kn & 3) || covered(B, ii, jj, kk) >= 0.5f) continue;
                float rn = mass_at(S.src, nb / NC, (int)(nb % NC));
                n += 1; r += rn - 1.0f; f += fill_of(kn, S.m[nb], rn);
            }
            if (n > 0) { r /= n; f /= n; }
            int to = n == 0 ? S_GAS : gas ? S_FACE : S_WATER;
            St t = {n > 0 ? r : 0.0f, B.u, B.v, B.w, 0, 0, 0, 0, 0, 0};
            float m = to == S_WATER ? 1.0f + r : to == S_FACE ? (1.0f + r) * f : 0.0f;
            sums[6] += (i64)((double)(h * m) * MF);
            Change q = {at, to, m, t, 1};
            todo.push_back(q);
        }
    }
    for (const Change& q : todo) {
        S.kind[q.at] = (unsigned char)q.to; S.m[q.at] = q.m;
        if (q.fresh) put(S.src, q.at / NC, (int)(q.at % NC), q.s);
    }
    bbox(L, B, lo, hi, 4);
    for (int k = lo[2]; k <= hi[2]; k++) for (int j = lo[1]; j <= hi[1]; j++) for (int i = lo[0]; i <= hi[0]; i++) {
        int tile, c;
        locate(L, i, j, k, tile, c);
        i64 at = (i64)tile * NC + c;
        if (S.kind[at] == S_WATER && round_(L, Y, S.kind, i, j, k, S_GAS)) S.kind[at] = S_FACE;       // (gas does not change here, so each node can be done where it stands)
    }
    // the body's cells are whole cells, its true edge lies up to half a cell off: the water in that sliver is lift that the cells miss
    bbox(L, B, lo, hi, 2);
    double sliver = 0;
    for (int k = lo[2]; k <= hi[2]; k++) for (int j = lo[1]; j <= hi[1]; j++) for (int i = lo[0]; i <= hi[0]; i++) {
        int tile, c;
        locate(L, i, j, k, tile, c);
        i64 at = (i64)tile * NC + c;
        int kind = S.kind[at];
        float dd = covered(B, i, j, k) - (kind == S_BODY ? 1.0f : 0.0f);
        if (dd == 0.0f) continue;
        float wet;
        if (kind != S_BODY) wet = fill_of(kind, S.m[at], mass_at(S.src, tile, c));
        else {
            float n = 0, f = 0;
            for (int q = 0; q < 27; q++) if (q != 13) {
                i64 nb;
                int p = q;
                if (!beside(L, Y, i + dirs(q, 0), j + dirs(q, 1), k + dirs(q, 2), nb, p) || S.kind[nb] == S_BODY) continue;
                n += 1; f += fill_of(S.kind[nb], S.m[nb], mass_at(S.src, nb / NC, (int)(nb % NC)));
            }
            wet = n > 0 ? f / n : 0.0f;
        }
        sliver += (double)(share_of(Y, i, j, k) * dd * wet);
    }
    sums[7] += (i64)(sliver * MF);
}
void c_places(const Level* L, const Sym* Y, const Sea* S, const float* fars, const float* bodies, i64* sums, int designs) { for (int d = 0; d < designs; d++) c_place(L, Y, S, fars, bodies, sums, d); }

}
#endif
#endif

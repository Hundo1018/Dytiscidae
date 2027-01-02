// CROSS3: a machine through the water's surface.  One box, node for node: SURF3's water under its surface, FLOW3's air everywhere, and
// FLOW3's sheets and body in both.  Units: cells, steps, the water's density; the step is the air's (the wing tip's speed in air sets it).
// Compiled by g++ for this machine and by NVRTC for the card (cross3.py), with SEA defined: flow3.h's `sample` and `deposit` then weigh the
// eight nodes round a marker by their mass.
//
//   Air meets the water as a floor that moves: after each step the air's velocity in a wet node is drawn to the water's there, by the node's
//   fill (`sea_mix`).  Water does not meet the air: what air does to water is an 830th of what water does to itself.
//   A sheet's markers meet a mixture.  Every node has the mass  fill x water + (1 - fill) x RATIO x air  and the velocity that goes with it
//   (`sea_mix`); the layer of fluid a marker holds is as heavy as the mixture where it stands (`meet_sheet`); what the markers gave is handed on
//   to the water and to the air, the same gain of velocity to both (`sea_part`).  Wholly in water or wholly in air that is flow3.h's own step.
//   The body is cells in the water (surf3.h) and markers in the air (flow3.h); it goes where its weight, the water, the air and its sheets
//   take it, its attitude held or, if it is let, turning (`sea_ride`).  The box stays where it is: flow3.h's `let_go` is not called.
//
// A step, each part reading what the part before left:
//   go      the body moves (and turns) on by the velocity it had      (air)   flow3's step of the air
//   (place  the body's cells in the water; post, link: surf3.h)       ride    the body's velocity for this step
//   (move .. share: surf3.h; the water's arrays change places)        mix     the air over the water, and what the markers meet
//   meet    how heavy each marker's layer is                          (shells, give: flow3.h, on the mixture)
//   part    what the markers gave, to water and air                   (body: flow3.h's body markers, on the air)
#ifndef CROSS3_H
#define CROSS3_H
#ifndef SEA
#define SEA 1
#endif
#include "surf3.h"
#if PACK
#error "cross3.h keeps a node's numbers plain (PACK=0): the water's passes read and write them as they are"
#endif

#ifndef RATIO
#define RATIO 1.2e-3f                                          // the air's density over the water's
#endif

HD void node_of(const Level& L, int tile, int c, int& i, int& j, int& k) { i = (tile % L.nx) * TX + (c & 7); j = (tile / L.nx) % L.ny * TY + ((c >> 3) & 7); k = tile / (L.nx * L.ny) * TZ + (c >> 6); }
HD float* row(char* buf, int tile, int c) { return (float*)(buf + (i64)tile * TILE_BYTES) + c; }

// ---- mix.  air, mix: the design's own tiles.  A mixture's node keeps its velocity twice: the second is not touched by the markers
HD void sea_mix(const Sea& S, const float* g, char* air, char* mix, i64 at) {
    int kind = S.kind[at], tile = (int)(at / NC), c = (int)(at % NC);
    float ra = mass_at(air, tile, c), e = 0.0f, rw = 1.0f;
    V3 ua = vel(air, tile, c), uw = v3(0, 0, 0);
    if (kind & 3) {
        St s = get(S.src, tile, c);
        rw = 1.0f + s.r; e = fill_of(kind, S.m[at], rw);
        uw = v3(s.x + 0.5f * e * g[0], s.y + 0.5f * e * g[1], s.z + 0.5f * e * g[2]);   // (the water's velocity as it arrives lacks half a step of its weight)
#ifndef CROSS3_AIR_PASSES_THROUGH_WATER
        V3 d = e * (uw - ua);
        float* a = row(air, tile, c);
        a[NC] += d.x; a[2 * NC] += d.y; a[3 * NC] += d.z;
        ua = ua + d;
#endif
    }
    float wet = e * rw, dry = kind == S_BODY ? 0.0f : (1.0f - e) * RATIO * ra, m = wet + dry;
    V3 u = m > 0.0f ? (1.0f / m) * (wet * uw + dry * ua) : v3(0, 0, 0);
    float* b = row(mix, tile, c);
    b[0] = m - 1.0f; b[NC] = b[4 * NC] = u.x; b[2 * NC] = b[5 * NC] = u.y; b[3 * NC] = b[6 * NC] = u.z;
}

// ---- part: the velocity the markers gave a node of the mixture goes to its water and to its air alike, so each gains what its mass makes of it
HD void sea_part(const Sea& S, char* air, const char* mix, i64 at) {
    int kind = S.kind[at], tile = (int)(at / NC), c = (int)(at % NC);
    const float* b = (const float*)(mix + (i64)tile * TILE_BYTES) + c;
    float dx = b[NC] - b[4 * NC], dy = b[2 * NC] - b[5 * NC], dz = b[3 * NC] - b[6 * NC];
    if (dx == 0.0f && dy == 0.0f && dz == 0.0f) return;
    if (kind & 3) { float* w = row(S.src, tile, c); w[NC] += dx; w[2 * NC] += dy; w[3 * NC] += dz; }
    if (kind != S_BODY && kind != S_WATER) { float* a = row(air, tile, c); a[NC] += dx; a[2 * NC] += dy; a[3 * NC] += dz; }
}

// how heavy the mixture is at x, as `sample` weighs it; ``water``: the share of the room there that is water; ``air``: that is air (the rest: body)
HD float weight_at(const Level& L, const Sym& Y, const Sea& S, const char* mix, V3 x, float& water, float& air) {
    int i0 = (int)floorf(x.x), j0 = (int)floorf(x.y), k0 = (int)floorf(x.z);
    float a = x.x - i0, b = x.y - j0, c = x.z - k0, heavy = 0.0f, all = 0.0f, wet = 0.0f, dry = 0.0f;
    for (int o = 0; o < 8; o++) {
        int i = i0 + (o & 1), j = j0 + ((o >> 1) & 1), k = k0 + (o >> 2), tile, q;
        float g = ((o & 1) ? a : 1 - a) * (((o >> 1) & 1) ? b : 1 - b) * ((o >> 2) ? c : 1 - c), R[9];
        if (g <= 0.0f || !into(L, Y, i, j, k, R)) continue;
        locate(L, i, j, k, tile, q);
        i64 at = (i64)tile * NC + q;
        int kind = S.kind[at];
        float e = (kind & 3) ? fill_of(kind, S.m[at], mass_at(S.src, tile, q)) : 0.0f;
        heavy += g * mass_at(mix, tile, q); all += g; wet += g * e; dry += kind == S_BODY ? 0.0f : g * (1.0f - e);
    }
    water = all > 0.0f ? wet / all : 0.0f; air = all > 0.0f ? dry / all : 0.0f;
    return all > 0.0f ? heavy / all : 0.0f;
}

// ---- meet: a sheet's markers.  mk: their cover;  now: the same times the mixture's weight there;  wet [2]: cover in water, cover (2^40 a unit)
HD void meet_sheet(const Level& L, const Sym& Y, const Sea& S, const char* mix, const Shell& H, const float* X, const float* mk, float* now, i64* wet) {
    const int marks = (H.n1 - 1) * H.q1 * (H.n2 - 1) * H.q2;
    PAR(n, 2) wet[n] = 0;
    SYNC
    PAR(p, marks) {
        float a = mk[p];
        if (a <= 0.0f) { now[p] = 0.0f; continue; }
        float water, air, w = weight_at(L, Y, S, mix, place(H, X, mark(H, p)), water, air);
        now[p] = a * w;
        addl(wet, (i64)((double)(a * water) * MF)); addl(wet + 1, (i64)((double)a * MF));
    }
}
// the body's markers push the air alone, by the share of air where they stand.  bm, now [8][stride]: place, area, normal, friction times area
HD void meet_body(const Level& L, const Sym& Y, const Sea& S, const char* mix, const float* B, const float* bm, float* now, int stride, int marks) {
    PAR(p, marks) {
        float water, air;
        weight_at(L, Y, S, mix, body_place(B, bm, stride, p), water, air);
        now[3 * stride + p] = bm[3 * stride + p] * air; now[7 * stride + p] = bm[7 * stride + p] * air;
    }
}

// ---- go: the body moves on by the velocity it had.  B: as flow3.h has a body;  wb: as surf3.h has it (shape, place, velocity, ..)
HD void sea_go(float* B, float* wb) {
    for (int c = 0; c < 3; c++) { B[c] += B[B_VEL + c]; B[B_OFF + c] += B[B_VEL + c]; wb[1 + c] = B[c]; wb[4 + c] = B[B_VEL + c]; }
    wb[18] = turns(B) ? 1.0f : 0.0f;
    if (!turns(B)) return;
    V3 w = v3(B[B_RATE], B[B_RATE + 1], B[B_RATE + 2]), u = v3(B[B_QUAT], B[B_QUAT + 1], B[B_QUAT + 2]);       // (as `body_step` of flow3.h: the turn of this step before the attitude it stood at)
    float a = sqrtf(dot(w, w));
    if (a > 0.0f) {
        float c = cosf(0.5f * a), qw = 1.0f + B[B_QUAT + 3];
        V3 d = (sinf(0.5f * a) / a) * w, nu = c * u + qw * d + cross(d, u);
        float nw = c * qw - dot(d, u), one = 1.0f / sqrtf(nw * nw + dot(nu, nu));
        B[B_QUAT] = one * nu.x; B[B_QUAT + 1] = one * nu.y; B[B_QUAT + 2] = one * nu.z; B[B_QUAT + 3] = one * nw - 1.0f;
    }
    for (int c = 0; c < 3; c++) { wb[11 + c] = B[B_RATE + c]; wb[14 + c] = B[B_QUAT + c]; }
    wb[17] = B[B_QUAT + 3];
}

// six equations with six unknowns, the greatest of a column first; what is held (f 0) stays where it is
HD void six(double A[6][6], double* g, const float* f) {
    for (int i = 0; i < 6; i++) {
        if (f[i] > 0.5f) continue;
        for (int j = 0; j < 6; j++) A[i][j] = A[j][i] = 0.0;
        A[i][i] = 1.0; g[i] = 0.0;
    }
    for (int i = 0; i < 6; i++) {
        int best = i;
        for (int k = i + 1; k < 6; k++) if (fabs(A[k][i]) > fabs(A[best][i])) best = k;
        for (int j = 0; j < 6; j++) { double t = A[i][j]; A[i][j] = A[best][j]; A[best][j] = t; }
        double t = g[i]; g[i] = g[best]; g[best] = t;
        for (int k = i + 1; k < 6; k++) {
            double m = A[k][i] / A[i][i];
            for (int j = i; j < 6; j++) A[k][j] -= m * A[i][j];
            g[k] -= m * g[i];
        }
    }
    for (int i = 5; i >= 0; i--) { for (int j = i + 1; j < 6; j++) g[i] -= A[i][j] * g[j]; g[i] /= A[i][i]; }
}

// ---- ride.  The machine as a free body where a sea stands in the box: `body_step` of flow3.h with the water's part and the weight, in a box that
// stays where it is.  Before it the body's cells are placed and the water has been asked what its links will hand the body (surf3.h, pass 7).
//     (Mb + r A + C + K - c.u) v = p + r b - s + C v(before) + f - g x sliver
//     p = p(before) - what the air's skin and the sheets did take + what the water was reckoned to give + pull
// A v - b: what the body's skin will give the air (in the air's own units, hence r = RATIO);  s: what the sheets took in the step before;
// K v - f - (c.u) v: what the water's links take, f weighed over three steps so that what alternates from step to step cancels (surf3.py,
// `_drive`);  g x sliver: the lift of the water in the slivers that the body's whole cells miss;  pull: its weight.
//   q [16], sn, o, bo, last: as `body_step` has them (q[0] 0: it is held, and keeps the velocity it was given);  air: the air's state now
//   bm: the body's markers as `meet_body` left them;  sums: the water's (SEA_SUMS) of this step;  grav [4]
//   keep [KEPT]: f one and two steps ago (6), what the water was reckoned to give (3); the same of its moment (9)
//   told [4]: what the water gave the body, summed (2^40 a unit)
// A body that may turn has six numbers, (v, w), and six equations: `body_step`'s, with the water's part.  A link whose wall stands at r from the
// body's middle and whose direction is c takes  b (c, r x c) (c, r x c)^T (v, w)  off what it hands a body at rest (K, 6 x 6), and the water
// that wall passes through it, m a step, goes with the wall, at v + w x r: m (v + w x r) and its moment are no force on the body (G, with m taken
// at the velocity before, as c.u is above).  (Mb + r A + C + K - G)(v, w) = (p, l) + r b - s + C (v, w)(before) + f - g x sliver.
enum { KEPT = 20 };
// ... the end of `sea_ride` for a body that may turn.  f, r: as there, the force's three;  since: steps since it was let go
HD void sea_turning(const float* q, float* B, const float* sn, const i64* o, const i64* bo, i64* last, const i64* sums, const float* grav, float* keep, i64* told, const i64* acc, const float* f3_, const float* r3_, float since) {
    const float per = 1.0f / q[3], free[6] = {q[4], q[5], q[6], q[12], q[13], q[14]};
    const int at[3][3] = {{0, 3, 4}, {3, 1, 5}, {4, 5, 2}};
    double A[6][6], W[6][6], g[6], f[6], r[6], lift[6], v0[6] = {B[B_VEL], B[B_VEL + 1], B[B_VEL + 2], B[B_RATE], B[B_RATE + 1], B[B_RATE + 2]}, I0[3][3];
    V3 lever = v3(0, 0, 0);
    for (int s = 0; s < SHEETS; s++) lever = lever + v3(sn[SNN * s + 36], sn[SNN * s + 37], sn[SNN * s + 38]);
    V3 from = cross(lever, v3(q[18], q[19], q[20])), gv = v3(grav[0], grav[1], grav[2]);
    V3 hung = cross(v3((float)((double)sums[49] / MF), (float)((double)sums[50] / MF), (float)((double)sums[51] / MF)), gv);
    const float fr[3] = {from.x, from.y, from.z}, hu[3] = {hung.x, hung.y, hung.z};
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) I0[i][j] = 0.0;                    // the body's own moments of inertia, as it stands
    for (int k = 0; k < 3; k++) {
        V3 e = attitude(B, leant(q, v3(k == 0 ? 1.0f : 0.0f, k == 1 ? 1.0f : 0.0f, k == 2 ? 1.0f : 0.0f)));
        const double ek[3] = {e.x, e.y, e.z};
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) I0[i][j] += per * q[15 + k] * ek[i] * ek[j];
    }
    for (int c = 0; c < 3; c++) {
        const double t0 = (double)sums[21 + c] / QF;
        f[c] = f3_[c]; r[c] = r3_[c];
        f[3 + c] = 0.75 * t0 + 0.5 * keep[9 + c] - 0.25 * keep[12 + c];
        keep[12 + c] = keep[9 + c]; keep[9 + c] = (float)t0;
        lift[c] = -grav[c] * ((double)sums[7] / MF); lift[3 + c] = -hu[c];
        i64 sum = 0;
        for (int s = 0; s < SHEETS; s++) sum += o[s * NO + 6 + c] + o[s * NO + 14 + c];
        r[3 + c] = (double)(sum - last[6 + c]) / QF;
        const double took = r[3 + c] + RATIO * ((double)(bo[6 + c] - last[9 + c]) / QF);
        last[6 + c] = sum; last[9 + c] = bo[6 + c];
        if (since < 0.5f) {                                    // let go at the velocities it has; its weight pulls from this step on
            B[B_OWED + c] += q[4 + c] * per * q[7 + c];
            B[B_OWED_TURN + c] = q[12 + c] * (float)(I0[c][0] * v0[3] + I0[c][1] * v0[4] + I0[c][2] * v0[5] + fr[c] + B[B_OWED_TURN + c]);      // (and what its sheets have of moment of momentum)
        }
        else B[B_OWED_TURN + c] = q[12 + c] * (float)(B[B_OWED_TURN + c] - (since > 1.5f ? took : 0.0) + keep[15 + c] + fr[c]);
    }
    for (int i = 0; i < 6; i++) for (int j = 0; j < 6; j++) {  // what the sheets take
        double k = 0.0;
        for (int s = 0; s < SHEETS; s++) k += 0.5 * ((double)sn[SNN * s + 6 * j + i] + (double)sn[SNN * s + 6 * i + j]);
        A[i][j] = q[2] * k;
    }
    for (int i = 0; i < 6; i++) { g[i] = 0.0; for (int j = 0; j < 6; j++) g[i] += A[i][j] * v0[j]; }
    const double m = (double)sums[39] / QF, mr[3] = {(double)sums[40] / QF, (double)sums[41] / QF, (double)sums[42] / QF};
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {  // W: what the water's links take, K - G
        W[i][j] = (double)sums[11 + at[i][j]] / QF - (i == j ? m : 0.0);
        W[3 + i][3 + j] = (double)(sums[33 + at[i][j]] - sums[43 + at[i][j]]) / QF;
        W[i][3 + j] = (double)sums[24 + 3 * i + j] / QF;       // less (e_j x m r) along i
    }
    W[0][4] -= mr[2]; W[0][5] += mr[1]; W[1][3] += mr[2]; W[1][5] -= mr[0]; W[2][3] -= mr[1]; W[2][4] += mr[0];
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) W[3 + j][i] = W[i][3 + j];
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
        A[i][j] += RATIO * (double)acc[at[i][j]] / QF + (i == j ? per * q[11] : 0.0);
        A[3 + i][3 + j] += RATIO * (double)acc[18 + at[i][j]] / QF + I0[i][j];
        A[i][3 + j] += RATIO * (double)acc[9 + 3 * j + i] / QF;
        A[3 + j][i] += RATIO * (double)acc[9 + 3 * j + i] / QF;
    }
    for (int i = 0; i < 6; i++) for (int j = 0; j < 6; j++) A[i][j] += W[i][j];
    for (int c = 0; c < 3; c++) { g[c] += B[B_OWED + c] + RATIO * (double)acc[6 + c] / QF; g[3 + c] += B[B_OWED_TURN + c] + RATIO * (double)acc[24 + c] / QF; }
    for (int i = 0; i < 6; i++) g[i] += f[i] - r[i] + lift[i];
    if (since < 0.5f) for (int i = 0; i < 6; i++) g[i] = v0[i];        // (what its sheets take is not known yet, so it goes on as it goes; what the water takes from it is owed all the
    else six(A, g, free);                                      // same.  Until that was so, a body let go spinning gave the water a quarter of what it holds for nothing)
    for (int i = 0; i < 6; i++) {
        double gave = f[i] + lift[i];
        for (int j = 0; j < 6; j++) gave -= W[i][j] * g[j];
        keep[i < 3 ? 6 + i : 12 + i] = free[i] * (float)gave;
        if (i < 3) told[i] += (i64)((double)keep[6 + i] * QF);
    }
    for (int c = 0; c < 3; c++) { B[B_VEL + c] = (float)g[c]; B[B_RATE + c] = (float)g[3 + c]; }
}
HD void sea_ride(const Level& L, const Sym& Y, const char* air, const float* q, float* B0, float* wb, const float* bm, int stride, int marks, const float* sn, const i64* o, const i64* bo, i64* last,
                 const i64* sums, const float* grav, float* keep, i64* told, i64* acc) {
    float B[BN];
    for (int c = 0; c < BN; c++) B[c] = B0[c];
    const int turn = turns(B);
    PAR(n, AN) acc[n] = 0;
    SYNC
    if (q[0] > 0.5f) PAR(p, marks) {
        float a = OVER * bm[3 * stride + p];
        if (a <= 0.0f) continue;
        V3 x = body_place(B, bm, stride, p), u = sample(L, Y, 0, air, x), v = ride(B, x);
        float c = cosf(B[B_ANGLE]), s = sinf(B[B_ANGLE]);
        V3 n = v3(c * bm[4 * stride + p] - s * bm[5 * stride + p], s * bm[4 * stride + p] + c * bm[5 * stride + p], bm[6 * stride + p]);
        if (turn) n = attitude(B, n);
        float b = rub(bm[7 * stride + p], v - u, n, a);
        V3 w = exchange(u, n, a, b);
        a -= b;
        float T[9] = {a * n.x * n.x + b, a * n.y * n.y + b, a * n.z * n.z + b, a * n.x * n.y, a * n.x * n.z, a * n.y * n.z, w.x, w.y, w.z};
        for (int k = 0; k < 9; k++) addl(acc + k, (i64)(T[k] * QF));
        if (turn) {                                            // (as `body_step`: what goes with each turn, as a force and as its moment; and the moment of w)
            V3 e = v3(x.x - B[B_AT], x.y - B[B_AT + 1], x.z - B[B_AT + 2]), m = cross(e, w), H[3];
            for (int k = 0; k < 3; k++) {
                V3 g = cross(v3(k == 0 ? 1.0f : 0.0f, k == 1 ? 1.0f : 0.0f, k == 2 ? 1.0f : 0.0f), e), h = (a * dot(n, g)) * n + b * g;
                addl(acc + 9 + 3 * k, (i64)(h.x * QF)); addl(acc + 10 + 3 * k, (i64)(h.y * QF)); addl(acc + 11 + 3 * k, (i64)(h.z * QF));
                H[k] = cross(e, h);
            }
            float R[9] = {H[0].x, H[1].y, H[2].z, 0.5f * (H[1].x + H[0].y), 0.5f * (H[2].x + H[0].z), 0.5f * (H[2].y + H[1].z), m.x, m.y, m.z};
            for (int k = 0; k < 9; k++) addl(acc + 18 + k, (i64)(R[k] * QF));
        }
    }
    SYNC
    PAR(n, 1) {
        if (q[0] > 0.5f) {
            float per = 1.0f / q[3], since = B[B_SINCE], r[3], S[6], C[6], I[6], g[3], f[3], K[6], cu = 0.0f, sliver = (float)((double)sums[7] / MF);
            for (int c = 0; c < 3; c++) {
                float f0 = (float)((double)sums[8 + c] / QF);
                f[c] = 0.75f * f0 + 0.5f * keep[c] - 0.25f * keep[3 + c];
                keep[3 + c] = keep[c]; keep[c] = f0;
                cu += (float)((double)sums[17 + c] / QF) * B[B_VEL + c];
            }
            for (int k = 0; k < 6; k++) K[k] = (float)((double)sums[11 + k] / QF);
            for (int c = 0; c < 3; c++) {
                i64 sum = 0;
                for (int s = 0; s < SHEETS; s++) sum += o[s * NO + 3 + c] + o[s * NO + 11 + c];
                r[c] = (float)((double)(sum - last[c]) / QF);
                float took = r[c] + RATIO * (float)((double)(bo[3 + c] - last[3 + c]) / QF);
                last[c] = sum; last[3 + c] = bo[3 + c];
                if (since < 0.5f) { B[B_OWED + c] = q[4 + c] * (per * q[11] * B[B_VEL + c] + B[B_OWED + c]); continue; }       // let go at the velocity it has, owing what its sheets have (`Batch.free`; flow3.h, `body_step`)
                B[B_OWED + c] = q[4 + c] * (B[B_OWED + c] - (since > 1.5f ? took : 0.0f) + keep[6 + c] + per * q[7 + c]);
            }
            if (turn) sea_turning(q, B, sn, o, bo, last, sums, grav, keep, told, acc, f, r, since);
            else if (since > 0.5f) {
                float Rm[9];
                for (int k = 0; k < 9; k++) { Rm[k] = 0.0f; for (int s = 0; s < SHEETS; s++) Rm[k] += slope(sn, s, k); }
                C[0] = Rm[0]; C[1] = Rm[4]; C[2] = Rm[8]; C[3] = 0.5f * (Rm[1] + Rm[3]); C[4] = 0.5f * (Rm[2] + Rm[6]); C[5] = 0.5f * (Rm[5] + Rm[7]);
                for (int k = 0; k < 6; k++) { C[k] *= q[2]; S[k] = RATIO * (float)((double)acc[k] / QF) + C[k] + K[k]; }
                float cv[3] = {C[0] * B[B_VEL] + C[3] * B[B_VEL + 1] + C[4] * B[B_VEL + 2], C[3] * B[B_VEL] + C[1] * B[B_VEL + 1] + C[5] * B[B_VEL + 2], C[4] * B[B_VEL] + C[5] * B[B_VEL + 1] + C[2] * B[B_VEL + 2]};
                for (int c = 0; c < 3; c++) {
                    S[c] = q[4 + c] > 0.5f ? S[c] - cu + per * q[11] : 1.0f;
                    g[c] = q[4 + c] * (B[B_OWED + c] + RATIO * (float)((double)acc[6 + c] / QF) - r[c] + cv[c] + f[c] - grav[c] * sliver);
                }
                S[3] *= q[4] * q[5]; S[4] *= q[4] * q[6]; S[5] *= q[5] * q[6];
                invert(S, I);
                V3 v = v3(I[0] * g[0] + I[3] * g[1] + I[4] * g[2], I[3] * g[0] + I[1] * g[1] + I[5] * g[2], I[4] * g[0] + I[5] * g[1] + I[2] * g[2]);
                float Kv[3] = {K[0] * v.x + K[3] * v.y + K[4] * v.z, K[3] * v.x + K[1] * v.y + K[5] * v.z, K[4] * v.x + K[5] * v.y + K[2] * v.z}, vv[3] = {v.x, v.y, v.z};
                for (int c = 0; c < 3; c++) {
                    keep[6 + c] = q[4 + c] * (f[c] - Kv[c] + cu * vv[c] - grav[c] * sliver);
                    told[c] += (i64)((double)keep[6 + c] * QF);
                }
                B[B_VEL] = v.x; B[B_VEL + 1] = v.y; B[B_VEL + 2] = v.z;
            }
            B[B_SINCE] = since < 2.0f ? since + 1.0f : since;
        }
        for (int c = 0; c < BN; c++) B0[c] = B[c];
        for (int c = 0; c < 3; c++) { wb[4 + c] = B[B_VEL + c]; wb[11 + c] = turn ? B[B_RATE + c] : 0.0f; }
    }
}

// ---------------------------------------------------------------- here and on the card
#ifdef __CUDACC__
// (a block a tile; `air` and `mix` [design][tile])
extern "C" __global__ void g_mix(int part, const Level L, const Sea S0, const float* grav, char* air, char* mix) {
    int d = blockIdx.x / L.nt, tile = blockIdx.x % L.nt, c = threadIdx.x, i, j, k;
    node_of(L, tile, c, i, j, k);
    if (!inside(L, i, j, k)) return;
    const Sea S = sea_of(S0, L, d);
    i64 off = (i64)d * L.nt * TILE_BYTES;
    if (part) sea_part(S, air + off, mix + off, (i64)tile * NC + c);
    else sea_mix(S, grav + 4 * d, air + off, mix + off, (i64)tile * NC + c);
}
// a block a sheet, then a block a design for its body
extern "C" __global__ void g_meet(const Level L, const Sym* Y, const Sea S0, const char* mix, const Shell* H, const float* Ss, const float* mk, float* now, int stride, i64* wet) {
    int q = blockIdx.x, d = q / SHEETS;
    if (!H[q].on) return;
    meet_sheet(L, Y[d], sea_of(S0, L, d), mix + (i64)d * L.nt * TILE_BYTES, H[q], Ss + (i64)q * SS * SN, mk + (i64)q * stride, now + (i64)q * stride, wet + 2 * q);
}
extern "C" __global__ void g_meetb(const Level L, const Sym* Y, const Sea S0, const char* mix, const float* bodies, const float* bm, float* now, const int* bn, int bstride) {
    int d = blockIdx.x;
    meet_body(L, Y[d], sea_of(S0, L, d), mix + (i64)d * L.nt * TILE_BYTES, bodies + BN * d, bm + (i64)d * 8 * bstride, now + (i64)d * 8 * bstride, bstride, bn[d]);
}
extern "C" __global__ void g_seago(int designs, float* bodies, float* wb) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < designs) sea_go(bodies + BN * d, wb + WBN * d);
}
extern "C" __global__ void g_searide(const Level L, const Sym* Y, const char* air, const float* q, float* bodies, float* wb, const float* bm, const int* bn, int bstride, const float* sn, const i64* out, const i64* bout, i64* last,
                                     const i64* sums, const float* grav, float* keep, i64* told) {
    __shared__ i64 acc[AN];
    int d = blockIdx.x;
    sea_ride(L, Y[d], air + (i64)d * L.nt * TILE_BYTES, q + QN * d, bodies + BN * d, wb + WBN * d, bm + (i64)d * 8 * bstride, bstride, bn[d], sn + SNN * SHEETS * d, out + SHEETS * NO * d, bout + NO * d, last + LN * d,
             sums + SEA_SUMS * d, grav + 4 * d, keep + KEPT * d, told + 4 * d, acc);
}
#else
extern "C" {

void c_mix(int part, const Level* L, const Sea* S0, const float* grav, char* air, char* mix, int designs) {
#pragma omp parallel for schedule(static)
    for (int b = 0; b < designs * L->nt; b++) {
        int d = b / L->nt, tile = b % L->nt;
        const Sea S = sea_of(*S0, *L, d);
        i64 off = (i64)d * L->nt * TILE_BYTES;
        for (int c = 0; c < NC; c++) {
            int i, j, k;
            node_of(*L, tile, c, i, j, k);
            if (!inside(*L, i, j, k)) continue;
            if (part) sea_part(S, air + off, mix + off, (i64)tile * NC + c);
            else sea_mix(S, grav + 4 * d, air + off, mix + off, (i64)tile * NC + c);
        }
    }
}
void c_meet(const Level* L, const Sym* Y, const Sea* S0, const char* mix, const Shell* H, const float* Ss, const float* mk, float* now, int stride, i64* wet,
            const float* bodies, const float* bm, float* bnow, const int* bn, int bstride, int designs) {
#pragma omp parallel for schedule(dynamic, 1)
    for (int d = 0; d < designs; d++) {
        const Sea S = sea_of(*S0, *L, d);
        const char* m = mix + (i64)d * L->nt * TILE_BYTES;
        for (int s = 0; s < SHEETS; s++) {
            i64 q = (i64)SHEETS * d + s;
            if (H[q].on) meet_sheet(*L, Y[d], S, m, H[q], Ss + q * SS * SN, mk + q * stride, now + q * stride, wet + 2 * q);
        }
        meet_body(*L, Y[d], S, m, bodies + BN * d, bm + (i64)d * 8 * bstride, bnow + (i64)d * 8 * bstride, bstride, bn[d]);
    }
}
void c_seago(int designs, float* bodies, float* wb) { for (int d = 0; d < designs; d++) sea_go(bodies + BN * d, wb + WBN * d); }
void c_searide(const Level* L, const Sym* Y, const char* air, const float* q, float* bodies, float* wb, const float* bm, const int* bn, int bstride, const float* sn, const i64* out, const i64* bout, i64* last,
               const i64* sums, const float* grav, float* keep, i64* told, int designs) {
#pragma omp parallel for schedule(dynamic, 1)
    for (int d = 0; d < designs; d++) {
        i64 acc[AN];
        sea_ride(*L, Y[d], air + (i64)d * L->nt * TILE_BYTES, q + QN * d, bodies + BN * d, wb + WBN * d, bm + (i64)d * 8 * bstride, bstride, bn[d], sn + SNN * SHEETS * d, out + SHEETS * NO * d, bout + NO * d, last + LN * d,
                 sums + SEA_SUMS * d, grav + 4 * d, keep + KEPT * d, told + 4 * d, acc);
    }
}
// the body's markers against the air, after the sheets: all of them read before any gives (the card's `g_body`, twice)
void c_bodies(char* air, const Level* L, const Sym* Y, int designs, const float* bodies, const float* bm, const int* bn, int bstride, float* bj, i64* bout) {
#pragma omp parallel for schedule(dynamic, 1)
    for (int d = 0; d < designs; d++) {
        i64 base = (i64)d * L->nt;
        const float *B = bodies + BN * d, *b = bm + (i64)d * 8 * bstride;
        float* bJ = bj + (i64)d * 3 * bstride;
        for (int p = 0; p < bn[d]; p++) {
            V3 x = body_place(B, b, bstride, p), v, J = body_push(B, b, bstride, p, x, sample(*L, Y[d], base, air, x), v);
            bJ[p] = J.x; bJ[bstride + p] = J.y; bJ[2 * bstride + p] = J.z;
            tally(bout + NO * d, B, x, J, v);
        }
        for (int p = 0; p < bn[d]; p++) if (!deposit(*L, Y[d], base, air, body_place(B, b, bstride, p), v3(bJ[p], bJ[bstride + p], bJ[2 * bstride + p]))) bout[NO * d + 2]++;
    }
}

}
#endif
#endif

"""Numba-compiled inner loop of World.step: Girona500 6-DOF dynamics + penalty contacts with the
seabed, obstacles and other vehicles, for all K = B*N vehicles over one control period.

It is a line-by-line port of the NumPy path (Girona500Batch.step + World._contact_wrench) and is
checked against it in tests/test_fastsim.py. If numba is not installed, World falls back to NumPy."""
import math
import numpy as np

try:
    from numba import njit
    HAVE_NUMBA = True
except Exception:          # pragma: no cover
    HAVE_NUMBA = False

    def njit(*a, **k):
        def wrap(f):
            return f
        return wrap if not (a and callable(a[0])) else a[0]


@njit(cache=True, fastmath=False)
def _depth_at(grid, x0, y0, res, x, y):
    nx, ny = grid.shape
    fx = min(max((x - x0) / res, 0.0), nx - 1.000001)
    fy = min(max((y - y0) / res, 0.0), ny - 1.000001)
    i = int(math.floor(fx)); j = int(math.floor(fy))
    a = fx - i; b = fy - j
    return ((1 - a) * (1 - b) * grid[i, j] + a * (1 - b) * grid[i + 1, j]
            + (1 - a) * b * grid[i, j + 1] + a * b * grid[i + 1, j + 1])


@njit(cache=True)
def _obstacle_pose(k, kind_motion, p0, axis, amp, period, t, out_p, out_v):
    m = kind_motion[k]
    for d in range(3):
        out_p[d] = p0[k, d]; out_v[d] = 0.0
    if m == 0:
        return
    w = 2 * math.pi / period[k]
    if m == 1:
        n = math.sqrt(axis[k, 0] ** 2 + axis[k, 1] ** 2 + axis[k, 2] ** 2)
        s = amp[k] * math.sin(w * t); v = amp[k] * w * math.cos(w * t)
        for d in range(3):
            out_p[d] += s * axis[k, d] / n; out_v[d] = v * axis[k, d] / n
    else:
        R = amp[k]; c = math.cos(w * t); s = math.sin(w * t)
        out_p[0] += R * c; out_p[1] += R * s
        out_v[0] = -R * w * s; out_v[1] = R * w * c


@njit(cache=True)
def _sdf(kind, size, yaw, op, px, py, pz, nrm):
    dx = px - op[0]; dy = py - op[1]; dz = pz - op[2]
    if kind == 0:                                   # sphere
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        inv = 1.0 / max(dist, 1e-9)
        nrm[0] = dx * inv; nrm[1] = dy * inv; nrm[2] = dz * inv
        return dist - size[0]
    if kind == 1:                                   # box with yaw
        c = math.cos(yaw); s = math.sin(yaw)
        lx = c * dx + s * dy; ly = -s * dx + c * dy; lz = dz
        hx = size[0] / 2; hy = size[1] / 2; hz = size[2] / 2
        qx = abs(lx) - hx; qy = abs(ly) - hy; qz = abs(lz) - hz
        qm = max(qx, max(qy, qz))
        if qm > 0:
            cx = lx - min(max(lx, -hx), hx); cy = ly - min(max(ly, -hy), hy); cz = lz - min(max(lz, -hz), hz)
            outside = math.sqrt(max(qx, 0.0) ** 2 + max(qy, 0.0) ** 2 + max(qz, 0.0) ** 2)
            nx_, ny_, nz_ = cx, cy, cz
            sdf = outside
        else:
            nx_ = 0.0; ny_ = 0.0; nz_ = 0.0
            if qx >= qy and qx >= qz:
                nx_ = 1.0 if lx >= 0 else -1.0
            elif qy >= qz:
                ny_ = 1.0 if ly >= 0 else -1.0
            else:
                nz_ = 1.0 if lz >= 0 else -1.0
            sdf = qm
        nn = math.sqrt(nx_ * nx_ + ny_ * ny_ + nz_ * nz_)
        nn = max(nn, 1e-9)
        nx_ /= nn; ny_ /= nn; nz_ /= nn
        nrm[0] = c * nx_ - s * ny_; nrm[1] = s * nx_ + c * ny_; nrm[2] = nz_
        return sdf
    # vertical cylinder
    Rr = size[0]; H = size[1]
    rad = math.sqrt(dx * dx + dy * dy)
    dzz = abs(dz) - H / 2
    qr = rad - Rr
    inv = 1.0 / max(rad, 1e-9)
    nrx = dx * inv; nry = dy * inv
    sz = 1.0 if dz >= 0 else -1.0
    if max(qr, dzz) > 0:
        a = max(qr, 0.0); b = max(dzz, 0.0)
        sdf = math.sqrt(a * a + b * b)
        vx = nrx * a; vy = nry * a; vz = sz * b
    else:
        sdf = max(qr, dzz)
        if qr > dzz:
            vx = nrx; vy = nry; vz = 0.0
        else:
            vx = 0.0; vy = 0.0; vz = sz
    nn = max(math.sqrt(vx * vx + vy * vy + vz * vz), 1e-9)
    nrm[0] = vx / nn; nrm[1] = vy / nn; nrm[2] = vz / nn
    return sdf


@njit(cache=True)
def integrate(eta, nu, y, u_cmd, cur, n_sub, dt, t0, N,
              M, IM, lin, quad, W, zg, buoy_r, rho, g, ctf, ctb, gain, tau, dv, dh,
              grid, x0, y0, res,
              okind, op0, osize, oyaw, omot, oaxis, oamp, operiod,
              sph_x, sph_r, kc, cc,
              hit_t, hit_o, hit_v, tau_ext_out):
    K = eta.shape[0]
    S = sph_x.shape[0]
    O = okind.shape[0]
    R = np.zeros((K, 3, 3))
    F = np.zeros((K, S, 3))
    Vg = np.zeros((K, 3))
    C = np.zeros((K, S, 3))
    nrm = np.zeros(3)
    opos = np.zeros((O, 3)); ovel = np.zeros((O, 3))
    tmp_p = np.zeros(3); tmp_v = np.zeros(3)
    reach = 0.0
    for s in range(S):
        reach = max(reach, abs(sph_x[s]))
    reach += sph_r
    Wext = np.zeros((K, 6))
    force = np.zeros(6)
    t = t0
    for step in range(n_sub):
        for o in range(O):
            _obstacle_pose(o, omot, op0, oaxis, oamp, operiod, t, tmp_p, tmp_v)
            for d in range(3):
                opos[o, d] = tmp_p[d]; ovel[o, d] = tmp_v[d]
        # ---- kinematic quantities and contact forces
        for k in range(K):
            ph = eta[k, 3]; th = eta[k, 4]; ps = eta[k, 5]
            cph = math.cos(ph); sph = math.sin(ph); cth = math.cos(th); sth = math.sin(th); cps = math.cos(ps); sps = math.sin(ps)
            R[k, 0, 0] = cps * cth; R[k, 0, 1] = -sps * cph + cps * sth * sph; R[k, 0, 2] = sps * sph + cps * cph * sth
            R[k, 1, 0] = sps * cth; R[k, 1, 1] = cps * cph + sph * sth * sps;  R[k, 1, 2] = -cps * sph + sth * sps * cph
            R[k, 2, 0] = -sth;      R[k, 2, 1] = cth * sph;                    R[k, 2, 2] = cth * cph
            for d in range(3):
                Vg[k, d] = R[k, d, 0] * nu[k, 0] + R[k, d, 1] * nu[k, 1] + R[k, d, 2] * nu[k, 2] + cur[k, d]
            for s in range(S):
                for d in range(3):
                    C[k, s, d] = eta[k, d] + R[k, d, 0] * sph_x[s]
                    F[k, s, d] = 0.0
            # seabed
            sea_c = _depth_at(grid, x0, y0, res, eta[k, 0], eta[k, 1])
            if sea_c - eta[k, 2] < reach + 0.5:
                for s in range(S):
                    cx = C[k, s, 0]; cy = C[k, s, 1]; cz = C[k, s, 2]
                    sea = _depth_at(grid, x0, y0, res, cx, cy)
                    e = res
                    dzdx = (_depth_at(grid, x0, y0, res, cx + e, cy) - _depth_at(grid, x0, y0, res, cx - e, cy)) / (2 * e)
                    dzdy = (_depth_at(grid, x0, y0, res, cx, cy + e) - _depth_at(grid, x0, y0, res, cx, cy - e)) / (2 * e)
                    nn = math.sqrt(dzdx * dzdx + dzdy * dzdy + 1.0)
                    nx_ = dzdx / nn; ny_ = dzdy / nn; nz_ = -1.0 / nn
                    pen = (cz + sph_r - sea) * abs(nz_)
                    if pen > 0:
                        vn = Vg[k, 0] * nx_ + Vg[k, 1] * ny_ + Vg[k, 2] * nz_
                        f = max(kc * pen - cc * vn, 0.0)
                        F[k, s, 0] += f * nx_; F[k, s, 1] += f * ny_; F[k, s, 2] += f * nz_
                        hit_t[k] = True
            # obstacles
            for o in range(O):
                gc = _sdf(okind[o], osize[o], oyaw[o], opos[o], eta[k, 0], eta[k, 1], eta[k, 2], nrm)
                if gc > reach + 0.5:
                    continue
                for s in range(S):
                    gap = _sdf(okind[o], osize[o], oyaw[o], opos[o], C[k, s, 0], C[k, s, 1], C[k, s, 2], nrm) - sph_r
                    if gap < 0:
                        vn = ((Vg[k, 0] - ovel[o, 0]) * nrm[0] + (Vg[k, 1] - ovel[o, 1]) * nrm[1]
                              + (Vg[k, 2] - ovel[o, 2]) * nrm[2])
                        f = max(-kc * gap - cc * vn, 0.0)
                        for d in range(3):
                            F[k, s, d] += f * nrm[d]
                        hit_o[k] = o
        # vehicle-vehicle (within each env)
        for b in range(K // N):
            for i in range(N):
                ki = b * N + i
                for j in range(i + 1, N):
                    kj = b * N + j
                    dxc = eta[ki, 0] - eta[kj, 0]; dyc = eta[ki, 1] - eta[kj, 1]; dzc = eta[ki, 2] - eta[kj, 2]
                    if dxc * dxc + dyc * dyc + dzc * dzc > (2 * reach + 0.5) ** 2:
                        continue
                    for s1 in range(S):
                        for s2 in range(S):
                            ddx = C[ki, s1, 0] - C[kj, s2, 0]; ddy = C[ki, s1, 1] - C[kj, s2, 1]; ddz = C[ki, s1, 2] - C[kj, s2, 2]
                            dist = math.sqrt(ddx * ddx + ddy * ddy + ddz * ddz)
                            pen = 2 * sph_r - dist
                            if pen > 0:
                                inv = 1.0 / max(dist, 1e-9)
                                nx_ = ddx * inv; ny_ = ddy * inv; nz_ = ddz * inv
                                vn = ((Vg[ki, 0] - Vg[kj, 0]) * nx_ + (Vg[ki, 1] - Vg[kj, 1]) * ny_ + (Vg[ki, 2] - Vg[kj, 2]) * nz_)
                                f = max(kc * pen - cc * vn, 0.0)
                                F[ki, s1, 0] += f * nx_; F[ki, s1, 1] += f * ny_; F[ki, s1, 2] += f * nz_
                                F[kj, s2, 0] -= f * nx_; F[kj, s2, 1] -= f * ny_; F[kj, s2, 2] -= f * nz_
                                hit_v[ki] = j; hit_v[kj] = i
        # ---- dynamics (identical to Girona500Batch.step)
        for k in range(K):
            for d in range(6):
                Wext[k, d] = 0.0
            for s in range(S):
                fbx = R[k, 0, 0] * F[k, s, 0] + R[k, 1, 0] * F[k, s, 1] + R[k, 2, 0] * F[k, s, 2]
                fby = R[k, 0, 1] * F[k, s, 0] + R[k, 1, 1] * F[k, s, 1] + R[k, 2, 1] * F[k, s, 2]
                fbz = R[k, 0, 2] * F[k, s, 0] + R[k, 1, 2] * F[k, s, 1] + R[k, 2, 2] * F[k, s, 2]
                Wext[k, 0] += fbx; Wext[k, 1] += fby; Wext[k, 2] += fbz
                Wext[k, 4] += -sph_x[s] * fbz; Wext[k, 5] += sph_x[s] * fby
            # thrusters (first-order lag, quadratic thrust)
            f0 = 0.0; f1 = 0.0; f2 = 0.0; f3 = 0.0; f4 = 0.0
            for th_i in range(5):
                uc = min(max(u_cmd[k, th_i], -1.0), 1.0) * gain
                y[k, th_i] = (dt * uc + tau * y[k, th_i]) / (dt + tau)
                yy = y[k, th_i]
                ct = ctf if yy >= 0 else ctb
                fv = ct * abs(yy) * yy
                if th_i == 0: f0 = fv
                elif th_i == 1: f1 = fv
                elif th_i == 2: f2 = fv
                elif th_i == 3: f3 = fv
                else: f4 = fv
            tq0 = -(f0 + f1); tq1 = f4; tq2 = -(f2 + f3); tq4 = dv * (-f2 + f3); tq5 = dh * (-f0 + f1)
            v0 = nu[k, 0]; v1 = nu[k, 1]; v2 = nu[k, 2]; w0 = nu[k, 3]; w1 = nu[k, 4]; w2 = nu[k, 5]
            a0 = M[0, 0] * v0 + M[0, 1] * v1 + M[0, 2] * v2 + M[0, 3] * w0 + M[0, 4] * w1 + M[0, 5] * w2
            a1 = M[1, 0] * v0 + M[1, 1] * v1 + M[1, 2] * v2 + M[1, 3] * w0 + M[1, 4] * w1 + M[1, 5] * w2
            a2 = M[2, 0] * v0 + M[2, 1] * v1 + M[2, 2] * v2 + M[2, 3] * w0 + M[2, 4] * w1 + M[2, 5] * w2
            b0 = M[3, 0] * v0 + M[3, 1] * v1 + M[3, 2] * v2 + M[3, 3] * w0 + M[3, 4] * w1 + M[3, 5] * w2
            b1 = M[4, 0] * v0 + M[4, 1] * v1 + M[4, 2] * v2 + M[4, 3] * w0 + M[4, 4] * w1 + M[4, 5] * w2
            b2 = M[5, 0] * v0 + M[5, 1] * v1 + M[5, 2] * v2 + M[5, 3] * w0 + M[5, 4] * w1 + M[5, 5] * w2
            # C(nu) nu = [-(a x w); -(a x v) - (b x w)]
            c0 = -(a1 * w2 - a2 * w1); c1 = -(a2 * w0 - a0 * w2); c2 = -(a0 * w1 - a1 * w0)
            c3 = -(a1 * v2 - a2 * v1) - (b1 * w2 - b2 * w1)
            c4 = -(a2 * v0 - a0 * v2) - (b2 * w0 - b0 * w2)
            c5 = -(a0 * v1 - a1 * v0) - (b0 * w1 - b1 * w0)
            # restoring
            r_ = buoy_r
            if eta[k, 2] < 0.0:
                r_ = max(buoy_r + eta[k, 2], 0.0)
            Fb = (4.0 * math.pi * r_ ** 3 / 3.0) * rho * g
            ph = eta[k, 3]; th = eta[k, 4]
            g0 = (W - Fb) * math.sin(th); g1 = -(W - Fb) * math.cos(th) * math.sin(ph); g2 = -(W - Fb) * math.cos(th) * math.cos(ph)
            g3 = zg * W * math.cos(th) * math.sin(ph); g4 = zg * W * math.sin(th); g5 = 0.0
            force[0] = tq0 - c0 + (lin[0] + quad[0] * abs(v0)) * v0 - g0 + Wext[k, 0]
            force[1] = tq1 - c1 + (lin[1] + quad[1] * abs(v1)) * v1 - g1 + Wext[k, 1]
            force[2] = tq2 - c2 + (lin[2] + quad[2] * abs(v2)) * v2 - g2 + Wext[k, 2]
            force[3] = 0.0 - c3 + (lin[3] + quad[3] * abs(w0)) * w0 - g3 + Wext[k, 3]
            force[4] = tq4 - c4 + (lin[4] + quad[4] * abs(w1)) * w1 - g4 + Wext[k, 4]
            force[5] = tq5 - c5 + (lin[5] + quad[5] * abs(w2)) * w2 - g5 + Wext[k, 5]
            for d in range(6):
                acc = 0.0
                for e in range(6):
                    acc += IM[d, e] * force[e]
                nu[k, d] += acc * dt
            # kinematics with the new velocity
            ph = eta[k, 3]; th = eta[k, 4]
            cph = math.cos(ph); sph = math.sin(ph); sth = math.sin(th)
            cth = math.cos(th)
            if abs(cth) <= 1e-3:
                cth = 1e-3
            pd0 = R[k, 0, 0] * nu[k, 0] + R[k, 0, 1] * nu[k, 1] + R[k, 0, 2] * nu[k, 2] + cur[k, 0]
            pd1 = R[k, 1, 0] * nu[k, 0] + R[k, 1, 1] * nu[k, 1] + R[k, 1, 2] * nu[k, 2] + cur[k, 1]
            pd2 = R[k, 2, 0] * nu[k, 0] + R[k, 2, 1] * nu[k, 1] + R[k, 2, 2] * nu[k, 2] + cur[k, 2]
            pd3 = nu[k, 3] + sph * sth / cth * nu[k, 4] + cph * sth / cth * nu[k, 5]
            pd4 = cph * nu[k, 4] - sph * nu[k, 5]
            pd5 = sph / cth * nu[k, 4] + cph / cth * nu[k, 5]
            eta[k, 0] += pd0 * dt; eta[k, 1] += pd1 * dt; eta[k, 2] += pd2 * dt
            eta[k, 3] += pd3 * dt; eta[k, 4] += pd4 * dt; eta[k, 5] += pd5 * dt
            for d in range(3, 6):
                eta[k, d] = (eta[k, d] + math.pi) % (2 * math.pi) - math.pi
        t += dt
    for k in range(K):
        for d in range(6):
            tau_ext_out[k, d] = Wext[k, d]
    return t


@njit(cache=True)
def sonar(eta, beams, max_range, N, grid, x0, y0, res, okind, opos, osize, oyaw, veh_r, out):
    """Ranges along body-frame beams for K vehicles: terrain + sea surface (marching, 0.25 m),
    obstacles (sphere tracing on exact SDFs), other vehicles of the same env (bounding spheres)."""
    K = eta.shape[0]; NB = beams.shape[0]; O = okind.shape[0]
    nrm = np.zeros(3)
    n_t = 40
    for k in range(K):
        ph = eta[k, 3]; th = eta[k, 4]; ps = eta[k, 5]
        cph = math.cos(ph); sph = math.sin(ph); cth = math.cos(th); sth = math.sin(th); cps = math.cos(ps); sps = math.sin(ps)
        r00 = cps * cth; r01 = -sps * cph + cps * sth * sph; r02 = sps * sph + cps * cph * sth
        r10 = sps * cth; r11 = cps * cph + sph * sth * sps;  r12 = -cps * sph + sth * sps * cph
        r20 = -sth;      r21 = cth * sph;                    r22 = cth * cph
        px = eta[k, 0]; py = eta[k, 1]; pz = eta[k, 2]
        b_env = k // N
        for bi in range(NB):
            bx = beams[bi, 0]; by = beams[bi, 1]; bz = beams[bi, 2]
            dx = r00 * bx + r01 * by + r02 * bz; dy = r10 * bx + r11 * by + r12 * bz; dz = r20 * bx + r21 * by + r22 * bz
            best = max_range
            for it in range(n_t):
                tt = 0.25 + (max_range - 0.25) * it / (n_t - 1)
                qx = px + tt * dx; qy = py + tt * dy; qz = pz + tt * dz
                if qz <= 0.0 or qz >= _depth_at(grid, x0, y0, res, qx, qy):
                    best = tt
                    break
            for o in range(O):
                if _sdf(okind[o], osize[o], oyaw[o], opos[o], px, py, pz, nrm) > max_range:
                    continue
                tt = 0.0
                for it in range(24):
                    g = _sdf(okind[o], osize[o], oyaw[o], opos[o], px + tt * dx, py + tt * dy, pz + tt * dz, nrm)
                    if g < 0.02:
                        if tt < best:
                            best = tt
                        break
                    tt += max(g, 0.02)
                    if tt > best:
                        break
            for j in range(N):
                kj = b_env * N + j
                if kj == k:
                    continue
                rx = eta[kj, 0] - px; ry = eta[kj, 1] - py; rz = eta[kj, 2] - pz
                proj = rx * dx + ry * dy + rz * dz
                perp2 = rx * rx + ry * ry + rz * rz - proj * proj
                if proj > 0 and perp2 < veh_r * veh_r:
                    tt = max(proj - math.sqrt(veh_r * veh_r - perp2), 0.0)
                    if tt < best:
                        best = tt
            out[k, bi] = best

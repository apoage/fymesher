"""FYM-K3 Step 2: Global integer edge-count quantisation via MILP (`scipy.optimize.milp`).

Solves simultaneously for every branch, saddle bridge, cap, and annulus reducer:
  - Circumferential counts (n_top[e], n_bot[e]): even on closed loops; mirrored arcs equal;
    arcs on the symmetry plane even via half-layout parity.
  - Meridional ring counts r[e]: >= 2 on leaf branches (protecting pure valence-4 landmark rims),
    >= 2 (or >= 3 on leaves) whenever a reducer band fires.
  - Saddle-bridge grids (w[m], h[m]): satisfy exact pants coupling equations with ZERO extra poles
    beyond the P5 lower bound of 4 valence-5 E-poles per pair of pants.
  - Annulus reducers (k_down[e], k_up[e]): n_top - n_bot = 2*(k_down - k_up), charged by their exact
    pole-pair count (1 pair = 2 irregular vertices per -2 step via 4-to-2 kite / 3-to-1 minpole).
  - Cap grids (p[i], q[i]): 2*(p+q) = n_cap (full) or 2*p_half + q = m_cap (symmetry half-cap).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from layout_graph import LayoutGraph


@dataclass
class QuantisationSolution:
    success: bool
    status: int
    message: str
    target_h: float
    objective: float
    n_top: dict[int, int] = field(default_factory=dict)
    n_bot: dict[int, int] = field(default_factory=dict)
    r_rings: dict[int, int] = field(default_factory=dict)
    k_red_down: dict[int, int] = field(default_factory=dict)
    k_red_up: dict[int, int] = field(default_factory=dict)
    bridge_w: dict[int, int] = field(default_factory=dict)   # w_half for mirror_pair; w for others
    bridge_h: dict[int, int] = field(default_factory=dict)   # h_half for on_plane; h for others
    cap_dims: dict[str, tuple[int, int]] = field(default_factory=dict)  # (p or p_half, q)
    predicted_quads_full: int = 0
    total_reducer_units: int = 0
    total_reducer_poles_full: int = 0
    reducer_locations: list[dict[str, Any]] = field(default_factory=list)
    mean_rel_arc_err: float = 0.0
    p5_base_poles_full: int = 0


def quantise_layout(
    lg: LayoutGraph,
    target_h: float,
    reducer_pole_weight: float = 0.24,
    ring_weight: float = 0.85,
    bridge_weight: float = 0.65,
    cap_weight: float = 0.40,
    min_closed_n: int = 4,
    allow_reducers: bool = True,
) -> QuantisationSolution:
    """Solve the global edge-count MILP on `lg` for target edge length `target_h`."""
    h = max(float(target_h), 1e-4)
    branch_ids = sorted(lg.branches.keys())
    saddle_ids = sorted(lg.saddles.keys())
    caps = lg.caps
    mult_full = 2 if lg.is_half else 1

    # Variable index registry
    var_names: list[str] = []
    var_lb: list[float] = []
    var_ub: list[float] = []
    var_int: list[int] = []
    var_obj: list[float] = []

    def add_var(name: str, lb: float, ub: float, is_int: bool, obj: float = 0.0) -> int:
        idx = len(var_names)
        var_names.append(name)
        var_lb.append(float(lb))
        var_ub.append(float(ub))
        var_int.append(1 if is_int else 0)
        var_obj.append(float(obj))
        return idx

    # Linear constraints: lb <= row @ x <= ub
    con_rows: list[list[tuple[int, float]]] = []
    con_lb: list[float] = []
    con_ub: list[float] = []

    def add_con(terms: list[tuple[int, float]], lb: float, ub: float) -> None:
        con_rows.append(terms)
        con_lb.append(float(lb))
        con_ub.append(float(ub))

    def add_abs_dev(var_idx: int, coeff: float, target: float, weight: float, name: str) -> None:
        """Add weight * |coeff * x[var_idx] - target| / max(target, 1) to objective."""
        denom = max(float(target), 1.0)
        d_idx = add_var(f"dev_{name}", 0.0, 1e6, is_int=False, obj=weight / denom)
        # d >= coeff*x - target  <=>  d - coeff*x >= -target
        add_con([(d_idx, 1.0), (var_idx, -coeff)], -target, math.inf)
        # d >= target - coeff*x  <=>  d + coeff*x >= +target
        add_con([(d_idx, 1.0), (var_idx, +coeff)], +target, math.inf)

    # 1. Branch variables
    #    - Closed branch: u_top, u_bot >= u_min (integer), n = 2*u (even!)
    #    - Open half-arc branch: m_top, m_bot >= 3 (integer; full loop = 2*m is even!)
    u_min_closed = max(2, min_closed_n // 2)
    idx_ntop: dict[int, int] = {}
    idx_nbot: dict[int, int] = {}
    scale_n: dict[int, float] = {}  # 2.0 for closed (n=2*u), 1.0 for open (m=1*m)
    idx_r: dict[int, int] = {}
    idx_kd: dict[int, int] = {}
    idx_ku: dict[int, int] = {}
    idx_z: dict[int, int] = {}

    # Mean branch area for area-importance weighting (so big regions dominate over tiny collars)
    mean_area = max(float(np.mean([lg.branches[nid].area for nid in branch_ids])), 1e-5)

    # Track open branches targeted by closed_to_open (need m_bot >= 3, already guaranteed!)
    for nid in branch_ids:
        br = lg.branches[nid]
        t_top = max(br.L_top / h, 4.0 if not br.is_open_arc else 3.0)
        t_bot = max(br.L_bot / h, 4.0 if not br.is_open_arc else 3.0)
        t_r = max(br.H_merid / h, 2.0 if br.is_leaf else 1.0)
        area_w = float(np.clip(math.sqrt(max(br.area, 1e-5) / mean_area), 0.55, 2.6))

        if br.is_open_arc:
            scale_n[nid] = 1.0
            ub_m = max(12, int(math.ceil(max(t_top, t_bot) * 2.5)) + 20)
            idx_ntop[nid] = add_var(f"mtop_{nid}", 3, ub_m, is_int=True)
            idx_nbot[nid] = add_var(f"mbot_{nid}", 3, ub_m, is_int=True)
        else:
            scale_n[nid] = 2.0
            ub_u = max(8, int(math.ceil(max(t_top, t_bot) * 1.4)) + 16)
            idx_ntop[nid] = add_var(f"utop_{nid}", u_min_closed, ub_u, is_int=True)
            idx_nbot[nid] = add_var(f"ubot_{nid}", u_min_closed, ub_u, is_int=True)

        r_min = 2 if br.is_leaf else 1
        r_ub = max(r_min + 4, int(math.ceil(t_r * 2.2)) + 6)
        idx_r[nid] = add_var(f"r_{nid}", r_min, r_ub, is_int=True)

        # Only permit reducers on branches with enough meridional height (>= 1.25 * h) so kites don't squash!
        branch_can_reduce = allow_reducers and (br.H_merid >= 1.25 * h)
        max_k = 24 if branch_can_reduce else 0
        # Cost per reducer unit = pole-pair count in active domain (1 pair = 2 poles per -2 step)
        k_cost = reducer_pole_weight * (1.25 if lg.is_half else 1.0)
        idx_kd[nid] = add_var(f"kd_{nid}", 0, max_k, is_int=True, obj=k_cost)
        idx_ku[nid] = add_var(f"ku_{nid}", 0, max_k, is_int=True, obj=k_cost)
        idx_z[nid] = add_var(f"z_{nid}", 0, 1 if branch_can_reduce else 0, is_int=True, obj=0.05 * k_cost)

        sc = scale_n[nid]
        # Annulus conservation: n_top - n_bot = 2*(kd - ku)
        add_con(
            [(idx_ntop[nid], sc), (idx_nbot[nid], -sc), (idx_kd[nid], -2.0), (idx_ku[nid], +2.0)],
            0.0, 0.0,
        )
        # Single-stage clean reducer bounds:
        #   - Open half-arc (4-sided patch): 4*kd <= m_top and 4*ku <= m_bot (clean tiled 4-to-2 kites, 0 plane defects)
        #   - Closed annulus: 3*kd <= n_top and 3*ku <= n_bot (single-stage height-2 4-to-2 / 3-to-1 minpole)
        if branch_can_reduce:
            factor = 4.0 if br.is_open_arc else 3.0
            add_con([(idx_ntop[nid], sc), (idx_kd[nid], -factor)], 0.0, math.inf)
            add_con([(idx_nbot[nid], sc), (idx_ku[nid], -factor)], 0.0, math.inf)
            # Ratio guard: n_bot >= 0.45 * n_top and n_top >= 0.45 * n_bot
            add_con([(idx_nbot[nid], 20.0 * sc), (idx_ntop[nid], -9.0 * sc)], 0.0, math.inf)
            add_con([(idx_ntop[nid], 20.0 * sc), (idx_nbot[nid], -9.0 * sc)], 0.0, math.inf)
            # Indicator link: kd + ku <= max_k * z
            add_con([(idx_kd[nid], 1.0), (idx_ku[nid], 1.0), (idx_z[nid], -float(max_k))], -math.inf, 0.0)
            # Ring room when reducer fires: leaf needs >= 2 + z (protects r0!), internal needs >= 1 + z (height-2 kite)
            if br.is_leaf:
                add_con([(idx_r[nid], 1.0), (idx_z[nid], -1.0)], 2.0, math.inf)
            else:
                add_con([(idx_r[nid], 1.0), (idx_z[nid], -1.0)], 1.0, math.inf)

        # Area-importance-weighted arc-length deviation objectives
        w_circ = area_w * (1.15 if br.is_leaf else 1.0)
        add_abs_dev(idx_ntop[nid], sc, t_top, w_circ, f"ntop_{nid}")
        add_abs_dev(idx_nbot[nid], sc, t_bot, w_circ, f"nbot_{nid}")
        add_abs_dev(idx_r[nid], 1.0, t_r, ring_weight * area_w, f"r_{nid}")

    # 2. Cap variables & coupling equations
    idx_cap_p: dict[str, int] = {}
    idx_cap_q: dict[str, int] = {}
    for cap in caps:
        nid = cap.node_id
        br = lg.branches[nid]
        v_arc = idx_nbot[nid] if cap.is_sink else idx_ntop[nid]
        sc = scale_n[nid]
        L_cap = br.L_bot if cap.is_sink else br.L_top
        t_cap = max(L_cap / h, 4.0 if not cap.is_open_arc else 3.0)

        if cap.is_open_arc:
            # Half-cap on Pi: 2*p_half + q = m_arc (p_half >= 1, q >= 1)
            ub_pq = max(8, int(math.ceil(t_cap * 2.0)) + 16)
            ip = add_var(f"cp_{cap.cap_id}", 1, ub_pq, is_int=True)
            iq = add_var(f"cq_{cap.cap_id}", 1, ub_pq, is_int=True)
            add_con([(ip, 2.0), (iq, 1.0), (v_arc, -sc)], 0.0, 0.0)
            t_p = max(1.0, 0.5 * cap.aspect_ratio * t_cap)
            t_q = max(1.0, (1.0 - cap.aspect_ratio) * t_cap)
        else:
            # Full cap: 2*(p + q) = n_arc (p >= 1, q >= 1)
            ub_pq = max(8, int(math.ceil(t_cap * 1.5)) + 16)
            ip = add_var(f"cp_{cap.cap_id}", 1, ub_pq, is_int=True)
            iq = add_var(f"cq_{cap.cap_id}", 1, ub_pq, is_int=True)
            add_con([(ip, 2.0), (iq, 2.0), (v_arc, -sc)], 0.0, 0.0)
            t_p = max(1.0, 0.5 * cap.aspect_ratio * t_cap)
            t_q = max(1.0, 0.5 * (1.0 - cap.aspect_ratio) * t_cap)

        idx_cap_p[cap.cap_id] = ip
        idx_cap_q[cap.cap_id] = iq
        add_abs_dev(ip, 1.0, t_p, cap_weight, f"cp_{cap.cap_id}")
        add_abs_dev(iq, 1.0, t_q, cap_weight, f"cq_{cap.cap_id}")

    # 3. Saddle / pants bridge variables & exact coupling equations
    idx_bw: dict[int, int] = {}
    idx_bh: dict[int, int] = {}
    for sid in saddle_ids:
        sd = lg.saddles[sid]
        t_w = max(sd.L_w / h, 1.0)
        t_h = max(sd.L_h / h, 1.0)
        # Prevent excessive bridge-width inflation (slivers across saddles like lincoln chin!)
        ub_w = max(3, int(math.ceil(t_w * 1.9)) + 2)
        ub_h = max(6, int(math.ceil(t_h * 2.5)) + 16)
        iw = add_var(f"bw_{sid}", 1, ub_w, is_int=True)
        ih = add_var(f"bh_{sid}", 1, ub_h, is_int=True)
        idx_bw[sid] = iw
        idx_bh[sid] = ih

        if sd.kind in ("full_binary", "off_plane", "closed_to_open"):
            ca, cb = sd.children[0], sd.children[1]
            # n_p_top = n_a_bot + n_b_bot + 2*(w - h)
            add_con(
                [
                    (idx_ntop[sid], scale_n[sid]),
                    (idx_nbot[ca], -scale_n[ca]),
                    (idx_nbot[cb], -scale_n[cb]),
                    (iw, -2.0),
                    (ih, +2.0),
                ],
                0.0, 0.0,
            )
            # Feasibility & anti-pinch bounds: h <= n_c - 2 AND 10*h <= 6*n_c + 5
            for ch_id in (ca, cb):
                add_con([(idx_nbot[ch_id], scale_n[ch_id]), (ih, -1.0)], 2.0, math.inf)
                add_con([(idx_nbot[ch_id], 6.0 * scale_n[ch_id]), (ih, -10.0)], -5.0, math.inf)

        elif sd.kind == "mirror_pair":
            ca = sd.children[0]
            # m_p_top = n_a_bot + 2*w_half - h  (full width w = 2*w_half even on Pi!)
            add_con(
                [
                    (idx_ntop[sid], scale_n[sid]),
                    (idx_nbot[ca], -scale_n[ca]),
                    (iw, -2.0),
                    (ih, +1.0),
                ],
                0.0, 0.0,
            )
            add_con([(idx_nbot[ca], scale_n[ca]), (ih, -1.0)], 2.0, math.inf)
            add_con([(idx_nbot[ca], 6.0 * scale_n[ca]), (ih, -10.0)], -5.0, math.inf)

        elif sd.kind == "on_plane":
            ca, cb = sd.children[0], sd.children[1]
            # m_p_top = m_a_bot + m_b_bot + w - 2*h_half  (full seam h = 2*h_half even across Pi!)
            add_con(
                [
                    (idx_ntop[sid], scale_n[sid]),
                    (idx_nbot[ca], -scale_n[ca]),
                    (idx_nbot[cb], -scale_n[cb]),
                    (iw, -1.0),
                    (ih, +2.0),
                ],
                0.0, 0.0,
            )
            for ch_id in (ca, cb):
                add_con([(idx_nbot[ch_id], scale_n[ch_id]), (ih, -1.0)], 1.0, math.inf)
                add_con([(idx_nbot[ch_id], 6.0 * scale_n[ch_id]), (ih, -10.0)], -4.0, math.inf)
        else:
            raise ValueError(f"Unknown saddle kind: {sd.kind}")

        add_abs_dev(iw, 1.0, t_w, bridge_weight * 1.35, f"bw_{sid}")
        add_abs_dev(ih, 1.0, t_h, bridge_weight, f"bh_{sid}")

    # 4. Full-mode bilateral mirror arc equality constraints
    for b1, b2 in lg.mirror_branch_pairs:
        if b1 in idx_ntop and b2 in idx_ntop:
            add_con([(idx_ntop[b1], scale_n[b1]), (idx_ntop[b2], -scale_n[b2])], 0.0, 0.0)
            add_con([(idx_nbot[b1], scale_n[b1]), (idx_nbot[b2], -scale_n[b2])], 0.0, 0.0)
            add_con([(idx_r[b1], 1.0), (idx_r[b2], -1.0)], 0.0, 0.0)
            c1, c2 = f"leaf_{b1}", f"leaf_{b2}"
            if c1 in idx_cap_p and c2 in idx_cap_p:
                add_con([(idx_cap_p[c1], 1.0), (idx_cap_p[c2], -1.0)], 0.0, 0.0)
                add_con([(idx_cap_q[c1], 1.0), (idx_cap_q[c2], -1.0)], 0.0, 0.0)

    # Assemble sparse matrix for scipy.optimize.milp (HiGHS)
    n_vars = len(var_names)
    n_cons = len(con_rows)
    import scipy.sparse as sp
    rows_i, cols_j, vals_v = [], [], []
    for ri, terms in enumerate(con_rows):
        for ci, val in terms:
            rows_i.append(ri)
            cols_j.append(ci)
            vals_v.append(val)
    A = sp.csc_matrix((vals_v, (rows_i, cols_j)), shape=(n_cons, n_vars), dtype=np.float64)

    res = milp(
        c=np.asarray(var_obj, dtype=np.float64),
        integrality=np.asarray(var_int, dtype=np.int8),
        bounds=Bounds(np.asarray(var_lb, dtype=np.float64), np.asarray(var_ub, dtype=np.float64)),
        constraints=LinearConstraint(A, np.asarray(con_lb, dtype=np.float64), np.asarray(con_ub, dtype=np.float64)),
        options={"time_limit": 5.0, "mip_rel_gap": 1e-4},
    )

    if not res.success or res.x is None:
        return QuantisationSolution(
            success=False, status=int(res.status), message=str(res.message),
            target_h=h, objective=float("inf"),
        )

    x = res.x
    n_top_out: dict[int, int] = {}
    n_bot_out: dict[int, int] = {}
    r_out: dict[int, int] = {}
    kd_out: dict[int, int] = {}
    ku_out: dict[int, int] = {}
    bw_out: dict[int, int] = {}
    bh_out: dict[int, int] = {}
    cap_out: dict[str, tuple[int, int]] = {}

    rel_errs: list[float] = []
    red_locs: list[dict[str, Any]] = []
    dom_quads = 0

    for nid in branch_ids:
        sc = int(round(scale_n[nid]))
        nt = sc * int(round(x[idx_ntop[nid]]))
        nb = sc * int(round(x[idx_nbot[nid]]))
        rr = int(round(x[idx_r[nid]]))
        kd = int(round(x[idx_kd[nid]]))
        ku = int(round(x[idx_ku[nid]]))
        n_top_out[nid] = nt
        n_bot_out[nid] = nb
        r_out[nid] = rr
        kd_out[nid] = kd
        ku_out[nid] = ku

        br = lg.branches[nid]
        t_top = max(br.L_top / h, 1.0)
        t_bot = max(br.L_bot / h, 1.0)
        t_r = max(br.H_merid / h, 1.0)
        rel_errs.append(abs(nt - t_top) / t_top)
        rel_errs.append(abs(nb - t_bot) / t_bot)
        rel_errs.append(abs(rr - t_r) / t_r)

        # Estimate quads along branch (exact for equal; accurate for height-2 kite reducers)
        dom_quads += int(round(0.5 * (nt + nb) * rr))
        if kd > 0 or ku > 0:
            red_locs.append({
                "node_id": nid,
                "is_leaf": br.is_leaf,
                "is_open_arc": br.is_open_arc,
                "landmark_id": br.landmark_id,
                "n_top": nt,
                "n_bot": nb,
                "k_down": kd,
                "k_up": ku,
                "poles_added_full": 2 * (kd + ku) * mult_full,
            })

    for cap in caps:
        pv = int(round(x[idx_cap_p[cap.cap_id]]))
        qv = int(round(x[idx_cap_q[cap.cap_id]]))
        cap_out[cap.cap_id] = (pv, qv)
        dom_quads += pv * qv

    for sid in saddle_ids:
        wv = int(round(x[idx_bw[sid]]))
        hv = int(round(x[idx_bh[sid]]))
        bw_out[sid] = wv
        bh_out[sid] = hv
        dom_quads += wv * hv

    tot_red_units = sum(kd_out[nid] + ku_out[nid] for nid in branch_ids)
    tot_red_poles_full = 2 * tot_red_units * mult_full

    # Base P5 pole count for this exact patch topology (0 reducers)
    # Caps: 4 val-3 per full cap (2 per half-cap * 2 = 4)
    # Saddles: 4 val-5 per full/off_plane/closed_to_open (2 per mirror_pair/on_plane * 2 = 4)
    base_v3_dom = sum(2 if c.is_open_arc else 4 for c in caps)
    base_v5_dom = sum(
        2 if lg.saddles[sid].kind in ("mirror_pair", "on_plane") else 4
        for sid in saddle_ids
    )
    p5_base_full = (base_v3_dom + base_v5_dom) * mult_full

    return QuantisationSolution(
        success=True,
        status=int(res.status),
        message=str(res.message),
        target_h=h,
        objective=float(res.fun),
        n_top=n_top_out,
        n_bot=n_bot_out,
        r_rings=r_out,
        k_red_down=kd_out,
        k_red_up=ku_out,
        bridge_w=bw_out,
        bridge_h=bh_out,
        cap_dims=cap_out,
        predicted_quads_full=int(dom_quads * mult_full),
        total_reducer_units=tot_red_units,
        total_reducer_poles_full=tot_red_poles_full,
        reducer_locations=red_locs,
        mean_rel_arc_err=round(float(np.mean(rel_errs)), 4) if rel_errs else 0.0,
        p5_base_poles_full=p5_base_full,
    )


def solve_budget_h(
    lg: LayoutGraph,
    target_quads: int,
    *,
    tol_rel: float = 0.04,
    max_iters: int = 12,
    reducer_pole_weight: float = 0.24,
) -> QuantisationSolution:
    """Iterate target edge length `h` so MILP predicted quad count hits `target_quads` within `tol_rel`."""
    q_targ = max(80, int(target_quads))
    h_cur = math.sqrt(max(lg.total_area_full, 1e-6) / q_targ)
    # Allow n=4 on closed cuffs when budget is tight (<= 1000 quads) so 1.5k budget hits cleanly!
    min_cn = 4 if q_targ <= 1100 else 6

    best_sol: QuantisationSolution | None = None
    best_err = float("inf")
    h_lo: float | None = None   # smaller h -> MORE quads (Q > target)
    h_hi: float | None = None   # larger h -> FEWER quads (Q < target)

    for it in range(max_iters):
        sol = quantise_layout(
            lg, target_h=h_cur, reducer_pole_weight=reducer_pole_weight, min_closed_n=min_cn,
        )
        if not sol.success:
            # Fallback relaxing min_closed_n to 4
            sol = quantise_layout(
                lg, target_h=h_cur, reducer_pole_weight=reducer_pole_weight, min_closed_n=4,
            )
            if not sol.success:
                h_cur *= 0.85
                continue

        q_pred = max(sol.predicted_quads_full, 1)
        rel_err = abs(q_pred - q_targ) / q_targ
        if rel_err < best_err:
            best_err = rel_err
            best_sol = sol

        if rel_err <= tol_rel:
            return sol

        if q_pred > q_targ:
            h_lo = h_cur if (h_lo is None or h_cur > h_lo) else h_lo
        else:
            h_hi = h_cur if (h_hi is None or h_cur < h_hi) else h_hi

        if h_lo is not None and h_hi is not None:
            # Bracketed geometric bisection
            h_next = math.sqrt(h_lo * h_hi)
            if abs(h_hi - h_lo) / max(h_next, 1e-9) < 1e-3:
                break
        else:
            # Smooth square-root scaling toward target
            ratio = math.sqrt(q_pred / q_targ)
            ratio = float(np.clip(ratio, 0.55, 1.85))
            h_next = h_cur * ratio
        h_cur = max(1e-3, min(0.5, h_next))

    assert best_sol is not None, "MILP failed to find any feasible quantisation"
    return best_sol

// FYM-BK3 vendor-neutral WebGPU compute ray stage (`wgpu` 31 + pure WebGPU-core WGSL, zero vendor extensions).
//
// Storage buffer bindings per stage: 8 (== WebGPU-core `max_storage_buffers_per_shader_stage == 8`):
//   binding 0..1: `nodes0..nodes1` (`array<Node>`, 32 B/node, chunked across 2 banks -> up to 67M nodes @ 1 GiB/bank)
//   binding 2..5: `tris0..tris3` (`array<f32>`, 9 f32 = 36 B/slot `[a.xyz, e1.xyz, e2.xyz]`, chunked across 4 banks)
//   binding 6: `queries` (`array<vec4<f32>>`, 4 vec4 = 64 B/query)
//   binding 7: `results` (`array<u32>`, 4 u32 = 16 B/query for correspondence, 8 u32 = 32 B/query for hemisphere)
//   binding 8: `prm` (`Params`, uniform)

struct Node {
    lo: vec3<f32>,
    a: u32,
    hi: vec3<f32>,
    b: u32,
}

struct Params {
    n_items: u32,
    row_stride: u32,
    tris_per_bank: u32,
    n_rays: u32,
    seed32: u32,
    grid_dim: u32,
    nodes_per_bank: u32,
    pad1: u32,
}

@group(0) @binding(0) var<storage, read> nodes0: array<Node>;
@group(0) @binding(1) var<storage, read> nodes1: array<Node>;
@group(0) @binding(2) var<storage, read> tris0: array<f32>;
@group(0) @binding(3) var<storage, read> tris1: array<f32>;
@group(0) @binding(4) var<storage, read> tris2: array<f32>;
@group(0) @binding(5) var<storage, read> tris3: array<f32>;
@group(0) @binding(6) var<storage, read> queries: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> results: array<u32>;
@group(0) @binding(8) var<uniform> prm: Params;

fn load_node(idx: u32) -> Node {
    if (idx < prm.nodes_per_bank) {
        return nodes0[idx];
    }
    return nodes1[idx - prm.nodes_per_bank];
}

const LEAF_BIT: u32 = 0x80000000u;
const BAND: f32 = 1e-2;
const TAU: f32 = 6.283185307179586;

struct TriData {
    a: vec3<f32>,
    e1: vec3<f32>,
    e2: vec3<f32>,
}

fn load_tri(slot: u32) -> TriData {
    let bank = slot / prm.tris_per_bank;
    let loc = (slot - bank * prm.tris_per_bank) * 9u;
    if (bank == 0u) {
        return TriData(
            vec3<f32>(tris0[loc], tris0[loc + 1u], tris0[loc + 2u]),
            vec3<f32>(tris0[loc + 3u], tris0[loc + 4u], tris0[loc + 5u]),
            vec3<f32>(tris0[loc + 6u], tris0[loc + 7u], tris0[loc + 8u]),
        );
    } else if (bank == 1u) {
        return TriData(
            vec3<f32>(tris1[loc], tris1[loc + 1u], tris1[loc + 2u]),
            vec3<f32>(tris1[loc + 3u], tris1[loc + 4u], tris1[loc + 5u]),
            vec3<f32>(tris1[loc + 6u], tris1[loc + 7u], tris1[loc + 8u]),
        );
    } else if (bank == 2u) {
        return TriData(
            vec3<f32>(tris2[loc], tris2[loc + 1u], tris2[loc + 2u]),
            vec3<f32>(tris2[loc + 3u], tris2[loc + 4u], tris2[loc + 5u]),
            vec3<f32>(tris2[loc + 6u], tris2[loc + 7u], tris2[loc + 8u]),
        );
    } else {
        return TriData(
            vec3<f32>(tris3[loc], tris3[loc + 1u], tris3[loc + 2u]),
            vec3<f32>(tris3[loc + 3u], tris3[loc + 4u], tris3[loc + 5u]),
            vec3<f32>(tris3[loc + 6u], tris3[loc + 7u], tris3[loc + 8u]),
        );
    }
}

// Returns entry t0 if hit, or 1e38 if missed.
fn box_entry(i: u32, o: vec3<f32>, inv: vec3<f32>, tmax: f32) -> f32 {
    let n = load_node(i);
    let a = (n.lo - o) * inv;
    let b = (n.hi - o) * inv;
    let near = min(a, b);
    let far = max(a, b);
    let t0 = max(max(0.0, near.x), max(near.y, near.z));
    let t1 = min(min(tmax, far.x), min(far.y, far.z));
    if (t0 <= t1 * 1.000002 + 2e-7) {
        return t0;
    }
    return 1.0e38;
}

// ---------------------------------------------------------------------------------------------------------------------
// Kernel 1: Correspondence ray stage (nearest front-facing hit + BAND=1e-2 ambiguous defer to CPU f64)
// ---------------------------------------------------------------------------------------------------------------------

@compute @workgroup_size(64)
fn trace_correspondence(@builtin(global_invocation_id) gid: vec3<u32>) {
    let item = gid.x + gid.y * prm.row_stride;
    if (item >= prm.n_items) {
        return;
    }
    let q_base = item * 4u;
    let q0 = queries[q_base];
    let q1 = queries[q_base + 1u];
    let q2 = queries[q_base + 2u];
    let q3 = queries[q_base + 3u];

    let o = q0.xyz;
    let tmax_init = q0.w;
    let d = q1.xyz;
    let min_cos = q1.w;
    let inv = q2.xyz;
    let ref_n = q3.xyz;

    let r_base = item * 4u;
    if (box_entry(0u, o, inv, tmax_init) >= 0.5e38) {
        results[r_base] = 0u;
        results[r_base + 1u] = 0xFFFFFFFFu;
        results[r_base + 2u] = bitcast<u32>(tmax_init);
        results[r_base + 3u] = 0u;
        return;
    }

    var stack: array<u32, 64>;
    var sp: u32 = 1u;
    stack[0] = 0u;
    var best_t: f32 = tmax_init;
    var best_slot: u32 = 0xFFFFFFFFu;
    var amb: bool = false;

    loop {
        if (sp == 0u) {
            break;
        }
        sp -= 1u;
        let idx = stack[sp];
        let tcut = best_t * 1.0001 + 1e-5;
        if (box_entry(idx, o, inv, tcut) >= 0.5e38) {
            continue;
        }
        let n = load_node(idx);
        if ((n.b & LEAF_BIT) != 0u) {
            let e = n.b & ~LEAF_BIT;
            for (var s = n.a; s < e; s++) {
                let tri = load_tri(s);
                let p = cross(d, tri.e2);
                let det = dot(tri.e1, p);
                if (abs(det) <= 1e-30) {
                    continue;
                }
                let inv_det = 1.0 / det;
                let sv = o - tri.a;
                let u = dot(sv, p) * inv_det;
                if (u < -BAND || u > 1.0 + BAND) {
                    continue;
                }
                let q = cross(sv, tri.e1);
                let v = dot(d, q) * inv_det;
                if (v < -BAND || u + v > 1.0 + BAND) {
                    continue;
                }
                let tt = dot(tri.e2, q) * inv_det;
                if (tt <= -1e-4 || tt > tcut * 1.001 + 1e-4) {
                    continue;
                }
                if (min_cos > -1.0) {
                    let raw_n = cross(tri.e1, tri.e2);
                    let rl = length(raw_n);
                    if (rl <= 1e-30) {
                        amb = true;
                        continue;
                    }
                    let cval = dot(raw_n, ref_n) / rl;
                    if (abs(cval - min_cos) <= 2e-3) {
                        amb = true;
                        continue;
                    }
                    if (cval < min_cos) {
                        continue;
                    }
                }
                if (u > BAND && v > BAND && (u + v) < (1.0 - BAND) && tt > 1e-6 && tt <= best_t) {
                    if (best_slot != 0xFFFFFFFFu && abs(tt - best_t) <= 1e-4 * max(1.0, best_t)) {
                        amb = true;
                    }
                    best_t = tt;
                    best_slot = s;
                } else {
                    amb = true;
                }
            }
        } else {
            if (sp + 2u > 64u) {
                amb = true;
                break;
            }
            let tl = box_entry(n.a, o, inv, tcut);
            let tr = box_entry(n.b, o, inv, tcut);
            let hl = tl < 0.5e38;
            let hr = tr < 0.5e38;
            if (hl && hr) {
                if (tl <= tr) {
                    stack[sp] = n.b;
                    stack[sp + 1u] = n.a;
                } else {
                    stack[sp] = n.a;
                    stack[sp + 1u] = n.b;
                }
                sp += 2u;
            } else if (hl) {
                stack[sp] = n.a;
                sp += 1u;
            } else if (hr) {
                stack[sp] = n.b;
                sp += 1u;
            }
        }
    }

    var status: u32 = 0u;
    if (amb) {
        status = 2u;
    } else if (best_slot != 0xFFFFFFFFu) {
        status = 1u;
    }
    results[r_base] = status;
    results[r_base + 1u] = best_slot;
    results[r_base + 2u] = bitcast<u32>(best_t);
    results[r_base + 3u] = 0u;
}

// ---------------------------------------------------------------------------------------------------------------------
// Kernel 2: Deterministic stratified cosine-weighted hemisphere stage (`ao`, `bent_normal`, `thickness`)
// Bit-identical `u32` Murmur3 hash + Duff et al. (2017) ONB matching `kernels_cpu.rs`!
// ---------------------------------------------------------------------------------------------------------------------

fn hash4_u32(s0: u32, s1: u32, s2: u32, s3: u32) -> u32 {
    var h: u32 = s0 * 0x9E3779B1u + s1 * 0x85EBCA77u + s2 * 0xC2B2AE3Du + s3 * 0x27D4EB2Fu;
    h = h ^ (h >> 16u);
    h = h * 0x85EBCA6Bu;
    h = h ^ (h >> 13u);
    h = h * 0xC2B2AE35u;
    h = h ^ (h >> 16u);
    return h;
}

fn u32_to_unit_f32(h: u32) -> f32 {
    return f32(h >> 8u) * (1.0 / 16777216.0);
}

struct Onb {
    t: vec3<f32>,
    b: vec3<f32>,
}

fn build_onb(n: vec3<f32>) -> Onb {
    var s: f32 = -1.0;
    if (n.z >= 0.0) {
        s = 1.0;
    }
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    let t_ax = vec3<f32>(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
    let b_ax = vec3<f32>(b, s + n.y * n.y * a, -n.y);
    return Onb(t_ax, b_ax);
}

fn stratified_cosine_dir(seed32: u32, gx: u32, gy: u32, sub_idx: u32, ray_idx: u32) -> vec3<f32> {
    let tag_u = (sub_idx << 24u) | (ray_idx << 1u);
    let tag_v = tag_u | 1u;
    let jx = u32_to_unit_f32(hash4_u32(seed32, gx, gy, tag_u));
    let jy = u32_to_unit_f32(hash4_u32(seed32, gx, gy, tag_v));
    var u1 = jx;
    var u2 = jy;
    let g = prm.grid_dim;
    if (g >= 1u && ray_idx < g * g) {
        let ix = ray_idx % g;
        let iy = ray_idx / g;
        let inv_g = 1.0 / f32(g);
        u1 = (f32(ix) + jx) * inv_g;
        u2 = (f32(iy) + jy) * inv_g;
    }
    let r = sqrt(clamp(u1, 0.0, 1.0));
    let phi = TAU * u2;
    let z = sqrt(max(1e-6, 1.0 - u1));
    return vec3<f32>(r * cos(phi), r * sin(phi), z);
}

fn safe_inv_dir(d: vec3<f32>) -> vec3<f32> {
    let sx = select(-1.0, 1.0, d.x >= 0.0);
    let sy = select(-1.0, 1.0, d.y >= 0.0);
    let sz = select(-1.0, 1.0, d.z >= 0.0);
    return vec3<f32>(
        1.0 / select(d.x, sx * 1e-20, abs(d.x) < 1e-20),
        1.0 / select(d.y, sy * 1e-20, abs(d.y) < 1e-20),
        1.0 / select(d.z, sz * 1e-20, abs(d.z) < 1e-20),
    );
}

fn any_hit_f32(o: vec3<f32>, d: vec3<f32>, tmax: f32) -> bool {
    let inv = safe_inv_dir(d);
    if (box_entry(0u, o, inv, tmax) >= 0.5e38) {
        return false;
    }
    var stack: array<u32, 64>;
    var sp: u32 = 1u;
    stack[0] = 0u;
    loop {
        if (sp == 0u) {
            break;
        }
        sp -= 1u;
        let idx = stack[sp];
        if (box_entry(idx, o, inv, tmax) >= 0.5e38) {
            continue;
        }
        let n = load_node(idx);
        if ((n.b & LEAF_BIT) != 0u) {
            let e = n.b & ~LEAF_BIT;
            for (var s = n.a; s < e; s++) {
                let tri = load_tri(s);
                let p = cross(d, tri.e2);
                let det = dot(tri.e1, p);
                if (abs(det) <= 1e-30) {
                    continue;
                }
                let inv_det = 1.0 / det;
                let sv = o - tri.a;
                let u = dot(sv, p) * inv_det;
                if (u < 0.0 || u > 1.0) {
                    continue;
                }
                let q = cross(sv, tri.e1);
                let v = dot(d, q) * inv_det;
                if (v < 0.0 || (u + v) > 1.0) {
                    continue;
                }
                let tt = dot(tri.e2, q) * inv_det;
                if (tt > 0.0 && tt < tmax) {
                    return true;
                }
            }
        } else {
            if (sp + 2u > 64u) {
                break;
            }
            let tl = box_entry(n.a, o, inv, tmax);
            let tr = box_entry(n.b, o, inv, tmax);
            let hl = tl < 0.5e38;
            let hr = tr < 0.5e38;
            if (hl && hr) {
                if (tl <= tr) {
                    stack[sp] = n.b;
                    stack[sp + 1u] = n.a;
                } else {
                    stack[sp] = n.a;
                    stack[sp + 1u] = n.b;
                }
                sp += 2u;
            } else if (hl) {
                stack[sp] = n.a;
                sp += 1u;
            } else if (hr) {
                stack[sp] = n.b;
                sp += 1u;
            }
        }
    }
    return false;
}

fn nearest_hit_dist_f32(o: vec3<f32>, d: vec3<f32>, tmax: f32) -> f32 {
    let inv = safe_inv_dir(d);
    if (box_entry(0u, o, inv, tmax) >= 0.5e38) {
        return tmax;
    }
    var stack: array<u32, 64>;
    var sp: u32 = 1u;
    stack[0] = 0u;
    var best_t: f32 = tmax;
    loop {
        if (sp == 0u) {
            break;
        }
        sp -= 1u;
        let idx = stack[sp];
        if (box_entry(idx, o, inv, best_t) >= 0.5e38) {
            continue;
        }
        let n = load_node(idx);
        if ((n.b & LEAF_BIT) != 0u) {
            let e = n.b & ~LEAF_BIT;
            for (var s = n.a; s < e; s++) {
                let tri = load_tri(s);
                let p = cross(d, tri.e2);
                let det = dot(tri.e1, p);
                if (abs(det) <= 1e-30) {
                    continue;
                }
                let inv_det = 1.0 / det;
                let sv = o - tri.a;
                let u = dot(sv, p) * inv_det;
                if (u < 0.0 || u > 1.0) {
                    continue;
                }
                let q = cross(sv, tri.e1);
                let v = dot(d, q) * inv_det;
                if (v < 0.0 || (u + v) > 1.0) {
                    continue;
                }
                let tt = dot(tri.e2, q) * inv_det;
                if (tt > 0.0 && tt < best_t) {
                    best_t = tt;
                }
            }
        } else {
            if (sp + 2u > 64u) {
                break;
            }
            let tl = box_entry(n.a, o, inv, best_t);
            let tr = box_entry(n.b, o, inv, best_t);
            let hl = tl < 0.5e38;
            let hr = tr < 0.5e38;
            if (hl && hr) {
                if (tl <= tr) {
                    stack[sp] = n.b;
                    stack[sp + 1u] = n.a;
                } else {
                    stack[sp] = n.a;
                    stack[sp + 1u] = n.b;
                }
                sp += 2u;
            } else if (hl) {
                stack[sp] = n.a;
                sp += 1u;
            } else if (hr) {
                stack[sp] = n.b;
                sp += 1u;
            }
        }
    }
    return best_t;
}

@compute @workgroup_size(64)
fn trace_hemisphere(@builtin(global_invocation_id) gid: vec3<u32>) {
    let item = gid.x + gid.y * prm.row_stride;
    if (item >= prm.n_items) {
        return;
    }
    let q_base = item * 4u;
    let h0 = queries[q_base];
    let h1 = queries[q_base + 1u];
    let h2 = queries[q_base + 2u];
    let h3 = queries[q_base + 3u];

    let hit_pt = h0.xyz;
    let eps = h0.w;
    let geom_n = h1.xyz;
    let ao_dist = h1.w;
    let world_n = h2.xyz;
    let thick_dist = h2.w;

    let gx = bitcast<u32>(h3.x);
    let gy = bitcast<u32>(h3.y);
    let sub_idx = bitcast<u32>(h3.z);
    let flags = bitcast<u32>(h3.w);

    var ao_val: f32 = 1.0;
    var bent_w: vec3<f32> = world_n;

    if ((flags & 1u) != 0u) {
        let onb = build_onb(world_n);
        let orig = hit_pt + geom_n * eps;
        var unocc: u32 = 0u;
        var valid: u32 = 0u;
        var bent_acc = vec3<f32>(0.0, 0.0, 0.0);
        for (var r: u32 = 0u; r < prm.n_rays; r++) {
            let loc = stratified_cosine_dir(prm.seed32, gx, gy, sub_idx, r);
            let dir = normalize(loc.x * onb.t + loc.y * onb.b + loc.z * world_n);
            if (dot(dir, geom_n) <= 1e-3) {
                continue;
            }
            valid += 1u;
            if (!any_hit_f32(orig, dir, ao_dist)) {
                unocc += 1u;
                bent_acc += dir;
            }
        }
        if (valid > 0u) {
            ao_val = f32(unocc) / f32(valid);
        }
        let bl = length(bent_acc);
        if (bl > 1e-6) {
            bent_w = bent_acc / bl;
        }
    }

    var thick_norm: f32 = 1.0;
    if ((flags & 2u) != 0u) {
        let in_n = -geom_n;
        let onb_in = build_onb(in_n);
        let orig_in = hit_pt + in_n * eps;
        var d_sum: f32 = 0.0;
        let seed_in = prm.seed32 ^ 0xA5A55A5Au;
        for (var r: u32 = 0u; r < prm.n_rays; r++) {
            let loc = stratified_cosine_dir(seed_in, gx, gy, sub_idx, r);
            let dir = normalize(loc.x * onb_in.t + loc.y * onb_in.b + loc.z * in_n);
            d_sum += nearest_hit_dist_f32(orig_in, dir, thick_dist);
        }
        thick_norm = clamp((d_sum / f32(max(1u, prm.n_rays))) / max(1e-12, thick_dist), 0.0, 1.0);
    }

    let r_base = item * 8u;
    results[r_base] = bitcast<u32>(ao_val);
    results[r_base + 1u] = bitcast<u32>(bent_w.x);
    results[r_base + 2u] = bitcast<u32>(bent_w.y);
    results[r_base + 3u] = bitcast<u32>(bent_w.z);
    results[r_base + 4u] = bitcast<u32>(thick_norm);
    results[r_base + 5u] = 0u;
    results[r_base + 6u] = 0u;
    results[r_base + 7u] = 0u;
}

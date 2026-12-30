//! Vendor-neutral WebGPU compute ray stage (`wgpu` 31 + pure WebGPU-core WGSL, cargo feature `gpu`, FYM-BK3 Stage S4).
//!
//! Hard-requirement guarantees:
//! - **H1 (Vendor-neutral WebGPU core)**: requests `wgpu::Features::empty()` (zero non-core features) and starts from
//!   `wgpu::Limits::default()` (WebGPU-core specification baseline), raising only the two core buffer-capacity limits
//!   (`max_storage_buffer_binding_size`, `max_buffer_size`) clamped to the adapter's reported limits.
//! - **H2 (CPU == GPU + 1-line fallback)**: two-tier `f32` GPU BVH traversal (`BAND = 1e-2`) + `O(1)` single-triangle
//!   `f64` refinement for clean interior hits and exact CPU `f64` re-trace for the `< 3%` ambiguous edge rays; pure
//!   `u32` Murmur3 stratified hemisphere RNG matching `kernels_cpu.rs`; automatic CPU fallback with **one stderr line**
//!   when no GPU adapter is available.
//! - **H5 (Scale to 50 M triangles)**: 4-bank `tris0..tris3` storage buffer split + `16 MiB` chunked `queue.write_buffer`
//!   upload with `64 MiB` staging-belt flushes; query batches dynamically sized to `device.limits()`.

use rayon::prelude::*;

use crate::bake::kernels_cpu::{
    trace_one_correspondence_cpu, CorrespondenceHit, CorrespondenceQuery, HemisphereEval,
};
use crate::bake::material::HighScene;
use crate::bake::raster::RasterSample;
use crate::bvh::Prim;
use crate::math::*;
use crate::{Error, Result};

const UPLOAD_CHUNK_BYTES: usize = 16 * 1024 * 1024; // 16 MiB per write_buffer slice
const UPLOAD_FLUSH_BYTES: usize = 64 * 1024 * 1024; // flush staging belt every 64 MiB
const WG_SIZE: u32 = 64;

/// Strictly WebGPU-core features (`Features::empty()`) and WebGPU-core `Limits::default()` with only the two core
/// buffer-capacity limits raised up to `min(adapter_limits, 1 GiB)`.
///
/// Returns `(required_features, required_limits, requested_above_default_list)` for H1 auditing & unit testing.
pub fn requested_core_features_and_limits(
    adapter_limits: &wgpu::Limits,
) -> (wgpu::Features, wgpu::Limits, Vec<(&'static str, u64)>) {
    let features = wgpu::Features::empty();
    let def = wgpu::Limits::default();
    let mut lim = def.clone();
    let cap_1gib: u64 = 1 << 30;

    let want_bind = adapter_limits
        .max_storage_buffer_binding_size
        .min(cap_1gib)
        .max(def.max_storage_buffer_binding_size);
    let want_buf = adapter_limits
        .max_buffer_size
        .min(cap_1gib)
        .max(def.max_buffer_size);

    lim.max_storage_buffer_binding_size = want_bind;
    lim.max_buffer_size = want_buf;

    let mut raised = Vec::new();
    if lim.max_storage_buffer_binding_size > def.max_storage_buffer_binding_size {
        raised.push((
            "max_storage_buffer_binding_size",
            lim.max_storage_buffer_binding_size,
        ));
    }
    if lim.max_buffer_size > def.max_buffer_size {
        raised.push(("max_buffer_size", lim.max_buffer_size));
    }
    (features, lim, raised)
}

/// Metadata of the selected WebGPU adapter for `BakeReport` and H1 portability verification.
#[derive(Clone, Debug)]
pub struct GpuAdapterSummary {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub driver: String,
    pub max_storage_binding_bytes: u64,
    pub tris_per_bank: u32,
    pub max_queries_per_batch: usize,
}

/// Persistent GPU scene holding the uploaded BVH across all tiles of a bake.
pub struct GpuBakeContext {
    pub info: GpuAdapterSummary,
    device: wgpu::Device,
    queue: wgpu::Queue,
    bgl: wgpu::BindGroupLayout,
    corr_pipeline: wgpu::ComputePipeline,
    hemi_pipeline: wgpu::ComputePipeline,
    b_nodes: [wgpu::Buffer; 2],
    b_tris: [wgpu::Buffer; 4],
    b_params: wgpu::Buffer,
    nodes_per_bank: u32,
    tris_per_bank: u32,
    max_wg_dim: u32,
    /// FYM-BK3v: the first uncaptured device error (out of memory, validation, device lost). wgpu's default handler
    /// panics; this one records the error so the bake falls back to the CPU at init or exits 2 with a message mid-run.
    err_slot: std::sync::Arc<std::sync::Mutex<Option<String>>>,
    /// Test hook `FYMESHER_GPU_FAIL_AFTER_BATCHES=N`: report a device error after N batches (simulates a lost
    /// adapter mid-tile, which cannot be provoked on demand).
    fail_after_batches: Option<usize>,
    batches_run: std::sync::atomic::AtomicUsize,
}

fn gpu_err(e: impl std::fmt::Display) -> Error {
    Error::Invalid(format!("bake gpu: {e}"))
}

fn upload_storage_chunked(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    bytes: &[u8],
) -> Result<wgpu::Buffer> {
    let raw_len = bytes.len().max(64);
    let aligned_len = raw_len.div_ceil(4) * 4;
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: aligned_len as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    if bytes.is_empty() {
        return Ok(buf);
    }
    let mut offset = 0usize;
    let mut since_flush = 0usize;
    while offset < bytes.len() {
        crate::progress::checkpoint();
        let end = (offset + UPLOAD_CHUNK_BYTES).min(bytes.len());
        let slice = &bytes[offset..end];
        if slice.len().is_multiple_of(4) {
            queue.write_buffer(&buf, offset as u64, slice);
        } else {
            let mut tail = slice.to_vec();
            while !tail.len().is_multiple_of(4) {
                tail.push(0);
            }
            queue.write_buffer(&buf, offset as u64, &tail);
        }
        since_flush += end - offset;
        offset = end;
        if since_flush >= UPLOAD_FLUSH_BYTES || offset == bytes.len() {
            queue.submit([]);
            device.poll(wgpu::PollType::wait_indefinitely()).map_err(gpu_err)?;
            since_flush = 0;
        }
    }
    Ok(buf)
}

fn select_adapter(instance: &wgpu::Instance) -> Option<wgpu::Adapter> {
    let pref = std::env::var("FYMESHER_GPU_ADAPTER").ok().unwrap_or_default();
    let pref_low = pref.trim().to_ascii_lowercase();
    if !pref_low.is_empty() {
        let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::PRIMARY));
        if pref_low == "software" || pref_low == "cpu" || pref_low == "lavapipe" {
            if let Some(a) = adapters.into_iter().find(|a| {
                let inf = a.get_info();
                inf.device_type == wgpu::DeviceType::Cpu
                    || inf.name.to_ascii_lowercase().contains("llvmpipe")
                    || inf.name.to_ascii_lowercase().contains("lavapipe")
            }) {
                return Some(a);
            }
            return None;
        }
        if pref_low == "hardware" {
            if let Some(a) = adapters.into_iter().find(|a| {
                matches!(
                    a.get_info().device_type,
                    wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
                )
            }) {
                return Some(a);
            }
            return None;
        }
        if let Some(a) = adapters
            .into_iter()
            .find(|a| a.get_info().name.to_ascii_lowercase().contains(&pref_low))
        {
            return Some(a);
        }
        return None;
    }
    pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        ..Default::default()
    }))
    .ok()
}

impl GpuBakeContext {
    /// Attempt to initialise the vendor-neutral WebGPU context and upload `high.bvh` in chunks.
    /// `bank_tris_override` allows tests to force multi-bank splitting on small meshes.
    pub fn try_init(high: &HighScene, bank_tris_override: Option<u32>) -> Result<Option<Self>> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let Some(adapter) = select_adapter(&instance) else {
            return Ok(None);
        };
        let a_info = adapter.get_info();
        let a_lim = adapter.limits();
        let (req_features, req_limits, _) = requested_core_features_and_limits(&a_lim);
        debug_assert!(req_features.is_empty(), "H1: non-core wgpu feature requested!");

        let (nodes, tri32, _) = high.bvh.gpu_raw_tables();
        // FYM-BK3v: `FYMESHER_GPU_MAX_BINDING_BYTES` caps the bytes per storage bank below what the adapter grants,
        // so a test (or a user) can reproduce a small-limit adapter (an integrated GPU at the WebGPU-core 128 MiB)
        // on a big card. It never raises a limit.
        let max_bind = match std::env::var("FYMESHER_GPU_MAX_BINDING_BYTES").ok().and_then(|v| v.trim().parse::<u64>().ok()) {
            Some(cap) if cap >= 64 => cap.min(req_limits.max_storage_buffer_binding_size) as usize,
            _ => req_limits.max_storage_buffer_binding_size as usize,
        };
        let max_nodes_per_bank_hw = (max_bind / 32).max(1) as u32;
        let nodes_per_bank = bank_tris_override
            .map(|o| o.saturating_mul(2).clamp(1, max_nodes_per_bank_hw))
            .unwrap_or(max_nodes_per_bank_hw);
        if (nodes.len() as u64) > 2u64 * (nodes_per_bank as u64) {
            return Err(gpu_err(format!(
                "BVH node array ({} nodes) exceeds 2 storage banks x {} nodes/bank",
                nodes.len(),
                nodes_per_bank
            )));
        }
        let max_tris_per_bank_hw = (max_bind / 36).max(1) as u32;
        let tris_per_bank = bank_tris_override
            .map(|o| o.clamp(1, max_tris_per_bank_hw))
            .unwrap_or(max_tris_per_bank_hw);
        if (tri32.len() as u64) > 4u64 * (tris_per_bank as u64) {
            return Err(gpu_err(format!(
                "high mesh has {} triangles, exceeding 4 storage banks x {} tris/bank",
                tri32.len(),
                tris_per_bank
            )));
        }

        let Ok((device, queue)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("fymesher-bake-gpu"),
            required_features: req_features,
            required_limits: req_limits.clone(),
            ..Default::default()
        })) else {
            return Ok(None);
        };
        let err_slot: std::sync::Arc<std::sync::Mutex<Option<String>>> = Default::default();
        {
            let slot = err_slot.clone();
            device.on_uncaptured_error(std::sync::Arc::new(move |e: wgpu::Error| {
                let mut g = slot.lock().unwrap_or_else(|p| p.into_inner());
                if g.is_none() {
                    *g = Some(e.to_string());
                }
            }));
        }

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bake_gpu.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("bake_gpu.wgsl").into()),
        });

        let ro_storage = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bake_gpu_bgl"),
            entries: &[
                ro_storage(0),
                ro_storage(1),
                ro_storage(2),
                ro_storage(3),
                ro_storage(4),
                ro_storage(5),
                ro_storage(6),
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bake_gpu_pipe_layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let corr_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("trace_correspondence"),
            layout: Some(&pipe_layout),
            module: &shader,
            entry_point: Some("trace_correspondence"),
            compilation_options: Default::default(),
            cache: None,
        });
        let hemi_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("trace_hemisphere"),
            layout: Some(&pipe_layout),
            module: &shader,
            entry_point: Some("trace_hemisphere"),
            compilation_options: Default::default(),
            cache: None,
        });

        let npb = nodes_per_bank as usize;
        let b_nodes0 = {
            let e0 = npb.min(nodes.len());
            upload_storage_chunked(&device, &queue, "bvh_nodes0", bytemuck::cast_slice(&nodes[..e0]))?
        };
        let b_nodes1 = {
            let s1 = npb.min(nodes.len());
            let e1 = (2 * npb).min(nodes.len());
            upload_storage_chunked(&device, &queue, "bvh_nodes1", bytemuck::cast_slice(&nodes[s1..e1]))?
        };
        drop(nodes);

        let tpb = tris_per_bank as usize;
        let b_tris0 = {
            let e0 = tpb.min(tri32.len());
            upload_storage_chunked(&device, &queue, "bvh_tris0", bytemuck::cast_slice(&tri32[..e0]))?
        };
        let b_tris1 = {
            let s1 = tpb.min(tri32.len());
            let e1 = (2 * tpb).min(tri32.len());
            upload_storage_chunked(&device, &queue, "bvh_tris1", bytemuck::cast_slice(&tri32[s1..e1]))?
        };
        let b_tris2 = {
            let s2 = (2 * tpb).min(tri32.len());
            let e2 = (3 * tpb).min(tri32.len());
            upload_storage_chunked(&device, &queue, "bvh_tris2", bytemuck::cast_slice(&tri32[s2..e2]))?
        };
        let b_tris3 = {
            let s3 = (3 * tpb).min(tri32.len());
            let e3 = (4 * tpb).min(tri32.len());
            upload_storage_chunked(&device, &queue, "bvh_tris3", bytemuck::cast_slice(&tri32[s3..e3]))?
        };

        let b_params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bake_gpu_params"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Dynamically size query batches to adapter's `max_storage_buffer_binding_size` (64 B/query, 32 B/result)
        let max_queries_per_batch = (max_bind / 64).clamp(1024, 262_144);
        let max_wg_dim = req_limits.max_compute_workgroups_per_dimension.min(32_768);

        let summary = GpuAdapterSummary {
            name: a_info.name,
            backend: format!("{:?}", a_info.backend),
            device_type: format!("{:?}", a_info.device_type),
            driver: if a_info.driver_info.is_empty() {
                a_info.driver
            } else {
                format!("{} ({})", a_info.driver, a_info.driver_info)
            },
            max_storage_binding_bytes: req_limits.max_storage_buffer_binding_size,
            tris_per_bank,
            max_queries_per_batch,
        };

        device.poll(wgpu::PollType::wait_indefinitely()).map_err(gpu_err)?;
        if let Some(e) = err_slot.lock().unwrap_or_else(|p| p.into_inner()).clone() {
            return Err(gpu_err(format!("device error during BVH upload: {e}")));
        }
        let fail_after_batches = std::env::var("FYMESHER_GPU_FAIL_AFTER_BATCHES")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok());

        Ok(Some(Self {
            err_slot,
            fail_after_batches,
            batches_run: std::sync::atomic::AtomicUsize::new(0),
            info: summary,
            device,
            queue,
            bgl,
            corr_pipeline,
            hemi_pipeline,
            b_nodes: [b_nodes0, b_nodes1],
            b_tris: [b_tris0, b_tris1, b_tris2, b_tris3],
            b_params,
            nodes_per_bank,
            tris_per_bank,
            max_wg_dim,
        }))
    }

    fn run_batch(
        &self,
        pipeline: &wgpu::ComputePipeline,
        query_f32: &[f32],
        out_u32_per_item: usize,
        n_items: u32,
        n_rays: u32,
        seed32: u32,
    ) -> Result<Vec<u32>> {
        if n_items == 0 {
            return Ok(Vec::new());
        }
        let done = self.batches_run.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if self.fail_after_batches.is_some_and(|n| done >= n) {
            return Err(gpu_err("device lost (simulated by FYMESHER_GPU_FAIL_AFTER_BATCHES); no map was written"));
        }
        let q_bytes: &[u8] = bytemuck::cast_slice(query_f32);
        let b_queries = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bake_queries"),
            size: q_bytes.len().max(64) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&b_queries, 0, q_bytes);

        let out_bytes = (n_items as usize * out_u32_per_item * 4).max(64) as u64;
        let b_results = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bake_results"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let b_readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bake_readback"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let wgs = n_items.div_ceil(WG_SIZE);
        let wg_x = wgs.min(self.max_wg_dim);
        let wg_y = wgs.div_ceil(wg_x);
        let grid_dim = (n_rays as f64).sqrt().floor() as u32;
        let prm_words: [u32; 8] = [
            n_items,
            wg_x * WG_SIZE,
            self.tris_per_bank,
            n_rays,
            seed32,
            grid_dim,
            self.nodes_per_bank,
            0,
        ];
        self.queue
            .write_buffer(&self.b_params, 0, bytemuck::cast_slice(&prm_words));

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bake_batch_bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.b_nodes[0].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.b_nodes[1].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.b_tris[0].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.b_tris[1].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: self.b_tris[2].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: self.b_tris[3].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: b_queries.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: b_results.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: self.b_params.as_entire_binding() },
            ],
        });

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("bake_batch_enc") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("bake_batch_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        enc.copy_buffer_to_buffer(&b_results, 0, &b_readback, 0, out_bytes);
        self.queue.submit([enc.finish()]);

        let (tx, rx) = std::sync::mpsc::channel();
        b_readback.map_async(wgpu::MapMode::Read, .., move |res| {
            let _ = tx.send(res);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(gpu_err)?;
        rx.recv().map_err(gpu_err)?.map_err(gpu_err)?;
        let words: Vec<u32> = {
            let view = b_readback.get_mapped_range(..).map_err(gpu_err)?;
            bytemuck::cast_slice::<u8, u32>(&view)[..(n_items as usize * out_u32_per_item)].to_vec()
        };
        b_readback.unmap();
        if let Some(e) = self.err_slot.lock().unwrap_or_else(|p| p.into_inner()).clone() {
            return Err(gpu_err(format!("device error: {e}; no map was written")));
        }
        Ok(words)
    }

    /// Trace correspondence queries on GPU + exact `O(1)` single-triangle `f64` refinement (and CPU `f64` re-trace on
    /// `status == 2` ambiguous edge strip rays or `--match-by-name` multi-part filtering).
    pub fn trace_correspondence_tile(
        &self,
        high: &HighScene,
        queries: &[CorrespondenceQuery],
        backface_cos: f64,
        closest_fallback: bool,
        max_fallback_dist: f64,
    ) -> Result<Vec<Option<CorrespondenceHit>>> {
        if queries.is_empty() {
            return Ok(Vec::new());
        }
        // Part-filtered multi-part queries fall back to exact per-part CPU filter
        if !high.face_part.is_empty() && queries.iter().any(|q| q.part_id != u32::MAX) {
            return Ok(queries
                .par_iter()
                .map(|q| trace_one_correspondence_cpu(high, q, backface_cos, closest_fallback, max_fallback_dist))
                .collect());
        }

        let max_batch = self.info.max_queries_per_batch;
        let mut raw_results: Vec<u32> = Vec::with_capacity(queries.len() * 4);
        let mut q_buf: Vec<f32> = Vec::with_capacity(queries.len().min(max_batch) * 16);

        for chunk in queries.chunks(max_batch) {
            crate::progress::checkpoint();
            q_buf.clear();
            for q in chunk {
                let safe_inv = |v: f64| -> f32 {
                    let vf = v as f32;
                    if vf.abs() < 1e-20 {
                        if vf >= 0.0 { 1.0e20 } else { -1.0e20 }
                    } else {
                        1.0 / vf
                    }
                };
                let inv = [
                    safe_inv(q.ray_dir[0]),
                    safe_inv(q.ray_dir[1]),
                    safe_inv(q.ray_dir[2]),
                ];
                q_buf.extend_from_slice(&[
                    q.ray_origin[0] as f32,
                    q.ray_origin[1] as f32,
                    q.ray_origin[2] as f32,
                    q.t_max as f32,
                    q.ray_dir[0] as f32,
                    q.ray_dir[1] as f32,
                    q.ray_dir[2] as f32,
                    super::kernels_cpu::facing_cos(backface_cos) as f32,
                    inv[0],
                    inv[1],
                    inv[2],
                    0.0,
                    q.n_shade[0] as f32,
                    q.n_shade[1] as f32,
                    q.n_shade[2] as f32,
                    0.0,
                ]);
            }
            let words = self.run_batch(&self.corr_pipeline, &q_buf, 4, chunk.len() as u32, 0, 0)?;
            raw_results.extend_from_slice(&words);
        }

        let n_slots = high.bvh.len();
        let resolved: Vec<Option<CorrespondenceHit>> = queries
            .par_iter()
            .enumerate()
            .map(|(i, q)| {
                let status = raw_results[4 * i];
                let best_slot = raw_results[4 * i + 1] as usize;
                match status {
                    1 if best_slot < n_slots => {
                        let prim = high.bvh.slot_prim_id(best_slot);
                        if let Prim::Tri(a, b, c) = high.bvh.prim(prim) {
                            if let Some((th, bary)) = exact_ray_tri_f64(q.ray_origin, q.ray_dir, a, b, c, q.t_max) {
                                return Some(CorrespondenceHit {
                                    prim,
                                    bary,
                                    point: add(q.ray_origin, scale(q.ray_dir, th)),
                                    fallback: false,
                                });
                            }
                        }
                        trace_one_correspondence_cpu(high, q, backface_cos, closest_fallback, max_fallback_dist)
                    }
                    0 => {
                        if closest_fallback || backface_cos < 0.0 {
                            // A clean facing miss may still have a fallback or a permitted sheet back.
                            trace_one_correspondence_cpu(high, q, backface_cos, closest_fallback, max_fallback_dist)
                        } else {
                            None
                        }
                    }
                    _ => trace_one_correspondence_cpu(high, q, backface_cos, closest_fallback, max_fallback_dist),
                }
            })
            .collect();
        Ok(resolved)
    }

    /// Trace hemisphere rays (`ao`, `bent_normal`, `thickness`) on GPU for all hit subsamples of a tile.
    #[allow(clippy::too_many_arguments)]
    pub fn trace_hemisphere_tile(
        &self,
        high: &HighScene,
        samples: &[RasterSample],
        hits: &[Option<CorrespondenceHit>],
        seed: u64,
        n_rays: u32,
        need_ao_or_bent: bool,
        need_thickness: bool,
        ao_dist: f64,
        thickness_dist: f64,
    ) -> Result<Vec<Option<HemisphereEval>>> {
        let mut active_indices: Vec<usize> = Vec::with_capacity(samples.len());
        for (i, h) in hits.iter().enumerate() {
            if h.is_some() {
                active_indices.push(i);
            }
        }
        if active_indices.is_empty() {
            return Ok(vec![None; samples.len()]);
        }

        let eps = (1e-4 * high.bbox_diag).max(1e-8) as f32;
        let ao_f = ao_dist as f32;
        let th_f = thickness_dist as f32;
        let flags: u32 = u32::from(need_ao_or_bent) | (u32::from(need_thickness) << 1);
        let seed32 = (seed as u32) ^ ((seed >> 32) as u32);

        // Precompute `(geom_normal, world_normal)` in parallel on CPU (`O(1)` per hit)
        let normals: Vec<(V3, V3)> = active_indices
            .par_iter()
            .map(|&si| {
                let ch = hits[si].as_ref().unwrap();
                let hs = high.evaluate(ch.prim, ch.bary);
                (hs.geom_normal, hs.world_normal)
            })
            .collect();

        let max_batch = self.info.max_queries_per_batch;
        let mut out_evals = vec![None; samples.len()];
        let mut q_buf: Vec<f32> = Vec::with_capacity(active_indices.len().min(max_batch) * 16);

        for (chunk_start, idx_chunk) in active_indices.chunks(max_batch).enumerate() {
            crate::progress::checkpoint();
            let base_n = chunk_start * max_batch;
            q_buf.clear();
            for (local, &si) in idx_chunk.iter().enumerate() {
                let ch = hits[si].as_ref().unwrap();
                let s = &samples[si];
                let (gn, wn) = normals[base_n + local];
                q_buf.extend_from_slice(&[
                    ch.point[0] as f32,
                    ch.point[1] as f32,
                    ch.point[2] as f32,
                    eps,
                    gn[0] as f32,
                    gn[1] as f32,
                    gn[2] as f32,
                    ao_f,
                    wn[0] as f32,
                    wn[1] as f32,
                    wn[2] as f32,
                    th_f,
                    f32::from_bits(s.gx),
                    f32::from_bits(s.gy),
                    f32::from_bits(s.sub_idx as u32),
                    f32::from_bits(flags),
                ]);
            }
            let words = self.run_batch(
                &self.hemi_pipeline,
                &q_buf,
                8,
                idx_chunk.len() as u32,
                n_rays,
                seed32,
            )?;
            for (local, &si) in idx_chunk.iter().enumerate() {
                let b = local * 8;
                let ao = f32::from_bits(words[b]).clamp(0.0, 1.0);
                let bx = f32::from_bits(words[b + 1]) as f64;
                let by = f32::from_bits(words[b + 2]) as f64;
                let bz = f32::from_bits(words[b + 3]) as f64;
                let bent_raw = [bx, by, bz];
                let bl = norm(bent_raw);
                let bent_world = if bl > 1e-12 {
                    scale(bent_raw, 1.0 / bl)
                } else {
                    normals[base_n + local].1
                };
                let thickness = f32::from_bits(words[b + 4]).clamp(0.0, 1.0);
                out_evals[si] = Some(HemisphereEval { ao, bent_world, thickness });
            }
        }
        Ok(out_evals)
    }
}

#[inline]
fn exact_ray_tri_f64(o: V3, d: V3, a: V3, b: V3, c: V3, tmax: f64) -> Option<(f64, [f64; 3])> {
    let e1 = sub(b, a);
    let e2 = sub(c, a);
    let p = cross(d, e2);
    let det = dot(e1, p);
    if det.abs() <= 1e-300 || !det.is_finite() {
        return None;
    }
    let inv = 1.0 / det;
    let s = sub(o, a);
    let u = dot(s, p) * inv;
    if !(-1e-9..=1.0 + 1e-9).contains(&u) {
        return None;
    }
    let q = cross(s, e1);
    let v = dot(d, q) * inv;
    if v < -1e-9 || u + v > 1.0 + 1e-9 {
        return None;
    }
    let t = dot(e2, q) * inv;
    if !(t > 0.0 && t <= tmax * 1.0001 + 1e-7) {
        return None;
    }
    let u_c = u.clamp(0.0, 1.0);
    let v_c = v.clamp(0.0, 1.0);
    let sum = u_c + v_c;
    let (u_f, v_f) = if sum > 1.0 { (u_c / sum, v_c / sum) } else { (u_c, v_c) };
    Some((t, [(1.0 - u_f - v_f).max(0.0), u_f, v_f]))
}

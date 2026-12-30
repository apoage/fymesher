//! FYM-P1: the CLI side of the progress + cancel protocol (fymesher_core::progress): the `--progress` sink, the
//! SIGINT / SIGTERM handler, the outputs a cancelled run removes, and the stage plan of each subcommand.

use fymesher_core::progress;
use std::ffi::OsString;
use std::io::Write;
use std::path::PathBuf;

/// Flags whose value is an output path (file or directory). Only paths that do not exist yet are registered, so an
/// input given with one of these flags (guide-check `--report`) is never removed.
const OUTPUT_FLAGS: &[&str] = &["-o", "--output", "--out", "--dump", "--report", "--scores", "--glb"];
/// FYM-I14: output flags of one subcommand only (`--json` is a boolean on `recipes` / `modules` / `bench-score`).
fn output_flags_of(cmd: &str) -> &'static [&'static str] {
    match cmd {
        "diagnose" => &["--json", "--mark"],
        _ => &[],
    }
}

/// Stage plan per subcommand: (stage, weight = measured share of the run time on the 346k / 1.09M-face inputs of
/// docs/research/PROGRESS_P1.md, out/progress_v01/m1; `field` and the fallback are estimates). Core stages with these names move the stage index; other names are sub-stages.
pub fn plan_for(cmd: &str) -> Vec<(&'static str, f64)> {
    match cmd {
        "decimate" => vec![("load", 0.24), ("decimate", 0.74), ("write", 0.02)],
        // FYM-I14 / FYM-P5v: `<cmd>.prepass` when the pre-pass runs (the plan only gains `"prepass"` when it runs, so a
        // run without it streams the exact P1 plan) and `diagnose` (one stage of 15 ticks)
        "decimate.prepass" => vec![("load", 0.24), ("prepass", 0.20), ("decimate", 0.54), ("write", 0.02)],
        "quad.prepass" => vec![("load", 0.02), ("prepass", 0.08), ("decimate", 0.08), ("features", 0.04), ("field", 0.02),
                               ("integer", 0.36), ("extract", 0.05), ("lod_reduce", 0.34), ("write", 0.01)],
        "clean.prepass" => vec![("load", 0.06), ("prepass", 0.20), ("clean", 0.72), ("write", 0.02)],
        "voxel.prepass" => vec![("load", 0.09), ("prepass", 0.20), ("voxelize", 0.51), ("decimate", 0.19), ("write", 0.01)],
        "visibility.prepass" => vec![("load", 0.25), ("prepass", 0.25), ("compute", 0.50)],
        "diagnose" => vec![("load", 0.30), ("diagnose", 0.66), ("write", 0.04)],
        "remesh" => vec![("load", 0.05), ("decimate", 0.02), ("features", 0.07), ("remesh", 0.84), ("write", 0.02)],
        "quad" => vec![("load", 0.02), ("decimate", 0.12), ("features", 0.05), ("field", 0.02), ("integer", 0.38),
                       ("extract", 0.05), ("lod_reduce", 0.35), ("write", 0.01)],
        "field" => vec![("load", 0.10), ("decimate", 0.25), ("features", 0.15), ("field", 0.45), ("write", 0.05)],
        "clean" => vec![("load", 0.06), ("clean", 0.92), ("write", 0.02)],
        "voxel" => vec![("load", 0.09), ("voxelize", 0.69), ("decimate", 0.21), ("write", 0.01)],
        "uv" => vec![("load", 0.04), ("uv.charts", 0.08), ("uv.param", 0.60), ("uv.pack", 0.27), ("write", 0.01)],
        "bake" => vec![("load", 0.08), ("bake.bvh", 0.12), ("bake.cage", 0.05), ("bake.tiles", 0.70), ("bake.write", 0.05)],
        // `run` replaces this with its step list once the recipe is parsed (router::exec)
        "run" => vec![("load", 0.10)],
        _ => vec![("load", 0.30), ("compute", 0.70)],
    }
}

#[cfg(unix)]
mod sig {
    extern "C" {
        fn signal(signum: i32, handler: usize) -> usize;
    }
    const SIG_DFL: usize = 0;
    const SIG_IGN: usize = 1;
    const SIGCHLD: i32 = if cfg!(any(target_os = "linux", target_os = "android")) { 17 } else { 20 };
    extern "C" fn on_signal(_: i32) {
        fymesher_core::progress::request_cancel();
    }
    /// SIGINT and SIGTERM request a cancel; a signal the parent set to ignore (a background job's SIGINT) stays ignored.
    /// SIGPIPE stays ignored so an early-closing `--progress fd:N` reader produces `EPIPE`, never killing the run.
    /// SIGCHLD goes back to its default: ignored by the parent, the kernel reaps a solver child and its exit code is lost.
    pub fn install() {
        // SAFETY: signal(2) with the constant dispositions SIG_IGN / SIG_DFL
        unsafe {
            signal(13, SIG_IGN);
            signal(SIGCHLD, SIG_DFL);
        }
        for s in [2, 15] {
            // SAFETY: signal(2) with a handler that only stores atomics
            unsafe {
                let old = signal(s, on_signal as extern "C" fn(i32) as usize);
                if old == SIG_IGN {
                    signal(s, SIG_IGN);
                }
            }
        }
    }
}
#[cfg(not(unix))]
mod sig {
    pub fn install() {}
}

fn open_sink(t: &str) -> Result<Box<dyn Write + Send>, String> {
    if t == "stderr" {
        return Ok(Box::new(std::io::stderr()));
    }
    if t == "stdout" || t == "-" {
        return Err(format!("--progress {t}: stdout carries the JSON result; use stderr, fd:N or a file path"));
    }
    let fd = t.strip_prefix("fd:").unwrap_or(t);
    if !fd.is_empty() && fd.chars().all(|c| c.is_ascii_digit()) {
        #[cfg(unix)]
        {
            use std::os::unix::io::FromRawFd;
            let n: i32 = fd.parse().map_err(|_| format!("--progress {t}: not a file descriptor"))?;
            if n < 2 {
                return Err(format!("--progress {t}: fd 0 / 1 are stdin / stdout; use stderr, fd:N (N >= 3) or a file path"));
            }
            // SAFETY: the caller passed this descriptor open for writing (checked with fstat below); it is owned by the
            // sink for the rest of the process
            let f = unsafe { std::fs::File::from_raw_fd(n) };
            if f.metadata().is_err() {
                std::mem::forget(f);
                return Err(format!("--progress {t}: file descriptor {n} is not open"));
            }
            return Ok(Box::new(f));
        }
        #[cfg(not(unix))]
        return Err(format!("--progress {t}: file descriptors are supported on unix only"));
    }
    // `append:PATH`: several runs (a wrapper script's CLI calls) share one stream; one write per event line
    if let Some(a) = t.strip_prefix("append:") {
        let p = PathBuf::from(a);
        return std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&p)
            .map(|f| Box::new(f) as Box<dyn Write + Send>)
            .map_err(|e| format!("--progress: cannot write '{}': {e}", p.display()));
    }
    let p = PathBuf::from(t);
    std::fs::File::create(&p)
        .map(|f| Box::new(f) as Box<dyn Write + Send>)
        .map_err(|e| format!("--progress: cannot write '{}': {e}", p.display()))
}

/// Install the signal handler and the watchdog; with a target (`--progress` or env FYMESHER_PROGRESS) the sink and
/// the stage plan; register the output paths of `argv` that do not exist yet.
pub fn setup(flag: Option<&str>, cmd: &str, argv: &[OsString]) -> Result<(), String> {
    progress::capture_cwd();
    let env = std::env::var("FYMESHER_PROGRESS").ok().filter(|s| !s.is_empty());
    let target = flag.map(str::to_string).or(env);
    let sink = target.as_deref().map(open_sink).transpose()?;
    sig::install();
    progress::start_ticker();
    register_outputs(argv, cmd);
    if let Some(s) = sink {
        progress::init(s, cmd);
        progress::plan(&plan_for(cmd));
        progress::stage("load");
    }
    Ok(())
}

fn register_outputs(argv: &[OsString], cmd: &str) {
    let extra = output_flags_of(cmd);
    let is_out = |f: &str| OUTPUT_FLAGS.contains(&f) || extra.contains(&f);
    let mut it = argv.iter().skip(1);
    while let Some(a) = it.next() {
        let Some(s) = a.to_str() else { continue };
        if s == "--" {
            break;
        }
        if s == "--progress" {
            let _ = it.next();
            continue;
        }
        let val: Option<OsString> = if is_out(s) {
            it.next().cloned()
        } else {
            s.split_once('=').filter(|(f, _)| is_out(f)).map(|(_, v)| OsString::from(v))
        };
        if let Some(v) = val {
            let p = PathBuf::from(v);
            if !p.as_os_str().is_empty() && std::fs::symlink_metadata(&p).is_err() {
                progress::register_output(p);
            }
        }
    }
}

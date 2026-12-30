//! FYM-P1: progress events and cooperative cancel.
//!
//! One process-wide sink (the CLI's `--progress <fd|path|stderr>`) receives newline-delimited JSON events, flushed
//! (schema: docs/API.md "FYM-P1 additions", docs/schemas/progress_event.schema.json). The long loops of the core call
//! [`tick`] (done / total of the current stage) or [`working`] (fraction unknown, e.g. an external solver) and
//! [`stage`] at a stage boundary. Disabled (the default) a tick is two relaxed atomic loads: no lock, no clock.
//!
//! Rate limit: [`emit`] is the ONE place events are written; at most one event per [`MIN_GAP`] (10 per second).
//! Droppable events (start / stage_done / progress / heartbeat) inside the gap are dropped (the next event carries
//! the current stage); the terminal event (`done` / `error`) waits for its slot and is always written last.
//! A ticker thread writes a `progress` event when the state changed and a `heartbeat` when nothing was written
//! for 1 s, so a UI never sees a silence longer than ~1 s.
//!
//! Cancel ("the published method": POSIX cooperative cancellation; the signal handler only sets an atomic flag,
//! the work stops at its next checkpoint, as in Blender's `wm_jobs` stop flag): [`request_cancel`] sets the flag;
//! the next [`checkpoint`] / [`tick`] runs [`cancel_now`]: registered child processes are killed (whole process
//! group), registered temp dirs and new outputs are removed, `{"event":"error","reason":"cancelled"}` is written and
//! the process exits with [`EXIT_CANCELLED`]. A loop without a checkpoint is covered by the ticker thread
//! (watchdog) [`WATCHDOG_GRACE`] after the request; the error event names which path stopped the run (`via`).

use serde_json::{json, Value};
use std::collections::VecDeque;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, Once, OnceLock};
use std::time::{Duration, Instant};

/// Minimum gap between two events (=> at most 10 events per second).
pub const MIN_GAP: Duration = Duration::from_millis(101);
/// A heartbeat is written when nothing was written for this long.
pub const HEARTBEAT: Duration = Duration::from_millis(1000);
/// Ticker period.
pub const TICK: Duration = Duration::from_millis(50);
/// The watchdog stops a run that did not reach a checkpoint this long after the cancel request.
pub const WATCHDOG_GRACE: Duration = Duration::from_millis(500);
/// Exit code of a cancelled run (128 + SIGINT, the shell convention).
pub const EXIT_CANCELLED: i32 = 130;

static ENABLED: AtomicBool = AtomicBool::new(false);
static CANCEL: AtomicBool = AtomicBool::new(false);
static CANCEL_AT_MS: AtomicU64 = AtomicU64::new(0);
static DONE: AtomicU64 = AtomicU64::new(0);
/// 0 = fraction unknown (`fraction: null`).
static TOTAL: AtomicU64 = AtomicU64::new(0);
/// > 0 while an outer loop reports for its inner loops ([`nest`]): inner ticks / stages are muted.
static NEST: AtomicU64 = AtomicU64::new(0);
/// FYM-I14 (debug builds only, tests): env `FYMESHER_DEBUG_TEST_CANCEL_AT_STAGE=<stage>` requests a cancel at the
/// first [`tick`] / [`tick_outer`] made while `<stage>` is the current (unmuted) stage, so a test can prove that a
/// stage ticks (and so checkpoints) inside its own loop: a stage without ticks never fires and the run ends with 0.
#[cfg(debug_assertions)]
static ARMED: AtomicBool = AtomicBool::new(false);
#[cfg(debug_assertions)]
fn debug_cancel_stage() -> Option<&'static str> {
    static S: OnceLock<Option<String>> = OnceLock::new();
    S.get_or_init(|| std::env::var("FYMESHER_DEBUG_TEST_CANCEL_AT_STAGE").ok().filter(|s| !s.is_empty())).as_deref()
}
#[cfg(debug_assertions)]
#[inline]
fn debug_fire() {
    if ARMED.swap(false, Relaxed) {
        request_cancel();
    }
}

const MAX_QUEUED_EVENTS: usize = 64;
const TERMINAL_FLUSH_TIMEOUT: Duration = Duration::from_millis(250);

struct WriterState {
    queue: VecDeque<Vec<u8>>,
    in_flight: bool,
    broken: bool,
    closed: bool,
}

/// Bounded asynchronous writer so a slow / non-reading pipe consumer or `EPIPE` can never stall or kill the mesher.
struct AsyncWriter {
    shared: Arc<(Mutex<WriterState>, Condvar)>,
}

impl AsyncWriter {
    fn new(mut inner: Box<dyn Write + Send>) -> Self {
        let shared = Arc::new((
            Mutex::new(WriterState {
                queue: VecDeque::with_capacity(MAX_QUEUED_EVENTS),
                in_flight: false,
                broken: false,
                closed: false,
            }),
            Condvar::new(),
        ));
        let bg = Arc::clone(&shared);
        let _ = std::thread::Builder::new().name("fymesher-progress-io".into()).spawn(move || loop {
            let buf = {
                let (m, cv) = &*bg;
                let mut st = lock(m);
                while st.queue.is_empty() && !st.closed && !st.broken {
                    st = cv.wait(st).unwrap_or_else(|e| e.into_inner());
                }
                if st.broken || (st.queue.is_empty() && st.closed) {
                    st.queue.clear();
                    cv.notify_all();
                    return;
                }
                let Some(b) = st.queue.pop_front() else { continue };
                st.in_flight = true;
                b
            };
            let res = inner.write_all(&buf).and_then(|()| inner.flush());
            let (m, cv) = &*bg;
            let mut st = lock(m);
            st.in_flight = false;
            if res.is_err() {
                // EPIPE (BrokenPipe) or unwritable progress sink: stop writing quietly, never abort the run.
                st.broken = true;
                st.queue.clear();
            }
            cv.notify_all();
            if st.broken {
                return;
            }
        });
        Self { shared }
    }

    fn send(&self, line: Vec<u8>, force: bool) {
        let (m, cv) = &*self.shared;
        let mut st = lock(m);
        if st.broken {
            return;
        }
        if !force && st.queue.len() >= MAX_QUEUED_EVENTS {
            st.queue.pop_front();
        }
        st.queue.push_back(line);
        cv.notify_all();
        if force {
            let deadline = Instant::now() + TERMINAL_FLUSH_TIMEOUT;
            while !st.broken && (!st.queue.is_empty() || st.in_flight) {
                let now = Instant::now();
                if now >= deadline {
                    break;
                }
                let (g, _) = cv.wait_timeout(st, deadline - now).unwrap_or_else(|e| e.into_inner());
                st = g;
            }
        }
    }
}

impl Drop for AsyncWriter {
    fn drop(&mut self) {
        let (m, cv) = &*self.shared;
        lock(m).closed = true;
        cv.notify_all();
    }
}

struct Sink {
    out: AsyncWriter,
    cmd: String,
    t0: Instant,
    /// (name, weight) of the top-level stages; `stage_index` / `stage_count` / `overall` refer to it
    plan: Vec<(String, f64)>,
    idx: usize,
    entered: bool,
    /// the reported stage name (a plan entry or a core sub-stage of it)
    name: String,
    detail: serde_json::Map<String, Value>,
    /// [`overall_unknown`]: the current plan stage cannot tell its share done
    blind: bool,
    last_emit: Option<Instant>,
    /// state of the last written event: (idx, name, done, total)
    last_state: (usize, String, u64, u64),
    max_overall: f64,
    finished: bool,
    events: u64,
}

static SINK: Mutex<Option<Sink>> = Mutex::new(None);
static TICKER: Once = Once::new();
static INITIAL_CWD: OnceLock<Option<PathBuf>> = OnceLock::new();

struct Cleanup {
    /// Set by [`kill_children`]: the cancel pass is over, a child registered from now on is killed at once.
    children_killed: bool,
    /// Set by [`seal_paths`]: the cancel took its snapshot of the paths below, a later registration cleans up itself.
    paths_sealed: bool,
    children: Vec<u32>,
    temps: Vec<PathBuf>,
    outputs: Vec<PathBuf>,
    dirs: Vec<PathBuf>,
}
impl Cleanup {
    const fn new() -> Self {
        Self {
            children_killed: false,
            paths_sealed: false,
            children: Vec::new(),
            temps: Vec::new(),
            outputs: Vec::new(),
            dirs: Vec::new(),
        }
    }
}
/// The three kinds of path a cancel removes, each with its own policy.
#[derive(Clone, Copy)]
enum Kind {
    /// Removed recursively ([`remove_temp_path`]).
    Temp,
    /// A file, or an empty directory ([`remove_output_path`]).
    Output,
    /// Only when empty.
    Dir,
}
static CLEANUP: Mutex<Cleanup> = Mutex::new(Cleanup::new());
static CANCELLING: AtomicBool = AtomicBool::new(false);

/// Capture the initial working directory so relative paths registered for cancel cleanup survive an internal `chdir`.
pub fn capture_cwd() {
    let _ = INITIAL_CWD.get_or_init(|| std::env::current_dir().ok());
}

fn abspath(p: PathBuf) -> PathBuf {
    if p.is_absolute() || p.as_os_str().is_empty() {
        return p;
    }
    match INITIAL_CWD.get_or_init(|| std::env::current_dir().ok()) {
        Some(base) => base.join(p),
        None => p,
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// True when a sink is installed (`--progress` given).
#[inline]
pub fn enabled() -> bool {
    ENABLED.load(Relaxed)
}

/// Install the sink and start the ticker. `cmd` is the subcommand name.
pub fn init(out: Box<dyn Write + Send>, cmd: &str) {
    capture_cwd();
    *lock(&SINK) = Some(Sink {
        out: AsyncWriter::new(out),
        cmd: cmd.to_string(),
        t0: Instant::now(),
        plan: Vec::new(),
        idx: 0,
        entered: false,
        name: String::new(),
        detail: serde_json::Map::new(),
        blind: false,
        last_emit: None,
        last_state: (usize::MAX, String::new(), 0, 0),
        max_overall: 0.0,
        finished: false,
        events: 0,
    });
    ENABLED.store(true, Relaxed);
    start_ticker();
}

/// True when the active sink's stage name starts with `prefix` (used so sub-stages like `decimate.work` are preserved).
pub fn current_stage_starts_with(prefix: &str) -> bool {
    if !enabled() || NEST.load(Relaxed) > 0 {
        return false;
    }
    lock(&SINK).as_ref().is_some_and(|s| s.name.starts_with(prefix))
}

/// Set the top-level stage list: (name, weight); weights are the measured shares of the run time (any scale).
/// Replaces an earlier plan (a recipe sets its step list once it is parsed); the current position is kept by name.
pub fn plan(stages: &[(&str, f64)]) {
    if !enabled() {
        return;
    }
    let mut g = lock(&SINK);
    let Some(s) = g.as_mut() else { return };
    let cur = s.entered.then(|| s.plan.get(s.idx).map(|p| p.0.clone())).flatten();
    s.plan = stages.iter().map(|&(n, w)| (n.to_string(), w.max(0.0))).collect();
    s.idx = cur.and_then(|c| s.plan.iter().position(|p| p.0 == c)).unwrap_or(0);
    if s.idx == 0 && s.entered && s.plan.first().is_some_and(|p| p.0 != s.name) {
        s.entered = false;
    }
}

/// Enter a stage. A name in the plan at or after the current index moves `stage_index` there (the stages in
/// between count as done; the fraction resets to unknown until the next [`tick`]); any other name is a sub-stage of
/// the current plan stage (only `stage` changes, the fraction is kept until a sub-stage ticks).
pub fn stage(name: &str) {
    enter_stage(name, false);
}

/// Like [`stage`], but set [`overall_unknown`] before even the first event can be emitted.
pub fn stage_unknown(name: &str) {
    enter_stage(name, true);
}

fn enter_stage(name: &str, unknown: bool) {
    checkpoint();
    if !enabled() || NEST.load(Relaxed) > 0 {
        return;
    }
    let mut g = lock(&SINK);
    let Some(s) = g.as_mut() else { return };
    if s.finished {
        return;
    }
    #[cfg(debug_assertions)]
    ARMED.store(debug_cancel_stage() == Some(name), Relaxed);
    let from = if s.entered { s.idx } else { 0 };
    let hit = s.plan.iter().enumerate().skip(from).find(|(_, p)| p.0 == name).map(|(i, _)| i);
    match hit {
        Some(i) if !s.entered || i > s.idx => {
            if s.entered {
                let ev = s.event("stage_done", None);
                emit(s, ev, false);
            }
            s.idx = i;
            s.entered = true;
            s.blind = unknown;
            TOTAL.store(0, Relaxed);
            DONE.store(0, Relaxed);
            s.name = name.to_string();
            s.detail.clear();
            let ev = s.event("start", None);
            emit(s, ev, false);
        }
        _ => {
            if s.plan.is_empty() {
                // no plan: every stage name is appended (weight 1)
                if s.entered {
                    let ev = s.event("stage_done", None);
                    emit(s, ev, false);
                    s.idx += 1;
                }
                s.plan.push((name.to_string(), 1.0));
                s.blind = false;
                s.idx = s.plan.len() - 1;
                TOTAL.store(0, Relaxed);
                DONE.store(0, Relaxed);
            }
            s.entered = true;
            s.blind |= unknown;
            s.name = name.to_string();
            s.detail.clear();
            let ev = s.event("start", None);
            emit(s, ev, false);
        }
    }
}

/// The current plan stage does work of unknown length (clean: passes, seal, closing rounds). Until the next plan stage
/// `overall` stays at the stage's start (ticks still set `fraction`), `eta_s` is null and `detail.eta_unknown` is true.
pub fn overall_unknown() {
    if !enabled() || NEST.load(Relaxed) > 0 {
        return;
    }
    if let Some(s) = lock(&SINK).as_mut() {
        s.blind = true;
    }
}

/// Add a key to the `detail` object of the current stage (cleared at the next stage).
pub fn detail(key: &str, v: Value) {
    if !enabled() || NEST.load(Relaxed) > 0 {
        return;
    }
    if let Some(s) = lock(&SINK).as_mut() {
        s.detail.insert(key.to_string(), v);
    }
}

/// Progress of the current stage: `done` of `total` units (total 0 = unknown). Also a cancel checkpoint.
#[inline]
pub fn tick(done: usize, total: usize) {
    checkpoint();
    if ENABLED.load(Relaxed) && NEST.load(Relaxed) == 0 {
        DONE.store(done as u64, Relaxed);
        TOTAL.store(total as u64, Relaxed);
        #[cfg(debug_assertions)]
        debug_fire();
    }
}

/// [`tick`] of an outer loop inside a [`nest`] scope (its inner loops' ticks are muted).
pub fn tick_outer(done: usize, total: usize) {
    checkpoint();
    if ENABLED.load(Relaxed) {
        DONE.store(done as u64, Relaxed);
        TOTAL.store(total as u64, Relaxed);
        #[cfg(debug_assertions)]
        debug_fire();
    }
}

/// While the guard lives, [`tick`] / [`stage`] / [`detail`] only checkpoint: an outer loop (multipart's parallel
/// components) reports with [`tick_outer`].
pub struct NestGuard(());
impl Drop for NestGuard {
    fn drop(&mut self) {
        NEST.fetch_sub(1, Relaxed);
    }
}
/// True inside a [`nest`] scope (ticks and stages are muted).
pub fn muted() -> bool {
    NEST.load(Relaxed) > 0
}

/// Enter a nest scope.
pub fn nest() -> NestGuard {
    NEST.fetch_add(1, Relaxed);
    NestGuard(())
}

/// The current stage cannot report a fraction (an external solver): `fraction: null`, heartbeats every second.
pub fn working() {
    checkpoint();
    if ENABLED.load(Relaxed) && NEST.load(Relaxed) == 0 {
        TOTAL.store(0, Relaxed);
    }
}

/// Cancel checkpoint: when a cancel was requested, stop here ([`cancel_now`]).
#[inline]
pub fn checkpoint() {
    if CANCEL.load(Relaxed) {
        cancel_now("checkpoint");
    }
}

/// Async-signal-safe: only atomics. Called from the CLI's SIGINT / SIGTERM handler.
pub fn request_cancel() {
    if !CANCEL.swap(true, Relaxed) {
        CANCEL_AT_MS.store(now_ms(), Relaxed);
    }
}

/// True once a cancel was requested.
pub fn cancel_requested() -> bool {
    CANCEL.load(Relaxed)
}

fn now_ms() -> u64 {
    // monotonic enough for a 0.5 s grace; SystemTime is async-signal-safe via clock_gettime
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

/// A child process (killed with its process group on cancel) for as long as the guard lives.
pub struct ChildGuard(u32);
#[cfg(test)]
thread_local! {
    /// [`ChildGuard`] drops on this thread: each one unregisters its pid, whoever owns that pid by then.
    static CHILD_GUARD_DROPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
impl Drop for ChildGuard {
    fn drop(&mut self) {
        #[cfg(test)]
        CHILD_GUARD_DROPS.with(|n| n.set(n.get() + 1));
        lock(&CLEANUP).children.retain(|&p| p != self.0);
    }
}
/// Register a child process id; it must lead its own process group (`process_group(0)`) or be a plain child.
/// Call it right after the spawn, before the child is waited for: when a cancel already killed the registered
/// children, this one is killed here (on unix; elsewhere a cancel kills no children). Prefer [`spawn_guarded`]: a
/// process that exits between the spawn and this call leaves the child running.
pub fn guard_child(pid: u32) -> ChildGuard {
    register_child(&CLEANUP, pid, sys::kill_group);
    ChildGuard(pid)
}

fn register_child(m: &Mutex<Cleanup>, pid: u32, kill: impl FnOnce(u32)) {
    let mut c = lock(m);
    c.children.push(pid);
    if c.children_killed {
        kill(pid);
    }
}

/// The cancel pass over the registered children. The lock is held while signalling: a [`ChildGuard`] drop returns
/// either before the pass (pid not signalled) or after it, never between a snapshot and the signal.
fn kill_children(m: &Mutex<Cleanup>, kill: impl FnMut(u32)) {
    let mut c = lock(m);
    c.children_killed = true;
    c.children.iter().copied().for_each(kill);
}

/// A child process whose spawn and reap are both atomic with respect to the cancel pass (FYM-FIX71): made by
/// [`spawn_guarded`], reaped by [`GuardedChild::try_wait`]. [`guard_child`] alone cannot give this: a cancel can run
/// between the spawn and the registration, or between the reap and the guard's drop (the pid may be reused by then).
///
/// Dropping it unregisters the child and neither kills nor waits for it, like dropping a [`std::process::Child`].
pub struct GuardedChild {
    /// None once the child was reaped or its ownership became uncertain.
    registration: Option<ChildGuard>,
    /// A wait failed with an error other than `Interrupted`: the pid is not polled again.
    wait_failed: bool,
    child: std::process::Child,
}

impl GuardedChild {
    /// The process id; on unix also the id of the process group it leads.
    pub fn id(&self) -> u32 {
        self.child.id()
    }

    /// Non-blocking wait. A reaped child is unregistered under the same lock, so a cancel never signals its pid.
    /// After an error other than `Interrupted` (e.g. `ECHILD`: somebody else reaped it) the child is unregistered
    /// too: its pid may belong to another process, so every later call is an error and does not poll it again.
    /// After a successful reap later calls return the same status.
    pub fn try_wait(&mut self) -> std::io::Result<Option<std::process::ExitStatus>> {
        if self.wait_failed {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "an earlier wait for the child failed"));
        }
        let child = &mut self.child;
        if self.registration.is_none() {
            return child.try_wait(); // reaped: the status `Child` stored, no system call
        }
        let (polled, gone) = reap_registered(&CLEANUP, child.id(), || child.try_wait());
        if gone {
            self.wait_failed = polled.is_err();
            // already unregistered; a later drop could remove the registration of a new child with the same pid
            std::mem::forget(self.registration.take());
        }
        polled
    }

    /// Kill the child itself, not its group. An error, without a signal, once the child is no longer registered.
    pub fn kill(&mut self) -> std::io::Result<()> {
        if self.registration.is_none() {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "the child was already reaped"));
        }
        self.child.kill()
    }

    /// Unregister the child, still unreaped, and hand it over. This is the way to a blocking wait, which must not
    /// happen under the registry lock; a cancel no longer kills the child, so signal it first.
    pub fn release(self) -> std::process::Child {
        drop(self.registration);
        self.child
    }
}

/// Spawn `cmd` as the leader of its own process group (unix) and register it, in one step for the cancel pass: a
/// cancel either comes first, then nothing is started and this does not return (see [`guard_temp`]), or it kills the
/// child. Elsewhere than on unix a cancel kills no children.
///
/// The registry lock is held until the child has called `exec` (or failed to): registrations and a cancel in other
/// threads wait that long. A `pre_exec` hook of `cmd` must therefore not block and not call into this module (the
/// child would deadlock on its copy of the lock, and the run with it). Sleep between retries outside this call.
pub fn spawn_guarded(cmd: &mut std::process::Command) -> std::io::Result<GuardedChild> {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        cmd.process_group(0);
    }
    match spawn_registered(&CLEANUP, || cmd.spawn())? {
        Some(child) => Ok(GuardedChild { registration: Some(ChildGuard(child.id())), wait_failed: false, child }),
        None => wait_for_exit(),
    }
}

/// `spawn` and register under one lock. None, without calling `spawn`, when the cancel pass is already over.
fn spawn_registered(
    m: &Mutex<Cleanup>,
    spawn: impl FnOnce() -> std::io::Result<std::process::Child>,
) -> std::io::Result<Option<std::process::Child>> {
    let mut c = lock(m);
    if c.children_killed {
        return Ok(None);
    }
    c.children.reserve(1); // nothing may fail between the spawn and the push
    let child = spawn()?;
    c.children.push(child.id());
    Ok(Some(child))
}

/// `poll` (non-blocking) and, when the child is gone or no longer known to be ours, unregister it under one lock.
/// The flag tells whether it was unregistered.
fn reap_registered<T>(
    m: &Mutex<Cleanup>,
    pid: u32,
    poll: impl FnOnce() -> std::io::Result<Option<T>>,
) -> (std::io::Result<Option<T>>, bool) {
    let mut c = lock(m);
    let polled = poll();
    let gone = match &polled {
        Ok(status) => status.is_some(),
        Err(e) => e.kind() != std::io::ErrorKind::Interrupted,
    };
    if gone {
        c.children.retain(|&p| p != pid);
    }
    (polled, gone)
}

/// A temp file / dir (removed on cancel) for as long as the guard lives.
pub struct TempGuard(PathBuf);
impl Drop for TempGuard {
    fn drop(&mut self) {
        lock(&CLEANUP).temps.retain(|p| p != &self.0);
    }
}
/// Register a temp path (file or directory) the run removes itself on success. Like every path registration, it does
/// not return when a cancel is already removing the registered paths: `p` is removed here and the thread waits for
/// the exit.
pub fn guard_temp(p: PathBuf) -> TempGuard {
    let p = abspath(p);
    register_or_wait(Kind::Temp, p.clone());
    TempGuard(p)
}

/// Register an output file path that did not exist when the run started: removed on cancel. Call it before the file
/// is created: during a cancel it does not return (see [`guard_temp`]), so the file is never created.
pub fn register_output(p: PathBuf) {
    if p.as_os_str().is_empty() {
        return;
    }
    register_or_wait(Kind::Output, abspath(p));
}

/// Register a directory created by this run: removed on cancel via `remove_dir` (only when empty, never recursively).
/// During a cancel it does not return (see [`guard_temp`]).
pub fn register_created_dir(p: PathBuf) {
    if p.as_os_str().is_empty() {
        return;
    }
    register_or_wait(Kind::Dir, abspath(p));
}

fn register_or_wait(kind: Kind, p: PathBuf) {
    if register_path(&CLEANUP, kind, p) {
        wait_for_exit();
    }
}

/// Record `p`. True when the cancel already took its snapshot ([`seal_paths`]): `p` was then removed here, and the
/// caller must not go on. The lock is held during that removal so that [`cancel_now`] can wait for it.
fn register_path(m: &Mutex<Cleanup>, kind: Kind, p: PathBuf) -> bool {
    let mut c = lock(m);
    let list = match kind {
        Kind::Temp => &mut c.temps,
        Kind::Output => &mut c.outputs,
        Kind::Dir => &mut c.dirs,
    };
    if !list.contains(&p) {
        list.push(p.clone());
    }
    if !c.paths_sealed {
        return false;
    }
    match kind {
        Kind::Temp => remove_temp_path(&p),
        Kind::Output => remove_output_path(&p),
        Kind::Dir => {} // recorded above, so removed below
    }
    // `p` may be what kept the pass from removing a created parent directory
    remove_created_dirs(&c.dirs);
    true
}

/// The cancel's snapshot (temps, outputs, dirs). Every registration is either in it or sees `paths_sealed`.
fn seal_paths(m: &Mutex<Cleanup>) -> [Vec<PathBuf>; 3] {
    let mut c = lock(m);
    c.paths_sealed = true;
    [c.temps.clone(), c.outputs.clone(), c.dirs.clone()]
}

/// The cancel pass over a snapshot. Temps go first: a pending temp -> output rename has then either failed or made
/// an output that is removed next.
fn remove_paths([temps, outputs, dirs]: &[Vec<PathBuf>; 3]) {
    for p in temps {
        remove_temp_path(p);
    }
    for p in outputs.iter().rev() {
        remove_output_path(p);
    }
    remove_created_dirs(dirs);
}

fn remove_created_dirs(dirs: &[PathBuf]) {
    for d in dirs.iter().rev() {
        let _ = std::fs::remove_dir(d);
    }
}

/// Another thread is cleaning up and will exit the process.
fn wait_for_exit() -> ! {
    loop {
        std::thread::sleep(Duration::from_secs(1));
    }
}

/// `std::fs::create_dir_all` that records every directory component actually created by this process so a cancelled
/// run removes them (only if empty) without ever touching pre-existing files or sibling processes' files.
pub fn create_dir_all_tracked(p: &Path) -> std::io::Result<()> {
    if p.as_os_str().is_empty() || p.is_dir() {
        return Ok(());
    }
    let mut missing: Vec<PathBuf> = Vec::new();
    let mut cur = Some(p);
    while let Some(d) = cur {
        if d.as_os_str().is_empty() || std::fs::symlink_metadata(d).is_ok() {
            break;
        }
        missing.push(d.to_path_buf());
        cur = d.parent();
    }
    if missing.is_empty() {
        return std::fs::create_dir_all(p);
    }
    missing.reverse();
    for d in missing {
        match std::fs::create_dir(&d) {
            Ok(()) => register_created_dir(d),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && d.is_dir() => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(unix)]
mod sys {
    extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    pub fn kill_group(pid: u32) {
        let p = pid as i32;
        if p > 0 {
            // SAFETY: kill(2) with a pid we spawned; errors (already gone) are ignored
            unsafe {
                kill(-p, 9);
                kill(p, 9);
            }
        }
    }
}
#[cfg(not(unix))]
mod sys {
    pub fn kill_group(_pid: u32) {}
}

/// Stop the run now: kill children, remove temps and new outputs, write the `error` event, exit 130.
/// Called from a checkpoint (`via = "checkpoint"`) or the watchdog (`via = "watchdog"`); runs once.
pub fn cancel_now(via: &str) -> ! {
    if CANCELLING.swap(true, Relaxed) {
        wait_for_exit();
    }
    kill_children(&CLEANUP, sys::kill_group);
    remove_paths(&seal_paths(&CLEANUP));
    let latency = now_ms().saturating_sub(CANCEL_AT_MS.load(Relaxed));
    finish_with(EXIT_CANCELLED, Some(("cancelled", json!({"via": via, "latency_ms": latency}))));
    // a late registration removes its path under this lock: do not exit in the middle of it
    drop(lock(&CLEANUP));
    std::process::exit(EXIT_CANCELLED);
}

fn remove_temp_path(p: &Path) {
    match std::fs::symlink_metadata(p) {
        Ok(md) if md.is_dir() => {
            let _ = std::fs::remove_dir_all(p);
        }
        Ok(_) => {
            let _ = std::fs::remove_file(p);
        }
        Err(_) => {}
    }
}

fn remove_output_path(p: &Path) {
    match std::fs::symlink_metadata(p) {
        Ok(md) if md.is_dir() => {
            // Only remove an output directory if it is empty: never wipe files created before the run or by a sibling.
            let _ = std::fs::remove_dir(p);
        }
        Ok(_) => {
            let _ = std::fs::remove_file(p);
        }
        Err(_) => {}
    }
}

/// Write the terminal event: `done` (exit code 0 or the watertight-broken code) or `error` (with the reason).
pub fn finish(exit_code: i32, error: Option<&str>) {
    finish_with(exit_code, error.map(|r| (r, Value::Null)));
}

/// The panic hook's terminal event: never blocks (a panic may happen while the sink is locked; then nothing is
/// written and the reader sees the stream end without a terminal event plus the process exit code).
pub fn finish_from_panic(exit_code: i32, msg: &str) {
    if !enabled() {
        return;
    }
    let Ok(mut g) = SINK.try_lock() else { return };
    let Some(s) = g.as_mut() else { return };
    if s.finished {
        return;
    }
    let mut ev = s.event("error", None);
    ev["exit_code"] = json!(exit_code);
    ev["reason"] = json!(format!("internal error: {msg}"));
    emit(s, ev, true);
    s.finished = true;
}

fn finish_with(exit_code: i32, error: Option<(&str, Value)>) {
    if !enabled() {
        return;
    }
    let mut g = lock(&SINK);
    let Some(s) = g.as_mut() else { return };
    if s.finished {
        return;
    }
    let mut ev = match &error {
        None => {
            // a successful run is complete: the last stage is done
            let mut e = s.event("done", Some(1.0));
            e["fraction"] = json!(1.0);
            e["eta_s"] = json!(0.0);
            e
        }
        Some(_) => s.event("error", None),
    };
    ev["exit_code"] = json!(exit_code);
    if let Some((reason, extra)) = error {
        ev["reason"] = json!(reason);
        if let Value::Object(o) = extra {
            for (k, v) in o {
                ev[k] = v;
            }
        }
    }
    emit(s, ev, true);
    s.finished = true;
}

impl Sink {
    fn overall(&self, frac: Option<f64>) -> f64 {
        let tot: f64 = self.plan.iter().map(|p| p.1).sum();
        if tot <= 0.0 || self.plan.is_empty() {
            return 0.0;
        }
        let before: f64 = self.plan.iter().take(self.idx).map(|p| p.1).sum();
        let done = if self.entered && !self.blind { frac.unwrap_or(0.0) } else { 0.0 };
        let cur = self.plan.get(self.idx).map_or(0.0, |p| p.1) * done;
        ((before + cur) / tot).clamp(0.0, 1.0)
    }

    fn event(&mut self, kind: &str, overall: Option<f64>) -> Value {
        let (done, total) = (DONE.load(Relaxed), TOTAL.load(Relaxed));
        let frac = (total > 0).then(|| (done as f64 / total as f64).clamp(0.0, 1.0));
        let frac = if kind == "start" { if total > 0 { frac } else { None } } else { frac };
        let t = self.t0.elapsed().as_secs_f64();
        let blind = self.blind && overall.is_none(); // the terminal `done` passes its own 1.0
        let raw_overall = overall.unwrap_or_else(|| self.overall(frac));
        self.max_overall = self.max_overall.max(raw_overall);
        let overall = self.max_overall;
        let eta = (!blind && (0.01..1.0).contains(&overall)).then(|| t * (1.0 - overall) / overall);
        let mut detail = Value::Object(self.detail.clone());
        if blind {
            detail["eta_unknown"] = json!(true);
        }
        if total > 0 {
            detail["done"] = json!(done);
            detail["total"] = json!(total);
        }
        json!({
            "event": kind,
            "t": (t * 1000.0).round() / 1000.0,
            "cmd": self.cmd,
            "stage": self.name,
            "stage_index": self.idx,
            "stage_count": self.plan.len(),
            "fraction": frac,
            "overall": (overall * 10000.0).round() / 10000.0,
            "eta_s": eta.map(|e| (e * 10.0).round() / 10.0),
            "detail": detail,
        })
    }
}

/// THE rate limiter and writer: every event goes through here. A droppable event inside [`MIN_GAP`] of the last one
/// is dropped (returns false); a forced (terminal) one waits for its slot.
fn emit(s: &mut Sink, mut ev: Value, force: bool) -> bool {
    if s.finished {
        return false;
    }
    if let Some(last) = s.last_emit {
        let gap = last.elapsed();
        if gap < MIN_GAP {
            if !force {
                return false;
            }
            std::thread::sleep(MIN_GAP - gap);
        }
    }
    // the time of writing (a terminal event may have waited for its slot)
    ev["t"] = json!((s.t0.elapsed().as_secs_f64() * 1000.0).round() / 1000.0);
    let mut line = serde_json::to_string(&ev).unwrap_or_default();
    line.push('\n');
    // one write per event: lines of several processes appending to one file never interleave
    s.out.send(line.into_bytes(), force);
    s.last_emit = Some(Instant::now());
    s.last_state = (s.idx, s.name.clone(), DONE.load(Relaxed), TOTAL.load(Relaxed));
    s.events += 1;
    true
}

/// Start the ticker / watchdog thread (idempotent). The CLI starts it even without a sink so that a cancel request
/// in a loop without a checkpoint still stops the run.
pub fn start_ticker() {
    TICKER.call_once(|| {
        let _ = std::thread::Builder::new().name("fymesher-progress".into()).spawn(|| loop {
            std::thread::sleep(TICK);
            if CANCEL.load(Relaxed) && now_ms().saturating_sub(CANCEL_AT_MS.load(Relaxed)) >= WATCHDOG_GRACE.as_millis() as u64 {
                cancel_now("watchdog");
            }
            if !enabled() {
                continue;
            }
            let mut g = lock(&SINK);
            let Some(s) = g.as_mut() else { continue };
            if s.finished {
                return;
            }
            if !s.entered {
                continue;
            }
            let state = (s.idx, s.name.clone(), DONE.load(Relaxed), TOTAL.load(Relaxed));
            let since = s.last_emit.map_or(Duration::MAX, |l| l.elapsed());
            if state != s.last_state {
                let ev = s.event("progress", None);
                emit(s, ev, false);
            } else if since >= HEARTBEAT {
                let ev = s.event("heartbeat", None);
                emit(s, ev, false);
            }
        });
    });
}

/// Relative run-time weight of a recipe step by module family (the `run` stage plan): solvers and decimation are
/// heavy, metrics and IO light. Measured shares: docs/research/PROGRESS_P1.md.
pub fn module_weight(id: &str) -> f64 {
    let fam = id.split('.').next().unwrap_or(id);
    match fam {
        "quad" | "remesh" | "voxel" => 8.0,
        "decimate" | "clean" | "uv" | "field" | "bake" => 4.0,
        "skin" | "weld" | "visibility" | "cull" | "features" => 2.0,
        _ => 1.0,
    }
}

/// Events written so far (tests).
pub fn events_written() -> u64 {
    lock(&SINK).as_ref().map_or(0, |s| s.events)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[derive(Clone)]
    struct Buf(Arc<Mutex<Vec<u8>>>);
    impl Write for Buf {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            lock(&self.0).extend_from_slice(b);
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// The whole lifecycle in one test (the sink is process-wide): a flood of ticks for 2.5 s yields at most 10
    /// events in any 1 s window, the stage list is followed, the last event is `done` with the exit code.
    #[test]
    fn p1_rate_limited_lifecycle_ends_with_done() {
        let buf = Buf(Arc::new(Mutex::new(Vec::new())));
        init(Box::new(buf.clone()), "unit");
        plan(&[("load", 1.0), ("decimate", 8.0), ("write", 1.0)]);
        stage("load");
        stage("decimate");
        let t0 = Instant::now();
        let n = 1_000_000usize;
        let mut i = 0usize;
        while t0.elapsed() < Duration::from_millis(2500) {
            i = (i + 1) % n;
            tick(i, n);
            stage("decimate.sub"); // sub-stage chatter is rate limited too
        }
        stage("write");
        finish(0, None);
        let text = String::from_utf8(lock(&buf.0).clone()).unwrap();
        let evs: Vec<Value> = text.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        assert!(evs.len() >= 10, "{}", evs.len());
        let ts: Vec<f64> = evs.iter().map(|e| e["t"].as_f64().unwrap()).collect();
        for (k, &t) in ts.iter().enumerate() {
            let in_window = ts[k..].iter().take_while(|&&u| u < t + 1.0).count();
            assert!(in_window <= 10, "{in_window} events in the 1 s window from t={t}");
        }
        let last = evs.last().unwrap();
        assert_eq!(last["event"], "done");
        assert_eq!(last["exit_code"], 0);
        assert_eq!(last["stage_count"], 3);
        assert!(evs.iter().any(|e| e["stage"] == "decimate.sub" && e["stage_index"] == 1));
        // the overall fraction never decreases inside one plan stage... and stays in 0..=1
        assert!(evs.iter().all(|e| (0.0..=1.0).contains(&e["overall"].as_f64().unwrap())));
    }

    /// Progress sink that registers its child while the terminal `cancelled` event is written: by then `cancel_now`
    /// has already signalled the registered children, and it waits for this write before it exits.
    #[cfg(unix)]
    struct RegisterOnCancelled(Option<std::process::Child>);
    #[cfg(unix)]
    impl Write for RegisterOnCancelled {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            if String::from_utf8_lossy(b).contains("\"cancelled\"") {
                if let Some(child) = self.0.take() {
                    std::mem::forget(guard_child(child.id()));
                    std::io::stdout().write_all(b"FIX60-REGISTERED\n")?;
                }
            }
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// FYM-FIX60: a child spawned before, but registered after, the cancel pass must not outlive the run. The test
    /// re-runs itself as the cancelled process; its child is a `cat` on our pipes, so a survivor echoes the token.
    #[cfg(unix)]
    #[test]
    fn fix60_child_registered_after_the_cancel_pass_is_killed() {
        use std::io::Read as _;
        use std::os::unix::process::CommandExt as _;
        use std::process::{Command, Stdio};
        const ROLE: &str = "FYMESHER_TEST_FIX60_CANCELLED_RUN";
        if std::env::var_os(ROLE).is_some() {
            let cat = Command::new("cat").process_group(0).spawn().unwrap();
            init(Box::new(RegisterOnCancelled(Some(cat))), "unit");
            stage("unit");
            request_cancel();
            cancel_now("checkpoint");
        }
        let mut run = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "progress::tests::fix60_child_registered_after_the_cancel_pass_is_killed", "--test-threads=1"])
            .env(ROLE, "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        // taken first: `wait` closes a stdin it still owns, which would end a surviving `cat` unseen
        let mut to_cat = run.stdin.take().unwrap();
        let mut from_cat = run.stdout.take().unwrap();
        assert_eq!(run.wait().unwrap().code(), Some(EXIT_CANCELLED));
        let _ = to_cat.write_all(b"FIX60-SURVIVOR\n"); // EPIPE when the child is gone
        drop(to_cat);
        let mut text = String::new();
        from_cat.read_to_string(&mut text).unwrap();
        assert!(text.contains("FIX60-REGISTERED"), "the late registration never ran: {text}");
        assert!(!text.contains("FIX60-SURVIVOR"), "the child outlived the cancelled run: {text}");
    }

    /// FYM-FIX60: signals are sent under the registry lock, so a guard drop cannot return while its pid is about to
    /// be signalled; a pid unregistered before the pass is not signalled, one registered after it is, once.
    #[test]
    fn fix60_cancel_pass_signals_only_live_registrations() {
        let m = Mutex::new(Cleanup::new());
        register_child(&m, 11, |_| panic!("signalled without a cancel"));
        register_child(&m, 12, |_| panic!("signalled without a cancel"));
        lock(&m).children.retain(|&p| p != 11);
        let mut hit = Vec::new();
        kill_children(&m, |pid| {
            assert!(matches!(m.try_lock(), Err(std::sync::TryLockError::WouldBlock)), "signal sent outside the lock");
            hit.push(pid);
        });
        assert_eq!(hit, [12]);
        register_child(&m, 13, |pid| hit.push(pid));
        assert_eq!(hit, [12, 13]);
    }

    /// Re-run `test` as the cancelled process and return its stdout. A `cat` it started on our pipes and left alive
    /// echoes `FIX71-SURVIVOR` into it.
    #[cfg(unix)]
    fn cancelled_run_stdout(test: &str, role: &str) -> String {
        use std::io::Read as _;
        use std::process::{Command, Stdio};
        let mut run = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test, "--test-threads=1"])
            .env(role, "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        // taken first: `wait` closes a stdin it still owns, which would end a surviving `cat` unseen
        let mut to_cat = run.stdin.take().unwrap();
        let mut from_cat = run.stdout.take().unwrap();
        assert_eq!(run.wait().unwrap().code(), Some(EXIT_CANCELLED));
        let _ = to_cat.write_all(b"FIX71-SURVIVOR\n"); // EPIPE when the child is gone
        drop(to_cat);
        let mut text = String::new();
        from_cat.read_to_string(&mut text).unwrap();
        text
    }

    /// FYM-FIX71, spawn window: the cancel starts when the child process exists but its spawn has not returned (the
    /// child reports itself from `pre_exec`). The child must not outlive the run.
    #[cfg(unix)]
    #[test]
    fn fix71_cancel_during_the_spawn_kills_the_child() {
        use std::io::Read as _;
        use std::os::unix::{net::UnixStream, process::CommandExt as _};
        const ROLE: &str = "FYMESHER_TEST_FIX71_CANCEL_DURING_SPAWN";
        if std::env::var_os(ROLE).is_some() {
            let (exists, mut seen) = UnixStream::pair().unwrap();
            let mut cat = std::process::Command::new("cat");
            // SAFETY: one write(2) of one byte to a socket with an empty buffer: async-signal-safe, does not block
            unsafe {
                cat.pre_exec(move || (&exists).write_all(b"x"));
            }
            std::thread::spawn(move || {
                seen.read_exact(&mut [0u8; 1]).unwrap();
                std::io::stdout().write_all(b"FIX71-CHILD-EXISTS\n").unwrap();
                request_cancel();
                cancel_now("checkpoint");
            });
            std::mem::forget(spawn_guarded(&mut cat).unwrap());
            wait_for_exit();
        }
        let text = cancelled_run_stdout("progress::tests::fix71_cancel_during_the_spawn_kills_the_child", ROLE);
        assert!(text.contains("FIX71-CHILD-EXISTS"), "no child was started: {text}");
        assert!(!text.contains("FIX71-SURVIVOR"), "the child outlived the cancelled run: {text}");
    }

    /// Progress sink that spawns while the terminal `cancelled` event is written, that is after the cancel pass.
    #[cfg(unix)]
    struct SpawnOnCancelled;
    #[cfg(unix)]
    impl Write for SpawnOnCancelled {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            if String::from_utf8_lossy(b).contains("\"cancelled\"") {
                std::io::stdout().write_all(b"FIX71-LATE-SPAWN\n")?;
                std::mem::forget(spawn_guarded(&mut std::process::Command::new("cat"))?);
                std::io::stdout().write_all(b"FIX71-RETURNED\n")?;
            }
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// FYM-FIX71: a spawn after the cancel pass starts nothing and does not return; the run still exits.
    #[cfg(unix)]
    #[test]
    fn fix71_spawn_after_the_cancel_pass_starts_nothing() {
        const ROLE: &str = "FYMESHER_TEST_FIX71_LATE_SPAWN";
        if std::env::var_os(ROLE).is_some() {
            init(Box::new(SpawnOnCancelled), "unit");
            stage("unit");
            request_cancel();
            cancel_now("checkpoint");
        }
        let text = cancelled_run_stdout("progress::tests::fix71_spawn_after_the_cancel_pass_starts_nothing", ROLE);
        assert!(text.contains("FIX71-LATE-SPAWN"), "the late spawn never ran: {text}");
        assert!(!text.contains("FIX71-RETURNED") && !text.contains("FIX71-SURVIVOR"), "spawned after the pass: {text}");
    }

    /// FYM-FIX71, spawn window, without a race: while a real child exists and is not registered yet, the registry is
    /// locked, so no cancel pass can run; the next pass signals it. After the pass nothing is spawned.
    #[cfg(unix)]
    #[test]
    fn fix71_spawn_and_registration_are_one_step() {
        use std::process::{Command, Stdio};
        let m = Mutex::new(Cleanup::new());
        let mut child = spawn_registered(&m, || {
            let child = Command::new("cat").stdin(Stdio::piped()).stdout(Stdio::null()).spawn();
            assert!(matches!(m.try_lock(), Err(std::sync::TryLockError::WouldBlock)), "a cancel pass fits in here");
            child
        })
        .unwrap()
        .unwrap();
        let mut hit = Vec::new();
        kill_children(&m, |pid| hit.push(pid)); // records only, the child is ended below
        assert_eq!(hit, [child.id()]);
        assert!(spawn_registered(&m, || panic!("spawned after the cancel pass")).unwrap().is_none());
        child.kill().unwrap();
        child.wait().unwrap();

        let m = Mutex::new(Cleanup::new());
        assert!(spawn_registered(&m, || Err(std::io::Error::from_raw_os_error(26))).is_err());
        assert!(lock(&m).children.is_empty(), "a failed spawn was registered");
    }

    /// FYM-FIX71, reap window: the poll runs under the registry lock and a child that is gone, or no longer known to
    /// be ours, is unregistered before a cancel pass can run. One that still runs stays registered.
    #[test]
    fn fix71_reap_and_unregistration_are_one_step() {
        use std::io::{Error, ErrorKind};
        let echild = || Error::from_raw_os_error(10);
        let polls: [(std::io::Result<Option<()>>, bool); 4] =
            [(Ok(None), false), (Err(ErrorKind::Interrupted.into()), false), (Ok(Some(())), true), (Err(echild()), true)];
        for (result, want_gone) in polls {
            let m = Mutex::new(Cleanup::new());
            lock(&m).children.extend([11, 12]);
            let (_, gone) = reap_registered(&m, 11, || {
                assert!(matches!(m.try_lock(), Err(std::sync::TryLockError::WouldBlock)), "a cancel pass fits in here");
                result
            });
            assert_eq!(gone, want_gone);
            let mut hit = Vec::new();
            kill_children(&m, |pid| hit.push(pid));
            assert_eq!(hit, if want_gone { vec![12] } else { vec![11, 12] });
        }
    }

    /// FYM-FIX71, public API with real children: registered while running, group leader, unregistered by the reap
    /// itself (the handle is still alive), and the late drop leaves a new registration of the same pid alone.
    #[cfg(unix)]
    #[test]
    fn fix71_guarded_child_is_registered_exactly_until_reaped() {
        use std::process::{Command, Stdio};
        extern "C" {
            fn getpgid(pid: i32) -> i32;
        }
        let registered = |pid: u32| lock(&CLEANUP).children.contains(&pid);
        let cat = || spawn_guarded(Command::new("cat").stdin(Stdio::piped()).stdout(Stdio::null())).unwrap();

        let mut child = cat();
        let pid = child.id();
        assert!(registered(pid));
        // SAFETY: getpgid(2) of our own unreaped child
        assert_eq!(unsafe { getpgid(pid as i32) }, pid as i32);
        assert!(child.try_wait().unwrap().is_none());
        assert!(registered(pid), "a running child was unregistered");
        drop(child.child.stdin.take()); // end of input: `cat` exits
        let t0 = Instant::now();
        let status = loop {
            if let Some(status) = child.try_wait().unwrap() {
                break status;
            }
            assert!(t0.elapsed() < Duration::from_secs(20), "cat did not exit");
            std::thread::sleep(Duration::from_millis(1));
        };
        assert!(status.success());
        assert!(!registered(pid), "reaped, but a cancel would still signal its pid");
        assert_eq!(child.try_wait().unwrap(), Some(status));
        assert!(child.kill().is_err());
        lock(&CLEANUP).children.push(pid); // as if a new child got the pid; no cancel runs in this process
        drop(child);
        assert!(registered(pid), "the old handle removed the new registration");
        lock(&CLEANUP).children.retain(|&p| p != pid);

        let mut child = cat();
        let pid = child.id();
        child.kill().unwrap();
        let mut child = child.release();
        assert!(!registered(pid), "released, but still registered");
        assert!(!child.wait().unwrap().success());
        assert!(spawn_guarded(&mut Command::new("/nonexistent/fymesher-fix71")).is_err());
    }

    /// FYM-FIX83: a child somebody else reaped is reported once with the system's error, then refused without a
    /// poll. Neither that nor a normal reap drops the old [`ChildGuard`]: the drop takes the registry lock a second
    /// time, and could remove a new registration of the same pid made in between.
    #[cfg(unix)]
    #[test]
    fn fix83_failed_wait_is_latched_and_no_reap_drops_the_guard() {
        use std::process::{Command, Stdio};
        extern "C" {
            fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
        }
        let registered = |pid: u32| lock(&CLEANUP).children.contains(&pid);
        let cat = || spawn_guarded(Command::new("cat").stdin(Stdio::piped()).stdout(Stdio::null())).unwrap();
        let drops = || CHILD_GUARD_DROPS.with(|n| n.get());

        let mut child = cat();
        let pid = child.id();
        child.kill().unwrap();
        // SAFETY: waitpid(2) of our own unreaped child; a null status pointer is allowed
        assert_eq!(unsafe { waitpid(pid as i32, std::ptr::null_mut(), 0) }, pid as i32);
        let before = drops();
        assert_eq!(child.try_wait().unwrap_err().raw_os_error(), Some(10), "not ECHILD");
        assert!(!registered(pid), "a cancel would still signal the pid");
        for _ in 0..2 {
            let refused = child.try_wait().unwrap_err();
            assert_eq!(refused.raw_os_error(), None, "polled again after ECHILD: {refused}");
            assert_eq!(refused.kind(), std::io::ErrorKind::InvalidInput);
        }
        assert!(child.kill().is_err());
        drop(child);
        assert_eq!(drops(), before, "the failed wait dropped the guard");

        let mut child = cat();
        child.kill().unwrap();
        let t0 = Instant::now();
        while child.try_wait().unwrap().is_none() {
            assert!(t0.elapsed() < Duration::from_secs(20), "cat did not exit");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(child.try_wait().unwrap().is_some(), "the status of a reaped child was lost");
        drop(child);
        assert_eq!(drops(), before, "the reap dropped the guard");
        drop(cat().release()); // the counter does count: `release` drops the guard; end of input ends this `cat`
        assert_eq!(drops(), before + 1);
    }

    /// A directory this test creates itself (`create_dir` fails on an existing one) and removes when it ends.
    struct OwnedDir(PathBuf);
    impl OwnedDir {
        fn new(tag: &str) -> Self {
            let d = std::env::temp_dir().join(format!("fymesher-fix61-{tag}-{}-{}", std::process::id(), now_ms()));
            std::fs::create_dir(&d).unwrap();
            Self(d)
        }
    }
    impl Drop for OwnedDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Progress sink that starts an atomic write while the terminal `cancelled` event is written: by then
    /// `cancel_now` has already removed the registered paths, and it waits for this write before it exits.
    struct WriteOnCancelled(PathBuf);
    impl Write for WriteOnCancelled {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            if String::from_utf8_lossy(b).contains("\"cancelled\"") {
                std::io::stdout().write_all(b"FIX61-LATE-WRITE\n")?;
                crate::io::atomic_write_bytes(&self.0, b"late")?;
            }
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// FYM-FIX61: a file output started after the cancel pass leaves neither its `.fymesher-tmp-*` nor the output.
    /// The test re-runs itself as the cancelled process.
    #[test]
    fn fix61_atomic_write_after_the_cancel_pass_leaves_nothing() {
        const ROLE: &str = "FYMESHER_TEST_FIX61_CANCELLED_RUN";
        if let Some(root) = std::env::var_os(ROLE) {
            init(Box::new(WriteOnCancelled(PathBuf::from(root).join("out.bin"))), "unit");
            stage("unit");
            request_cancel();
            cancel_now("checkpoint");
        }
        let root = OwnedDir::new("run");
        let run = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "progress::tests::fix61_atomic_write_after_the_cancel_pass_leaves_nothing", "--test-threads=1"])
            .env(ROLE, &root.0)
            .output()
            .unwrap();
        assert_eq!(run.status.code(), Some(EXIT_CANCELLED));
        let text = String::from_utf8_lossy(&run.stdout);
        assert!(text.contains("FIX61-LATE-WRITE"), "the late write never ran: {text}");
        let left: Vec<_> = std::fs::read_dir(&root.0).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert!(left.is_empty(), "left behind by the cancelled run: {left:?}");
    }

    /// FYM-FIX61: temps and directories created before, but registered after, the snapshot are removed by their
    /// registration, and so is a registered parent directory the pass could not remove because of them.
    #[test]
    fn fix61_late_temp_and_dir_are_removed_with_their_parent() {
        let root = OwnedDir::new("temp");
        let m = Mutex::new(Cleanup::new());
        let (dir, sub, tmp, scratch) = (root.0.join("d"), root.0.join("d/sub"), root.0.join("d/t"), root.0.join("d/s"));
        let foreign = root.0.join("foreign");
        std::fs::write(&foreign, b"keep").unwrap();
        std::fs::create_dir(&dir).unwrap();
        assert!(!register_path(&m, Kind::Dir, dir.clone()), "late without a cancel");
        assert!(dir.is_dir(), "removed without a cancel");

        let snapshot = seal_paths(&m);
        std::fs::create_dir(&sub).unwrap();
        std::fs::write(&tmp, b"x").unwrap();
        std::fs::create_dir(&scratch).unwrap();
        std::fs::write(scratch.join("input.obj"), b"x").unwrap();
        remove_paths(&snapshot);
        assert!(dir.is_dir(), "the pass cannot remove a directory that is in use");

        assert!(register_path(&m, Kind::Temp, tmp.clone()));
        assert!(!tmp.exists());
        assert!(register_path(&m, Kind::Temp, scratch.clone()));
        assert!(!scratch.exists() && sub.is_dir());
        assert!(register_path(&m, Kind::Dir, sub.clone()));
        assert!(!dir.exists(), "the parent directory outlived its last late entry");
        assert_eq!(std::fs::read(&foreign).unwrap(), b"keep");
    }

    /// FYM-FIX61: `atomic_write` registers its output just before the rename. When the snapshot came first, the
    /// registration reports it (the caller then never renames), also for an output registered once before.
    #[test]
    fn fix61_late_output_is_reported_before_the_rename() {
        let root = OwnedDir::new("output");
        let m = Mutex::new(Cleanup::new());
        let (tmp, out, early) = (root.0.join("t"), root.0.join("out"), root.0.join("early"));
        std::fs::write(&tmp, b"x").unwrap();
        assert!(!register_path(&m, Kind::Temp, tmp.clone()));
        assert!(!register_path(&m, Kind::Output, early.clone()));
        let snapshot = seal_paths(&m);
        for p in [&out, &early] {
            if !register_path(&m, Kind::Output, p.clone()) {
                std::fs::rename(&tmp, p).unwrap();
            }
        }
        remove_paths(&snapshot);
        assert!(!tmp.exists() && !out.exists() && !early.exists());
    }

    /// FYM-FIX61: a late registration keeps the removal policy of the pass: a link goes, its target stays; an output
    /// or created directory with entries stays.
    #[test]
    fn fix61_late_removal_keeps_foreign_entries() {
        let root = OwnedDir::new("policy");
        let m = Mutex::new(Cleanup::new());
        let full = root.0.join("full");
        std::fs::create_dir(&full).unwrap();
        std::fs::write(full.join("foreign"), b"keep").unwrap();
        remove_paths(&seal_paths(&m));
        assert!(register_path(&m, Kind::Output, full.clone()));
        assert!(register_path(&m, Kind::Dir, full.clone()));
        #[cfg(unix)]
        for kind in [Kind::Temp, Kind::Output] {
            let link = root.0.join("link");
            std::os::unix::fs::symlink(&full, &link).unwrap();
            assert!(register_path(&m, kind, link.clone()));
            assert!(std::fs::symlink_metadata(&link).is_err());
        }
        assert_eq!(std::fs::read(full.join("foreign")).unwrap(), b"keep");
    }
}

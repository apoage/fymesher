//! FYM-UV9m (TEST-ONLY, disposable): a bounded shadow counter for the negative attempt memo proposed by FYM-UV9s
//! section 4 and constrained by review GPT-UV9sr. Compiled only under `cfg(test)`; it skips NO work and changes no
//! decision: [`super::borders::straighten`] runs every attempt exactly as without it, and this module only records,
//! per indexed attempt, the entry generation stamps of both endpoints, whether a memo WOULD have answered None
//! (predicted hit), the actual result, whether the attempt was deferred (blocked), the callback (accept) calls, the
//! eligible solve calls the caller reported via [`add_solves`] and a hash of the candidate face order.
//!
//! Memo rules shadowed (GPT-UV9sr "Correctness constraints"): canonical ordered chart ids (a < b) as key; stamps read
//! at window start; only whole-attempt None is recorded, also a speculative None of a deferred pair (recorded before
//! the blocked `continue`), always under the window-start stamps; every commit increments BOTH endpoints; checked
//! generations, on exhaustion the shadow stops predicting and inserting for the rest of the call; a fixed key budget
//! (`Cfg::cap`): at the cap new keys are not inserted, existing keys are updated; the table is local to one
//! `straighten` call (never shared across calls, passes of the pipeline or options).
//!
//! Activation (FYM-UV9mf): only an EXPLICITLY LABELLED final straighten call ([`label_next`] with a [`Role`], set by
//! the final pass of uv/mod.rs) on a thread of a pool built by [`session`] is observed. Every other call (the
//! segmentation call, every call of every other test, every unlabelled call inside a session) gets an inert `Call`:
//! no table, no generation vector, no hashing, no counting, no registry access and no log (negative control in
//! tests_uv9m.rs). The label names which arm made the call (standalone default / default under the wrap cap / wrap),
//! so rows are attributed by label, never by completion order.
//!
//! Removal: delete this file, `mod shadow_uv9m` in uv/mod.rs, tests_uv9m.rs, and the `#[cfg(test)]` lines tagged
//! `FYM-UV9m` in borders.rs and mod.rs.

#![allow(dead_code)] // test-only instrumentation: some fields are read only by some tests

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

/// Which final straighten call a row belongs to. Set by uv/mod.rs from `p.wrap.on` and the arm prefix, so it does not
/// depend on which of two joined arms finishes first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Role {
    /// default unwrap run alone (`wrap.on` false, no `cap_default` pair)
    #[default]
    Standalone,
    /// the default arm that `wrap.cap_default` runs beside the wrap arm
    DefaultUnderCap,
    /// the wrap arm (`wrap.on` true)
    Wrap,
}

impl Role {
    pub fn name(self) -> &'static str {
        match self {
            Role::Standalone => "final:standalone",
            Role::DefaultUnderCap => "final:default_under_cap",
            Role::Wrap => "final:wrap",
        }
    }
}

/// Deliberately broken memo variants (controls): each must produce a false hit on its fixture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mutant {
    /// a commit does not increment the first (smaller) endpoint
    NoBumpFirst,
    /// a commit does not increment the second (larger) endpoint
    NoBumpSecond,
    /// the key carries no stamps: any stored None predicts a hit ("erased stamps")
    KeyWithoutStamps,
    /// a None is recorded under the generations current at record time (after earlier commits of its window)
    PostCommitStamp,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Cfg {
    /// key budget: at most this many distinct (a, b) keys per call
    pub cap: usize,
    /// first generation of every chart (u32::MAX - k exercises the exhaustion rule)
    pub gen_start: u32,
    pub mutant: Option<Mutant>,
    /// negative control (FYM-UV9mrun): inside an observed attempt on a pool wider than one thread, [`add_solves`]
    /// drops its increment (a missing increment only at width > 1; the per-row denominator gate must turn red)
    pub mute_wide_solves: bool,
}

impl Default for Cfg {
    fn default() -> Self {
        Cfg {
            cap: 1 << 20,
            gen_start: 0,
            mutant: None,
            mute_wide_solves: false,
        }
    }
}

/// Per-attempt counters, kept in a thread-local stack frame while the attempt runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    /// candidates offered to the attempt's test closure (also ones failing the disk check)
    pub candidates: u32,
    /// calls of the caller's `accept` (callback attempts)
    pub accept_calls: u32,
    /// eligible solve calls the caller reported ([`add_solves`]; final pass: the 2 solve_chart calls at the full
    /// re-solve)
    pub solves: u32,
    /// calls of `accept` that returned at once because a chart was frozen (callback without any solve; reported by
    /// [`note_frozen`])
    pub frozen: u32,
    /// FNV-1a over the candidate face lists in the order offered
    pub trace: u64,
}

const FNV0: u64 = 0xcbf2_9ce4_8422_2325;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AttemptRec {
    /// straighten pass
    pub pass: usize,
    /// window index inside the call (counts every window of every pass)
    pub window: usize,
    pub pi: usize,
    pub a: u32,
    pub b: u32,
    /// (gen[a], gen[b]) at window start
    pub stamps: (u32, u32),
    /// a memo would have answered None without running the attempt
    pub predicted_hit: bool,
    /// trace of the stored None that predicted the hit
    pub stored_trace: Option<u64>,
    pub actual_none: bool,
    /// deferred (an endpoint was changed or deferred earlier in its window): the result was discarded
    pub blocked: bool,
    pub counts: Counts,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct CallLog {
    pub role: Role,
    pub n_charts: usize,
    pub attempts: Vec<AttemptRec>,
    pub peak_keys: usize,
    pub peak_capacity: usize,
    /// None results not stored because the key budget was full
    pub cap_refusals: usize,
    /// attempt index at which a generation overflowed (shadow stopped predicting / inserting)
    pub disabled_at: Option<usize>,
}

/// Aggregates of one call. Ratios are None (N/A) when their denominator is 0.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Summary {
    pub attempts: usize,
    pub blocked: usize,
    /// candidates offered; those that failed the disk check never reach `accept` (disk-rejected = candidates -
    /// accept_calls); frozen = accept calls that stopped at a frozen chart (no solve)
    pub candidates: u64,
    pub disk_rejected: u64,
    pub frozen_calls: u64,
    pub accept_calls: u64,
    pub accept_calls_blocked: u64,
    pub solves: u64,
    pub solves_blocked: u64,
    pub hits: usize,
    pub hits_blocked: usize,
    /// solve calls inside predicted hits (all; and only non-blocked ones)
    pub would_save: u64,
    pub would_save_nonblocked: u64,
    /// predicted hit whose actual result was Some (must be 0)
    pub false_hits: usize,
    /// predicted hit, actual None, but a different candidate trace than the stored None (contract breach; must be 0)
    pub trace_mismatch: usize,
    pub peak_keys: usize,
    pub peak_capacity: usize,
    /// would_save / solves
    pub save_share: Option<f64>,
    /// hits / attempts
    pub hit_share: Option<f64>,
}

impl CallLog {
    pub fn summary(&self) -> Summary {
        let mut s = Summary {
            attempts: self.attempts.len(),
            peak_keys: self.peak_keys,
            peak_capacity: self.peak_capacity,
            ..Default::default()
        };
        for r in &self.attempts {
            let (ac, so) = (r.counts.accept_calls as u64, r.counts.solves as u64);
            s.candidates += r.counts.candidates as u64;
            s.frozen_calls += r.counts.frozen as u64;
            s.accept_calls += ac;
            s.solves += so;
            if r.blocked {
                s.blocked += 1;
                s.accept_calls_blocked += ac;
                s.solves_blocked += so;
            }
            if r.predicted_hit {
                s.hits += 1;
                s.would_save += so;
                if r.blocked {
                    s.hits_blocked += 1;
                } else {
                    s.would_save_nonblocked += so;
                }
                if !r.actual_none {
                    s.false_hits += 1;
                } else if r.stored_trace != Some(r.counts.trace) {
                    s.trace_mismatch += 1;
                }
            }
        }
        s.disk_rejected = s.candidates.saturating_sub(s.accept_calls);
        s.save_share = ratio(s.would_save, s.solves);
        s.hit_share = ratio(s.hits as u64, s.attempts as u64);
        s
    }
}

/// num / den, None (N/A) when den = 0.
fn ratio(num: u64, den: u64) -> Option<f64> {
    if den == 0 {
        None
    } else {
        Some(num as f64 / den as f64)
    }
}

/// Complete, unique rows: exactly one log per expected role and no other. Returns them in `expected` order (never in
/// completion order). Err names what is missing, duplicated or unexpected: the caller must fail, not skip.
pub(crate) fn rows_for<'l>(
    logs: &'l [CallLog],
    expected: &[Role],
) -> Result<Vec<&'l CallLog>, String> {
    let mut rows = Vec::new();
    for &r in expected {
        let n = logs.iter().filter(|l| l.role == r).count();
        if n != 1 {
            return Err(format!(
                "role {}: {n} rows (want exactly 1); roles seen: {:?}",
                r.name(),
                logs.iter().map(|l| l.role).collect::<Vec<_>>()
            ));
        }
        rows.extend(logs.iter().filter(|l| l.role == r));
    }
    if let Some(l) = logs.iter().find(|l| !expected.contains(&l.role)) {
        return Err(format!("unexpected row {}", l.role.name()));
    }
    Ok(rows)
}

/// Totals of one whole invocation: numerators and denominators are summed over the rows BEFORE the division (never a
/// mean or median of per-row ratios). `share` is None (N/A) when the summed denominator is 0.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Totals {
    pub would_save: u64,
    pub solves: u64,
    pub hits: u64,
    pub attempts: u64,
    pub false_hits: usize,
    pub trace_mismatch: usize,
    pub share: Option<f64>,
}

pub(crate) fn paired_totals(rows: &[&CallLog]) -> Totals {
    let mut t = Totals {
        would_save: 0,
        solves: 0,
        hits: 0,
        attempts: 0,
        false_hits: 0,
        trace_mismatch: 0,
        share: None,
    };
    for l in rows {
        let s = l.summary();
        t.would_save += s.would_save;
        t.solves += s.solves;
        t.hits += s.hits as u64;
        t.attempts += s.attempts as u64;
        t.false_hits += s.false_hits;
        t.trace_mismatch += s.trace_mismatch;
    }
    t.share = ratio(t.would_save, t.solves);
    t
}

/// Independent check of the solve denominator against the accept-call count (counted in borders.rs, a different hook
/// than the `add_solves` of uv/mod.rs). With band off, every accept call that is not frozen runs exactly two
/// `solve_chart`s, so `solves == 2 * (accept_calls - frozen)`; blocked attempts count too. Err when the increment is
/// missing (solves 0 although callbacks happened) or off.
pub(crate) fn check_solve_denominator(l: &CallLog) -> Result<u64, String> {
    let s = l.summary();
    let live = s.accept_calls.saturating_sub(s.frozen_calls);
    if live == 0 {
        return Err(format!(
            "no non-frozen accept call: denominator unmeasurable {s:?}"
        ));
    }
    if s.solves != 2 * live {
        return Err(format!(
            "solves {} != 2 * (accept_calls {} - frozen {}) (missing or extra add_solves): {s:?}",
            s.solves, s.accept_calls, s.frozen_calls
        ));
    }
    Ok(s.solves)
}

type Stamps = (u32, u32);
type TableMap = HashMap<(u32, u32), (Stamps, u64)>;
type Sink = Mutex<Vec<((u32, u32), Counts)>>;

struct Slot {
    cfg: Cfg,
    logs: Vec<CallLog>,
}

static REG: Mutex<BTreeMap<u64, Slot>> = Mutex::new(BTreeMap::new());
static NEXT_TAG: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static TAG: Cell<u64> = const { Cell::new(0) };
    static LABEL: Cell<Option<Role>> = const { Cell::new(None) };
    /// (active, counters) of the attempt running on this thread
    /// the observed attempt on this thread runs under `Cfg::mute_wide_solves` at width > 1 (negative control)
    static MUTE: Cell<bool> = const { Cell::new(false) };
    static CUR: Cell<(bool, Counts)> = const { Cell::new((false, Counts { candidates: 0, accept_calls: 0, solves: 0, frozen: 0, trace: FNV0 })) };
}

/// Runs `f` in a fresh `threads`-thread pool whose threads carry a new shadow tag; returns f's result and the logs of
/// every `straighten` call made under it, in completion order.
pub(crate) fn session<R: Send>(
    threads: usize,
    cfg: Cfg,
    f: impl FnOnce() -> R + Send,
) -> (R, Vec<CallLog>) {
    let tag = NEXT_TAG.fetch_add(1, Ordering::Relaxed);
    REG.lock().expect("shadow registry").insert(
        tag,
        Slot {
            cfg,
            logs: Vec::new(),
        },
    );
    let _guard = RegGuard(tag);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .start_handler(move |_| TAG.with(|t| t.set(tag)))
        .build()
        .expect("pool");
    let r = pool.install(f);
    drop(pool);
    let slot = REG
        .lock()
        .expect("shadow registry")
        .remove(&tag)
        .expect("slot");
    (r, slot.logs)
}

/// Removes the session's registry slot also when `f` panics (no leaked entry).
struct RegGuard(u64);

impl Drop for RegGuard {
    fn drop(&mut self) {
        if let Ok(mut g) = REG.lock() {
            g.remove(&self.0);
        }
    }
}

/// Labels the next `straighten` call started on this thread as an observed final call (uv/mod.rs calls it right
/// before the final pass). Consumed by that call's `Call::begin`; a call without a label is not observed at all.
pub(crate) fn label_next(r: Role) {
    LABEL.with(|c| c.set(Some(r)));
}

/// The role of the final call of `unwrap_core`: wrap arm when `wrap.on`, else the default arm under the cap (`pre` is
/// the arm's stage prefix, non-empty only there), else the standalone default.
pub(crate) fn label_final(wrap_on: bool, pre: &str) {
    label_next(if wrap_on {
        Role::Wrap
    } else if !pre.is_empty() {
        Role::DefaultUnderCap
    } else {
        Role::Standalone
    });
}

/// The accept callback returned at once because one of the two charts is frozen (a callback, zero solves).
pub(crate) fn note_frozen() {
    CUR.with(|c| {
        let (on, mut k) = c.get();
        if on {
            k.frozen += 1;
            c.set((on, k));
        }
    });
}

/// Reports `n` eligible solve calls of the attempt running on this thread (no-op outside an active attempt).
/// Must be called on the attempt's thread BEFORE any rayon join that runs the solves.
pub(crate) fn add_solves(n: u32) {
    CUR.with(|c| {
        let (on, mut k) = c.get();
        if on && !MUTE.with(|m| m.get()) {
            k.solves += n;
            c.set((on, k));
        }
    });
}

fn fnv(mut h: u64, x: u32) -> u64 {
    for byte in x.to_le_bytes() {
        h ^= byte as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// A candidate (new_a, new_b) offered to the attempt's test closure.
pub(crate) fn note_candidate(na: &[u32], nb: &[u32]) {
    CUR.with(|c| {
        let (on, mut k) = c.get();
        if !on {
            return;
        }
        k.candidates += 1;
        let mut h = fnv(k.trace, na.len() as u32);
        for &f in na {
            h = fnv(h, f);
        }
        h = fnv(h, nb.len() as u32);
        for &f in nb {
            h = fnv(h, f);
        }
        k.trace = h;
        c.set((on, k));
    });
}

/// The attempt's test closure calls `accept`.
pub(crate) fn note_accept_call() {
    CUR.with(|c| {
        let (on, mut k) = c.get();
        if on {
            k.accept_calls += 1;
            c.set((on, k));
        }
    });
}

/// Stack frame of one attempt (rayon may run another attempt, observed or not, nested on this thread while this one
/// waits in a join: every frame, also an inactive one, saves and restores the outer counters).
pub(crate) struct Scope<'c> {
    call: &'c Call,
    a: u32,
    b: u32,
    saved: (bool, Counts),
    saved_mute: bool,
}

impl Drop for Scope<'_> {
    fn drop(&mut self) {
        // always restore the outer frame (also after an inactive frame: GPT-UV9mfr blocker 1); sink only active ones
        let (_, k) = CUR.with(|c| c.replace(self.saved));
        MUTE.with(|m| m.set(self.saved_mute));
        if self.call.active() {
            self.call
                .sink
                .lock()
                .expect("shadow sink")
                .push(((self.a, self.b), k));
        }
    }
}

struct WinEntry {
    key: (u32, u32),
    stamps: (u32, u32),
    predicted: Option<u64>,
}

/// Shadow state of one `straighten` call.
pub(crate) struct Call {
    tag: u64,
    cfg: Cfg,
    gen: Vec<u32>,
    disabled: bool,
    /// (a, b) -> (stamps of the stored None, its candidate trace)
    table: TableMap,
    win: Vec<WinEntry>,
    sink: Sink,
    pass: usize,
    window: usize,
    log: CallLog,
}

impl Call {
    pub fn begin(n_charts: usize) -> Call {
        // an unlabelled call is inert: nothing below touches the registry or allocates
        let role = LABEL.with(|c| c.replace(None));
        let tag = TAG.with(|t| t.get());
        let cfg = if tag == 0 || role.is_none() {
            None
        } else {
            REG.lock()
                .expect("shadow registry")
                .get(&tag)
                .map(|s| s.cfg)
        };
        let (tag, cfg) = match cfg {
            Some(c) => (tag, c),
            None => (0, Cfg::default()),
        };
        let gen = if tag == 0 {
            Vec::new()
        } else {
            vec![cfg.gen_start; n_charts]
        };
        Call {
            tag,
            cfg,
            gen,
            disabled: false,
            table: HashMap::new(),
            win: Vec::new(),
            sink: Mutex::new(Vec::new()),
            pass: 0,
            window: 0,
            log: CallLog {
                role: role.unwrap_or_default(),
                n_charts,
                ..Default::default()
            },
        }
    }

    fn active(&self) -> bool {
        self.tag != 0
    }

    /// Inert = not observed and holding no memory (negative control: an unlabelled call must be inert).
    pub fn is_inert(&self) -> bool {
        !self.active()
            && self.gen.capacity() == 0
            && self.table.capacity() == 0
            && self.win.capacity() == 0
    }

    /// Window start: read both endpoints' stamps and the prediction (before any attempt of the window runs).
    pub fn window_start(&mut self, pass: usize, keys: impl Iterator<Item = (u32, u32)>) {
        if !self.active() {
            return;
        }
        self.pass = pass;
        self.win.clear();
        for key in keys {
            let stamps = (self.gen[key.0 as usize], self.gen[key.1 as usize]);
            let predicted = if self.disabled {
                None
            } else {
                match self.table.get(&key) {
                    Some(&(st, tr))
                        if st == stamps || self.cfg.mutant == Some(Mutant::KeyWithoutStamps) =>
                    {
                        Some(tr)
                    }
                    _ => None,
                }
            };
            self.win.push(WinEntry {
                key,
                stamps,
                predicted,
            });
        }
    }

    /// Opens the counter frame of attempt (a, b) on the current thread.
    pub fn scope(&self, a: u32, b: u32) -> Scope<'_> {
        // ALWAYS replace the frame: an inactive (unlabelled) attempt that rayon runs on a thread whose observed attempt
        // waits in a join must see the frame OFF, so its hooks cannot charge the suspended attempt (GPT-UV9mfr 1)
        let active = self.active();
        let saved_mute = MUTE.with(|m| {
            m.replace(active && self.cfg.mute_wide_solves && rayon::current_num_threads() > 1)
        });
        let saved = CUR.with(|c| {
            c.replace((
                active,
                Counts {
                    trace: FNV0,
                    ..Default::default()
                },
            ))
        });
        Scope {
            call: self,
            a,
            b,
            saved,
            saved_mute,
        }
    }

    /// One result of the window in serial order, BEFORE the blocked check (a speculative None is recorded too).
    pub fn record(&mut self, pi: usize, a: u32, b: u32, none: bool, blocked: bool) {
        if !self.active() {
            return;
        }
        let key = (a, b);
        let w = self
            .win
            .iter()
            .find(|w| w.key == key)
            .expect("pair of this window");
        let (stamps, predicted) = (w.stamps, w.predicted);
        let counts = {
            let mut s = self.sink.lock().expect("shadow sink");
            let i = s
                .iter()
                .position(|(k, _)| *k == key)
                .expect("attempt counted");
            s.swap_remove(i).1
        };
        self.log.attempts.push(AttemptRec {
            pass: self.pass,
            window: self.window,
            pi,
            a,
            b,
            stamps,
            predicted_hit: predicted.is_some(),
            stored_trace: predicted,
            actual_none: none,
            blocked,
            counts,
        });
        if none && !self.disabled {
            let st = if self.cfg.mutant == Some(Mutant::PostCommitStamp) {
                (self.gen[a as usize], self.gen[b as usize])
            } else {
                stamps
            };
            if let Some(e) = self.table.get_mut(&key) {
                *e = (st, counts.trace);
            } else if self.table.len() < self.cfg.cap {
                self.table.insert(key, (st, counts.trace));
            } else {
                self.log.cap_refusals += 1;
            }
            self.log.peak_keys = self.log.peak_keys.max(self.table.len());
            self.log.peak_capacity = self.log.peak_capacity.max(self.table.capacity());
        }
    }

    /// End of a window's serial apply loop.
    pub fn window_end(&mut self) {
        if self.active() {
            debug_assert!(
                self.sink.lock().expect("shadow sink").is_empty(),
                "every attempt recorded"
            );
            self.window += 1;
        }
    }

    /// A commit of (a, b): both endpoints' generations advance (mutants skip one).
    pub fn commit(&mut self, a: u32, b: u32) {
        if !self.active() {
            return;
        }
        for (c, skip) in [(a, Mutant::NoBumpFirst), (b, Mutant::NoBumpSecond)] {
            if self.cfg.mutant == Some(skip) {
                continue;
            }
            match self.gen[c as usize].checked_add(1) {
                Some(g) => self.gen[c as usize] = g,
                None => {
                    if !self.disabled {
                        self.disabled = true;
                        self.log.disabled_at = Some(self.log.attempts.len());
                    }
                }
            }
        }
    }

    pub fn finish(self) {
        if !self.active() {
            return;
        }
        if let Some(s) = REG.lock().expect("shadow registry").get_mut(&self.tag) {
            s.logs.push(self.log);
        }
    }
}

/// The counters of the attempt frame on this thread (test control: stays at its idle value around an unobserved call).
pub(crate) fn current_frame() -> (bool, Counts) {
    CUR.with(|c| c.get())
}

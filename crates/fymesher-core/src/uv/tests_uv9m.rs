//! FYM-UV9m tests (TEST-ONLY, disposable): the shadow counter of the negative attempt memo in `borders::straighten`
//! ([`super::shadow_uv9m`]), with the controls review GPT-UV9sr prescribes. Nothing here changes product behaviour;
//! these tests check the shadow's bookkeeping (no false hit, hit traces equal to the stored None's) and that each
//! deliberately broken memo variant DOES give a false hit on its fixture. No speed or hit-rate claim is made from
//! these synthetic fixtures.
use super::borders::{self, BorderParams};
use super::shadow_uv9m::{self as shadow, AttemptRec, CallLog, Cfg, Mutant, Role};
use super::tests_uv7::noisy_sphere_with_handles;
use super::topo::Topo;
use super::*;
use crate::primitives;

const N: u32 = 32;

/// `labels.len()` horizontal bands of an N x N grid with wavy borders (each border a crooked chain between the left
/// and right mesh border); band k (bottom to top) becomes chart `labels[k]` (labels = a permutation of 0..k).
fn bands(labels: &[u32]) -> (TriMesh, Vec<Vec<u32>>) {
    let m = primitives::grid(N);
    let t = Topo::build(&m);
    let k = labels.len();
    let mut ch = vec![Vec::new(); k];
    for f in 0..m.n_faces() as u32 {
        let c = t.centroid[f as usize];
        let mut band = 0;
        for j in 1..k {
            let y =
                j as f64 / k as f64 + 0.05 * (std::f64::consts::TAU * 1.5 * c[0] + j as f64).sin();
            if c[1] >= y {
                band = j;
            }
        }
        ch[labels[band] as usize].push(f);
    }
    (m, ch)
}

fn params() -> BorderParams {
    BorderParams {
        reroute: true,
        band_rings: 6,
        ..Default::default()
    }
}

/// Decision rule of a fixture: (per-chart commit counts, a, b) -> accept.
type Rule = dyn Fn(&[u32], u32, u32) -> bool + Sync;

/// What the acceptance callback of a fixture does before it applies its rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// nothing (a callback without any reported solve: the missing-increment control)
    Plain,
    /// evaluates both maps with the real `solve_chart` and reports those two eligible solves (the final pass's shape)
    Solve,
    /// returns at once as for a frozen chart: a callback, zero solves
    Frozen,
}

/// One shadowed `straighten` call on `ch` (labelled as the standalone final call) in a `threads`-thread session. The
/// acceptance test reads only the two charts' commit counts (deterministic, side-effect free); `mode` says what it
/// reports first.
fn run(
    threads: usize,
    cfg: Cfg,
    m: &TriMesh,
    ch: &[Vec<u32>],
    rule: &Rule,
    mode: Mode,
) -> (usize, Vec<Vec<u32>>, CallLog) {
    let t = Topo::build(m);
    let up = UvParams::default();
    let p = params();
    let accept = |st: &Vec<u32>, a: u32, fa: &[u32], b: u32, fb: &[u32]| -> Option<()> {
        if mode == Mode::Frozen {
            shadow::note_frozen();
            return None;
        }
        if mode == Mode::Solve {
            shadow::add_solves(2);
            let (sa, sb) = rayon::join(
                || solve_chart(&t, fa, &up, f64::INFINITY),
                || solve_chart(&t, fb, &up, f64::INFINITY),
            );
            let _ = std::hint::black_box((sa.is_some(), sb.is_some()));
        }
        rule(&st[..], a, b).then_some(())
    };
    let ((k, out), logs) = shadow::session(threads, cfg, || {
        let mut c = ch.to_vec();
        let mut st = vec![0u32; c.len()];
        shadow::label_next(Role::Standalone);
        let k = borders::straighten(
            &t,
            &mut c,
            &p,
            40.0,
            &mut st,
            &accept,
            &mut |st, a, b, ()| {
                st[a as usize] += 1;
                st[b as usize] += 1;
            },
        );
        (k, c)
    });
    assert_eq!(logs.len(), 1, "one straighten call");
    let log = logs.into_iter().next().expect("log");
    assert_eq!(log.role, Role::Standalone);
    (k, out, log)
}

fn of(log: &CallLog, a: u32, b: u32) -> Vec<&AttemptRec> {
    log.attempts
        .iter()
        .filter(|r| (r.a, r.b) == (a, b))
        .collect()
}

/// The last non-blocked attempt of (a, b) in `pass` (the one whose result was applied).
fn decided(log: &CallLog, pass: usize, a: u32, b: u32) -> &AttemptRec {
    of(log, a, b)
        .into_iter()
        .rev()
        .find(|r| r.pass == pass && !r.blocked)
        .unwrap_or_else(|| {
            panic!(
                "no decided attempt of ({a},{b}) in pass {pass}: {:?}",
                log.attempts
            )
        })
}

/// A predicted hit whose actual result was a success of (a, b) in `pass`: the false hit a broken memo variant must
/// produce on that very pair (not just any false hit somewhere).
fn false_hit_at(log: &CallLog, pass: usize, a: u32, b: u32) -> bool {
    log.attempts
        .iter()
        .any(|r| r.pass == pass && (r.a, r.b) == (a, b) && r.predicted_hit && !r.actual_none)
}

fn clean(log: &CallLog) {
    let s = log.summary();
    assert_eq!(s.false_hits, 0, "false hits: {s:?}\n{:?}", log.attempts);
    assert_eq!(
        s.trace_mismatch, 0,
        "trace mismatch: {s:?}\n{:?}",
        log.attempts
    );
}

fn mutant(m: Mutant) -> Cfg {
    Cfg {
        mutant: Some(m),
        ..Default::default()
    }
}

#[test]
fn uv9m_shadow_changes_no_result() {
    // the shadow only observes: the same call with and without a session gives the same charts and count
    let (m, ch) = bands(&[0, 1, 2]);
    let rule: &Rule = &|_, _, _| true;
    let t = Topo::build(&m);
    let p = params();
    let plain = {
        let mut c = ch.clone();
        let k = borders::straighten(
            &t,
            &mut c,
            &p,
            40.0,
            &mut (),
            &|_, _, _, _, _| Some(()),
            &mut |_, _, _, _| {},
        );
        (k, c)
    };
    for n in [1, 4] {
        let (k, c, log) = run(n, Cfg::default(), &m, &ch, rule, Mode::Plain);
        assert_eq!((k, c), plain, "{n} threads");
        assert!(k >= 2, "fixture: both borders re-routed ({k})");
        clean(&log);
    }
}

#[test]
fn uv9m_first_endpoint_bump_ab_refused_bc_commits_ab_succeeds_misses() {
    // A=0, B=1, C=2. Pass 0: AB refused (B never committed), BC commits. Pass 1: AB on the changed B succeeds: the
    // memo must miss. Omitting the bump of BC's FIRST endpoint (B) turns it into a false hit.
    let (m, ch) = bands(&[0, 1, 2]);
    let rule: &Rule = &|st, a, b| match (a, b) {
        (0, 1) => st[1] >= 1,
        _ => true,
    };
    for n in [1, 4] {
        let (_, _, log) = run(n, Cfg::default(), &m, &ch, rule, Mode::Solve);
        let ab0 = decided(&log, 0, 0, 1);
        assert!(
            ab0.actual_none && ab0.counts.accept_calls >= 1,
            "fixture: AB had a candidate and was refused: {ab0:?}"
        );
        assert!(
            !decided(&log, 0, 1, 2).actual_none,
            "fixture: BC committed in pass 0"
        );
        let ab1 = decided(&log, 1, 0, 1);
        assert!(
            !ab1.predicted_hit && !ab1.actual_none,
            "AB in pass 1 must miss and succeed: {ab1:?}"
        );
        clean(&log);
        let (_, _, bad) = run(n, mutant(Mutant::NoBumpFirst), &m, &ch, rule, Mode::Solve);
        assert!(
            false_hit_at(&bad, 1, 0, 1),
            "{n} threads: mutant NoBumpFirst must give a false hit on AB in pass 1: {:?}",
            bad.attempts
        );
    }
}

#[test]
fn uv9m_second_endpoint_bump_ac_refused_bc_commits_ac_succeeds_misses() {
    // mirrored: bands A=0 (bottom), C=2 (middle), B=1 (top): pairs AC (0,2) and BC (1,2); BC's SECOND endpoint is C
    let (m, ch) = bands(&[0, 2, 1]);
    let rule: &Rule = &|st, a, b| match (a, b) {
        (0, 2) => st[2] >= 1,
        _ => true,
    };
    for n in [1, 4] {
        let (_, _, log) = run(n, Cfg::default(), &m, &ch, rule, Mode::Solve);
        let ac0 = decided(&log, 0, 0, 2);
        assert!(
            ac0.actual_none && ac0.counts.accept_calls >= 1,
            "fixture: AC had a candidate and was refused: {ac0:?}"
        );
        assert!(
            !decided(&log, 0, 1, 2).actual_none,
            "fixture: BC committed in pass 0"
        );
        let ac1 = decided(&log, 1, 0, 2);
        assert!(
            !ac1.predicted_hit && !ac1.actual_none,
            "AC in pass 1 must miss and succeed: {ac1:?}"
        );
        clean(&log);
        let (_, _, bad) = run(n, mutant(Mutant::NoBumpSecond), &m, &ch, rule, Mode::Solve);
        assert!(
            false_hit_at(&bad, 1, 0, 2),
            "{n} threads: mutant NoBumpSecond must give a false hit on AC in pass 1: {:?}",
            bad.attempts
        );
    }
}

#[test]
fn uv9m_speculative_refusal_later_successful_misses() {
    // chain A=0,B=1,C=2,D=3 in one window (4 threads, window 8: the three pairs fit): AB commits; BC (refused on the old B) is deferred
    // and blocks C; CD is refused on the old C and deferred although C and D are unchanged. Window 1: BC commits, CD
    // is a (speculative) hit and deferred again. Window 2: CD on the changed C succeeds: the memo must miss.
    let (m, ch) = bands(&[0, 1, 2, 3]);
    let rule: &Rule = &|st, a, b| match (a, b) {
        (0, 1) => true,
        (1, 2) => st[1] >= 1,
        (2, 3) => st[2] >= 1,
        _ => false,
    };
    let (_, _, log) = run(4, Cfg::default(), &m, &ch, rule, Mode::Solve);
    let p0: Vec<&AttemptRec> = log.attempts.iter().filter(|r| r.pass == 0).collect();
    assert!(
        p0.iter()
            .any(|r| (r.a, r.b) == (1, 2) && r.blocked && r.actual_none && r.window == 0),
        "fixture: BC speculative None in window 0: {p0:?}"
    );
    let cd: Vec<&AttemptRec> = p0
        .iter()
        .copied()
        .filter(|r| (r.a, r.b) == (2, 3))
        .collect();
    assert!(
        cd.iter()
            .any(|r| r.blocked && r.predicted_hit && r.actual_none),
        "CD speculative hit consumed while deferred: {cd:?}"
    );
    let last = cd.last().expect("CD");
    assert!(
        !last.blocked && !last.actual_none && !last.predicted_hit,
        "CD later successful must miss: {last:?}"
    );
    let s = log.summary();
    assert!(s.hits_blocked >= 1);
    clean(&log);
    // erased stamps: the stored speculative None of CD predicts a hit on the changed C
    let (_, _, bad) = run(
        4,
        mutant(Mutant::KeyWithoutStamps),
        &m,
        &ch,
        rule,
        Mode::Solve,
    );
    assert!(
        false_hit_at(&bad, 0, 2, 3),
        "mutant KeyWithoutStamps must give a false hit on the later successful CD: {:?}",
        bad.attempts
    );
    // post-commit stamping: BC's speculative None (computed on the old B) stored under B's new generation
    let (_, _, bad) = run(
        4,
        mutant(Mutant::PostCommitStamp),
        &m,
        &ch,
        rule,
        Mode::Solve,
    );
    assert!(
        false_hit_at(&bad, 0, 1, 2),
        "mutant PostCommitStamp must give a false hit on BC (stored under B's new generation): {:?}",
        bad.attempts
    );
}

#[test]
fn uv9m_disjoint_edit_keeps_the_hit() {
    // A=0,B=1,C=2,D=3: AB and BC refused after evaluating both maps, CD commits (disjoint from AB). Pass 1: AB is a
    // hit with the same candidate trace and the two solves per accept call it would save; BC (C changed) misses.
    // NOT a witness of the 4 -> 3 corner case of GPT-UV9sr (no vertex here loses a third chart).
    let (m, ch) = bands(&[0, 1, 2, 3]);
    let rule: &Rule = &|_, a, b| (a, b) == (2, 3);
    for n in [1, 4] {
        let (_, _, log) = run(n, Cfg::default(), &m, &ch, rule, Mode::Solve);
        assert!(
            !decided(&log, 0, 2, 3).actual_none,
            "fixture: CD committed in pass 0"
        );
        let ab1 = decided(&log, 1, 0, 1);
        assert!(
            ab1.predicted_hit && ab1.actual_none && ab1.counts.accept_calls >= 1,
            "AB pass 1: {ab1:?}"
        );
        assert_eq!(ab1.counts.solves, 2 * ab1.counts.accept_calls);
        assert!(
            !decided(&log, 1, 1, 2).predicted_hit,
            "BC must miss after C changed"
        );
        let s = log.summary();
        assert!(
            s.would_save >= 2 && s.save_share.is_some_and(|x| x > 0.0),
            "{s:?}"
        );
        clean(&log);
    }
}

#[test]
fn uv9m_singleton_hit_costs_no_solve() {
    // A=0, B=1 and a singleton C=2 cut out of B's top row: BC stops at the size guard (no candidate, no callback, no
    // solve) on every visit; AB commits once. Pass 1: BC is a hit that would save nothing.
    let (m, mut ch) = bands(&[0, 1]);
    let f = 2 * ((N - 1) * N + N / 2) + 1; // upper-left triangle of the top row: one edge on the mesh border
    let i = ch[1].binary_search(&f).expect("top-row face in B");
    ch[1].remove(i);
    ch.push(vec![f]);
    let rule: &Rule = &|st, a, b| (a, b) == (0, 1) && st[0] == 0;
    for n in [1, 4] {
        let (_, _, log) = run(n, Cfg::default(), &m, &ch, rule, Mode::Solve);
        assert!(
            !decided(&log, 0, 0, 1).actual_none,
            "fixture: AB committed in pass 0"
        );
        let bc1 = decided(&log, 1, 1, 2);
        assert!(bc1.predicted_hit && bc1.actual_none, "BC pass 1: {bc1:?}");
        assert_eq!(
            (
                bc1.counts.candidates,
                bc1.counts.accept_calls,
                bc1.counts.solves
            ),
            (0, 0, 0)
        );
        clean(&log);
    }
}

#[test]
fn uv9m_all_refused_ends_after_one_pass() {
    // nothing commits: no second pass, so no hit; with solves the share is 0, without any solve it is N/A
    let (m, ch) = bands(&[0, 1, 2]);
    let rule: &Rule = &|_, _, _| false;
    for n in [1, 4] {
        let (k, _, log) = run(n, Cfg::default(), &m, &ch, rule, Mode::Solve);
        assert_eq!(k, 0);
        assert!(
            log.attempts.iter().all(|r| r.pass == 0 && !r.predicted_hit),
            "{:?}",
            log.attempts
        );
        let s = log.summary();
        assert!(s.solves > 0, "fixture: refused after evaluating maps");
        assert_eq!(s.save_share, Some(0.0));
        let (_, _, log) = run(n, Cfg::default(), &m, &ch, rule, Mode::Plain);
        let s = log.summary();
        assert_eq!(
            (s.solves, s.save_share),
            (0, None),
            "zero denominator must be N/A"
        );
    }
}

/// A labelled call over `ch` with its own bounds (`p`, `seam_deg`) and initial state (`st0`: the per-chart commit
/// counts, which the acceptance rule of this fixture reads). `label` false = an unlabelled call (must be unobserved).
fn cold_call(
    t: &Topo,
    ch: &[Vec<u32>],
    p: &BorderParams,
    seam_deg: f64,
    st0: &[u32],
    label: bool,
) -> usize {
    // AB (0,1) is refused until chart 1 has been changed; everything else is accepted
    let accept = |st: &Vec<u32>, a: u32, _: &[u32], b: u32, _: &[u32]| {
        ((a, b) != (0, 1) || st[1] >= 1).then_some(())
    };
    let mut c = ch.to_vec();
    let mut st = st0.to_vec();
    if label {
        shadow::label_next(Role::Standalone);
    }
    borders::straighten(
        t,
        &mut c,
        p,
        seam_deg,
        &mut st,
        &accept,
        &mut |st, a, b, ()| {
            st[a as usize] += 1;
            st[b as usize] += 1;
        },
    )
}

#[test]
fn uv9m_cold_calls_never_alias() {
    // five calls in one 1-thread session (no deferral) on the same charts, each labelled (observed) except the
    // unlabelled control, with other bounds (band_rings, passes, feature_weight, seam_deg) and another initial state
    // (a pin: chart 1 already changed, so AB is accepted at once). Each observed call starts with an empty table:
    // no first-pass hit although call 0 stored AB's refusal. The unlabelled call yields NO log.
    let (m, ch) = bands(&[0, 1, 2]);
    let t = Topo::build(&m);
    let p1 = params();
    let p2 = BorderParams {
        band_rings: 4,
        passes: 3,
        ..params()
    };
    let p3 = BorderParams {
        feature_weight: 2.0,
        ..params()
    };
    let ((), logs) = shadow::session(1, Cfg::default(), || {
        cold_call(&t, &ch, &p1, 40.0, &[0, 0, 0], true); // stores the AB refusal
        cold_call(&t, &ch, &p2, 40.0, &[0, 1, 0], true); // other bounds + pin: AB succeeds
        cold_call(&t, &ch, &p1, 40.0, &[0, 0, 0], false); // unlabelled control
        cold_call(&t, &ch, &p3, 20.0, &[0, 0, 0], true); // other weight and seam angle
        cold_call(&t, &ch, &p1, 40.0, &[0, 0, 0], true); // same as call 0 again
    });
    assert_eq!(logs.len(), 4, "the unlabelled call must leave no log");
    assert!(logs.iter().all(|l| l.role == Role::Standalone));
    assert!(
        logs[0]
            .attempts
            .iter()
            .any(|r| (r.a, r.b) == (0, 1) && r.actual_none && r.counts.accept_calls >= 1),
        "fixture: AB refused in call 0"
    );
    assert!(
        logs[1]
            .attempts
            .iter()
            .any(|r| r.pass == 0 && (r.a, r.b) == (0, 1) && !r.actual_none),
        "fixture: AB accepted in call 1 (pinned state)"
    );
    for (i, l) in logs.iter().enumerate() {
        assert!(
            l.attempts
                .iter()
                .filter(|r| r.pass == 0)
                .all(|r| !r.predicted_hit),
            "call {i}: first-pass hit = alias"
        );
        clean(l);
    }
}

#[test]
fn uv9m_unlabelled_call_is_inert() {
    // an unlabelled call inside a session allocates nothing, hashes nothing, counts nothing, logs nothing
    let (m, ch) = bands(&[0, 1, 2]);
    let t = Topo::build(&m);
    let ((inert, idle_before, idle_after, k), logs) = shadow::session(4, Cfg::default(), || {
        let idle_before = shadow::current_frame();
        let c = shadow::Call::begin(ch.len()); // no label
        let inert = c.is_inert();
        c.finish();
        let k = cold_call(&t, &ch, &params(), 40.0, &[0, 0, 0], false);
        (inert, idle_before, shadow::current_frame(), k)
    });
    assert!(inert, "an unlabelled Call must be inert (no memory)");
    assert!(k >= 1, "fixture: the unlabelled call re-routed something");
    assert!(logs.is_empty(), "unlabelled calls leave no log: {logs:?}");
    assert_eq!(idle_before, idle_after, "the counter frame is untouched");
    assert_eq!(idle_before.1.candidates, 0);
    // a labelled call OUTSIDE any session is inert too (no observation without a session tag)
    shadow::label_next(Role::Standalone);
    assert!(shadow::Call::begin(3).is_inert());
    // and the label was consumed by that call: the next unlabelled call is inert again
    assert!(shadow::Call::begin(3).is_inert());
}

#[test]
fn uv9m_generation_exhaustion_stops_the_shadow() {
    let (m, ch) = bands(&[0, 1, 2]);
    let rule: &Rule = &|st, a, b| match (a, b) {
        (0, 1) => st[1] >= 1,
        _ => true,
    };
    let (_, _, log) = run(
        1,
        Cfg {
            gen_start: u32::MAX,
            ..Default::default()
        },
        &m,
        &ch,
        rule,
        Mode::Solve,
    );
    let at = log.disabled_at.expect("the first commit overflows");
    assert!(log.attempts[at..].iter().all(|r| !r.predicted_hit));
    clean(&log);
}

#[test]
fn uv9m_key_budget_caps_the_table() {
    let (m, ch) = bands(&[0, 1, 2]);
    let rule: &Rule = &|_, _, _| false;
    let (_, _, log) = run(
        1,
        Cfg {
            cap: 1,
            ..Default::default()
        },
        &m,
        &ch,
        rule,
        Mode::Plain,
    );
    assert_eq!(log.peak_keys, 1);
    assert!(log.cap_refusals >= 1, "{log:?}");
}

#[test]
fn uv9m_frozen_callbacks_are_not_solves_and_not_disk_rejections() {
    // frozen-only: every accept call returns at once (callback, zero solves): denominator unmeasurable, N/A
    let (m, ch) = bands(&[0, 1, 2]);
    let rule: &Rule = &|_, _, _| true;
    let (k, _, log) = run(1, Cfg::default(), &m, &ch, rule, Mode::Frozen);
    let s = log.summary();
    assert_eq!(k, 0);
    assert!(s.accept_calls > 0, "fixture: callbacks happened: {s:?}");
    assert_eq!(s.frozen_calls, s.accept_calls);
    assert_eq!((s.solves, s.save_share), (0, None));
    assert!(shadow::check_solve_denominator(&log).is_err());
    // disk-rejected candidates never reach the callback; the summary keeps the three counts apart
    let rec = |candidates, accept_calls, frozen, solves| AttemptRec {
        pass: 0,
        window: 0,
        pi: 0,
        a: 0,
        b: 1,
        stamps: (0, 0),
        predicted_hit: false,
        stored_trace: None,
        actual_none: true,
        blocked: false,
        counts: shadow::Counts {
            candidates,
            accept_calls,
            solves,
            frozen,
            trace: 0,
        },
    };
    let log = CallLog {
        attempts: vec![rec(5, 2, 2, 0), rec(4, 1, 0, 2), rec(3, 0, 0, 0)],
        ..Default::default()
    };
    let s = log.summary();
    assert_eq!(
        (
            s.candidates,
            s.accept_calls,
            s.disk_rejected,
            s.frozen_calls,
            s.solves
        ),
        (12, 3, 9, 2, 2)
    );
    assert_eq!(shadow::check_solve_denominator(&log), Ok(2));
}

#[test]
fn uv9m_solve_denominator_control_missing_increment_is_red() {
    // independent denominator: accept calls are counted in borders.rs, solves in the caller. A callback that runs the
    // two solves without reporting them (the add_solves of mod.rs deleted) must fail the check; the reporting one
    // passes with solves == 2 * accept_calls > 0 (also over blocked attempts)
    let (m, ch) = bands(&[0, 1, 2]);
    let rule: &Rule = &|_, _, _| false;
    for n in [1, 4] {
        let (_, _, missing) = run(n, Cfg::default(), &m, &ch, rule, Mode::Plain);
        assert!(missing.summary().accept_calls > 0, "fixture: callbacks");
        assert!(
            shadow::check_solve_denominator(&missing).is_err(),
            "missing increment must be red"
        );
        let (_, _, ok) = run(n, Cfg::default(), &m, &ch, rule, Mode::Solve);
        let s = ok.summary();
        assert_eq!(shadow::check_solve_denominator(&ok), Ok(2 * s.accept_calls));
        assert!(s.solves > 0);
    }
}

#[test]
fn uv9m_paired_totals_sum_before_dividing_and_ignore_completion_order() {
    let row = |role, hits_solves: u32, solves: u32| {
        let rec = |hit: bool, solves| AttemptRec {
            pass: 1,
            window: 0,
            pi: 0,
            a: 0,
            b: 1,
            stamps: (0, 0),
            predicted_hit: hit,
            stored_trace: hit.then_some(7),
            actual_none: true,
            blocked: false,
            counts: shadow::Counts {
                accept_calls: solves / 2,
                solves,
                trace: 7,
                ..Default::default()
            },
        };
        let mut attempts = vec![rec(true, hits_solves)];
        if solves > hits_solves {
            attempts.push(rec(false, solves - hits_solves));
        }
        CallLog {
            role,
            attempts,
            ..Default::default()
        }
    };
    // wrap 2/4 = 0.5, default-under-cap 0/16 = 0: mean of ratios 0.25, ratio of totals 2/20 = 0.1
    let wrap = row(Role::Wrap, 2, 4);
    let def = row(Role::DefaultUnderCap, 0, 16);
    let want = [Role::Wrap, Role::DefaultUnderCap];
    for logs in [
        vec![wrap.clone(), def.clone()],
        vec![def.clone(), wrap.clone()],
    ] {
        let rows = shadow::rows_for(&logs, &want).expect("complete");
        let t = shadow::paired_totals(&rows);
        assert_eq!((t.would_save, t.solves), (2, 20));
        assert_eq!(t.share, Some(0.1));
    }
    // incomplete, duplicate and unexpected rows are errors, never silently dropped
    assert!(shadow::rows_for(std::slice::from_ref(&wrap), &want).is_err());
    assert!(shadow::rows_for(&[wrap.clone(), wrap.clone(), def.clone()], &want).is_err());
    let alone = row(Role::Standalone, 2, 4);
    assert!(shadow::rows_for(&[wrap.clone(), def.clone(), alone.clone()], &want).is_err());
    assert!(shadow::rows_for(&[alone], &[Role::Standalone]).is_ok());
    // zero summed denominator is N/A, not 0
    let none = row(Role::Wrap, 0, 0);
    let rows = shadow::rows_for(std::slice::from_ref(&none), &[Role::Wrap]).expect("row");
    assert_eq!(shadow::paired_totals(&rows).share, None);
}

#[test]
fn uv9m_unlabelled_attempt_nested_in_an_observed_attempt_is_off() {
    // GPT-UV9mfr blocker 1: rayon can run an unlabelled (segmentation) attempt on a thread whose observed final
    // attempt waits in a join. Deterministic same-thread version: inside an active labelled scope, an unlabelled
    // call's scope must switch the frame OFF (its candidate / accept / solve / frozen hooks count nothing), the outer
    // frame and trace must be unchanged after it, and the inner call leaves no log.
    let ((), logs) = shadow::session(1, Cfg::default(), || {
        shadow::label_next(Role::Standalone);
        let mut outer = shadow::Call::begin(4);
        assert!(!outer.is_inert(), "fixture: the labelled call is observed");
        outer.window_start(0, [(0u32, 1u32)].into_iter());
        {
            let _o = outer.scope(0, 1);
            shadow::note_candidate(&[1, 2], &[3]);
            shadow::note_accept_call();
            shadow::add_solves(2);
            let before = shadow::current_frame();
            assert!(before.0, "fixture: outer frame active");
            let inner = shadow::Call::begin(4); // no label: inert
            assert!(inner.is_inert());
            {
                let _i = inner.scope(2, 3);
                assert!(
                    !shadow::current_frame().0,
                    "an unlabelled attempt nested in an observed one must run with the frame OFF"
                );
                shadow::note_candidate(&[7], &[8, 9]);
                shadow::note_accept_call();
                shadow::add_solves(2);
                shadow::note_frozen();
            }
            assert_eq!(
                shadow::current_frame(),
                before,
                "outer frame and trace unchanged by the nested unlabelled attempt"
            );
            inner.finish();
        }
        outer.record(0, 0, 1, true, false);
        outer.window_end();
        outer.finish();
    });
    assert_eq!(logs.len(), 1, "the nested unlabelled call leaves no log");
    let c = logs[0].attempts[0].counts;
    assert_eq!(
        (c.candidates, c.accept_calls, c.solves, c.frozen),
        (1, 1, 2, 0),
        "only the outer attempt's own hooks counted"
    );
    // outside any attempt the frame is idle again
    let ((), _) = shadow::session(1, Cfg::default(), || {
        let idle = shadow::current_frame();
        let inert = shadow::Call::begin(2);
        {
            let _s = inert.scope(0, 1);
        }
        assert_eq!(shadow::current_frame(), idle);
    });
}

fn line(tag: &str, threads: usize, log: &CallLog) -> String {
    let s = log.summary();
    let f = |x: Option<f64>| x.map_or_else(|| "N/A".to_string(), |v| format!("{v:.4}"));
    format!(
        "UV9m\t{tag}\tthreads={threads}\trole={}\tcharts={}\tattempts={}\tblocked={}\tcandidates={}\tdisk_rejected={}\tfrozen={}\taccept_calls={}\tsolves={}\tsolves_blocked={}\thits={}\thits_blocked={}\twould_save={}\twould_save_nonblocked={}\tsave_share={}\thit_share={}\tfalse_hits={}\ttrace_mismatch={}\tpeak_keys={}\tpeak_capacity={}\tcap_refusals={}",
        log.role.name(), log.n_charts, s.attempts, s.blocked, s.candidates, s.disk_rejected, s.frozen_calls, s.accept_calls, s.solves, s.solves_blocked, s.hits, s.hits_blocked, s.would_save, s.would_save_nonblocked, f(s.save_share), f(s.hit_share), s.false_hits, s.trace_mismatch, s.peak_keys, s.peak_capacity, log.cap_refusals
    )
}

/// The final calls an unwrap with `p` makes (one per arm that runs a final pass): wrap with the cap runs both arms.
fn expected_roles(p: &UvParams) -> Vec<Role> {
    if p.wrap.on && p.wrap.cap_default && !p.stack.symmetric {
        vec![Role::Wrap, Role::DefaultUnderCap]
    } else if p.wrap.on {
        vec![Role::Wrap]
    } else {
        vec![Role::Standalone]
    }
}

fn uv_bits(uv: &[[f32; 2]]) -> Vec<[u32; 2]> {
    uv.iter()
        .map(|p| [p[0].to_bits(), p[1].to_bits()])
        .collect()
}

/// One gated width of a shadowed unwrap (GPT-UV9mfr blocker 2): the strict checks run on the very rows that are
/// reported, not on a separate preflight. Per row: clean (no false hit, no trace mismatch) and the independent solve
/// denominator `solves == 2 * (accept_calls - frozen)` (band off); a role in `require_live` must also have a positive
/// non-frozen callback count (an intentional zero control keeps solves 0 and share N/A). Err on any breach; the
/// caller prints nothing of a failed run.
type Width = (
    usize,
    Vec<(Role, shadow::Summary)>,
    shadow::Totals,
    Vec<String>,
);
fn gated_width(
    tag: &str,
    m: &TriMesh,
    p: &UvParams,
    n: usize,
    cfg: Cfg,
    require_live: &[Role],
    plain: &UvOut,
) -> std::result::Result<Width, String> {
    if p.border.final_band {
        return Err(format!(
            "{tag}: the denominator gate needs border.final_band off"
        ));
    }
    let want = expected_roles(p);
    let (o, logs) = shadow::session(n, cfg, || unwrap(m, p).expect("unwrap"));
    if uv_bits(&o.uv) != uv_bits(&plain.uv)
        || o.chart_of_face != plain.chart_of_face
        || o.report != plain.report
    {
        return Err(format!(
            "{tag} {n} threads: shadowed output differs from the unshadowed run"
        ));
    }
    let rows = shadow::rows_for(&logs, &want)
        .map_err(|e| format!("{tag} {n} threads: incomplete final rows: {e}"))?;
    let mut lines = Vec::new();
    for l in &rows {
        let s = l.summary();
        let who = format!("{tag} {n} threads {}", l.role.name());
        if s.false_hits != 0 || s.trace_mismatch != 0 {
            return Err(format!("{who}: false hits / trace mismatch {s:?}"));
        }
        let live = s.accept_calls.saturating_sub(s.frozen_calls);
        if s.solves != 2 * live {
            return Err(format!(
                "{who}: solves {} != 2 * (accept_calls {} - frozen {}) (missing or extra increment / callback)",
                s.solves, s.accept_calls, s.frozen_calls
            ));
        }
        if require_live.contains(&l.role) {
            shadow::check_solve_denominator(l).map_err(|e| format!("{who}: inconclusive: {e}"))?;
        } else if live == 0 && s.save_share.is_some() {
            return Err(format!("{who}: zero denominator must be N/A"));
        }
        lines.push(line(tag, n, l));
    }
    let totals = shadow::paired_totals(&rows);
    lines.push(format!(
        "UV9m\t{tag}\tthreads={n}\tTOTAL\troles={}\twould_save={}\tsolves={}\tshare={}",
        want.iter().map(|r| r.name()).collect::<Vec<_>>().join("+"),
        totals.would_save,
        totals.solves,
        totals
            .share
            .map_or_else(|| "N/A".to_string(), |v| format!("{v:.4}"))
    ));
    Ok((
        n,
        rows.iter().map(|l| (l.role, l.summary())).collect(),
        totals,
        lines,
    ))
}

/// (threads, per-row summaries by role, totals) of one gated width.
type Measured = (usize, Vec<(Role, shadow::Summary)>, shadow::Totals);

fn plain_unwrap(m: &TriMesh, p: &UvParams) -> UvOut {
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("pool")
        .install(|| unwrap(m, p).expect("unwrap"))
}

/// Shadowed unwraps at 1 and 4 threads, each gated by [`gated_width`] on its own reported rows; the TSV lines are
/// printed only after BOTH widths passed (no partial TSV of a failed run). Totals of an invocation add numerators and
/// denominators of its rows BEFORE dividing; with the cap the standalone default is not added again. The counts of a
/// SYNTHETIC fixture are no hit-rate claim, and none of this is a speed measurement.
fn shadow_unwrap(tag: &str, m: &TriMesh, p: &UvParams, require_live: &[Role]) -> Vec<Measured> {
    let plain = plain_unwrap(m, p);
    let mut out = Vec::new();
    let mut lines = Vec::new();
    for n in [1, 4] {
        let (n, rows, totals, l) = gated_width(tag, m, p, n, Cfg::default(), require_live, &plain)
            .unwrap_or_else(|e| panic!("{e}"));
        lines.extend(l);
        out.push((n, rows, totals));
    }
    for l in lines {
        eprintln!("{l}");
    }
    out
}

#[test]
fn uv9m_unwrap_final_pass_shadow_noisy_sphere() {
    // default unwrap (standalone): exactly one observed row (the segmentation call is unlabelled, so unobserved);
    // its reported rows at 1 AND 4 threads carry a positive independent denominator (band off): deleting the
    // add_solves(2) of uv/mod.rs turns this test red at either width
    let p = UvParams::default();
    assert!(!p.border.final_band && p.border.on_final && p.border.reroute);
    let m = noisy_sphere_with_handles(0);
    let res = shadow_unwrap("noisy_sphere_with_handles(0)", &m, &p, &[Role::Standalone]);
    assert_eq!(res.len(), 2);
    for (_, rows, totals) in &res {
        assert_eq!(rows.len(), 1);
        assert!(totals.solves > 0);
    }
}

#[test]
fn uv9m_wide_missing_increment_fails_the_reported_row_gate() {
    // negative control for GPT-UV9mfr blocker 2: an add_solves that is dropped ONLY at width > 1 (Cfg::
    // mute_wide_solves) passes the 1-thread gate but must fail the gate of the reported 4-thread rows
    let p = UvParams::default();
    let m = noisy_sphere_with_handles(0);
    let plain = plain_unwrap(&m, &p);
    let cfg = Cfg {
        mute_wide_solves: true,
        ..Default::default()
    };
    let req = [Role::Standalone];
    assert!(
        gated_width("mute", &m, &p, 1, cfg, &req, &plain).is_ok(),
        "width 1 is unaffected by the wide-only mute"
    );
    let e = gated_width("mute", &m, &p, 4, cfg, &req, &plain)
        .expect_err("4-only missing increment must be red");
    assert!(e.contains("solves"), "{e}");
    // and a capped (wrap) run: the mute at width 4 fails on its reported rows too
    let mut pw = UvParams::default();
    pw.wrap.on = true;
    let plain_w = plain_unwrap(&m, &pw);
    assert!(gated_width("mute:wrap", &m, &pw, 4, cfg, &[], &plain_w).is_err());
}

#[test]
fn uv9m_unwrap_wrap_arms_are_attributed_by_label() {
    // wrap + cap_default runs two arms side by side (the capped path; at width 4 both arms run in parallel): each row carries its own
    // role whichever finishes first. Rows are expected complete and unique, every reported row passes the strict
    // denominator consistency gate, and totals add both arms.
    let mut p = UvParams::default();
    p.wrap.on = true;
    assert!(p.wrap.cap_default, "fixture: cap_default is the default");
    let res = shadow_unwrap(
        "noisy_sphere_with_handles(0):wrap",
        &noisy_sphere_with_handles(0),
        &p,
        // the wrap arm's final call makes NO attempt on this fixture (lease 2: attempts 0): its row stays an
        // intentional zero (consistency-gated, share N/A); the default arm under the cap must be live
        &[Role::DefaultUnderCap],
    );
    for (_, rows, totals) in res {
        assert_eq!(rows.len(), 2);
        let sum: u64 = rows.iter().map(|(_, s)| s.solves).sum();
        assert_eq!(totals.solves, sum);
    }
}

/// Loads a mesh like `fymesher uv` does (attrs::load_attrs + io::validate).
fn load_like_cli(path: &std::path::Path) -> TriMesh {
    let (m, _) = crate::attrs::load_attrs(path)
        .unwrap_or_else(|e| panic!("cannot read '{}': {e}", path.display()));
    crate::io::validate(&m).unwrap_or_else(|e| panic!("'{}': {e}", path.display()));
    m
}

/// Bounded real-case runner (ignored; run only inside the plan of the hand-back): FYMESHER_UV9M_MESHES = ':'-separated
/// PUBLIC mesh paths (1 to 16; an empty or missing list FAILS), FYMESHER_UV9M_WRAP=0|1 (unset = 0): 1 adds the `--wrap`
/// arm (wrap.on; cap_default runs both arms, both final rows are required and summed before dividing). Prints one TSV
/// line per observed final call and thread count (1, 4) plus one TOTAL line, printed only after both widths passed.
/// Every REPORTED row must have a positive, consistent solve denominator (gated_width): zero solves is inconclusive
/// and fails; there is no separate preflight run.
#[test]
#[ignore]
fn uv9m_real_case_from_env() {
    let paths = std::env::var("FYMESHER_UV9M_MESHES").expect("FYMESHER_UV9M_MESHES");
    let list: Vec<&str> = paths.split(':').filter(|s| !s.is_empty()).collect();
    assert!(
        !list.is_empty(),
        "FYMESHER_UV9M_MESHES names no mesh: a public run needs at least one input"
    );
    assert!(
        list.len() <= 16,
        "at most 16 meshes per run, got {}",
        list.len()
    );
    let wrap = match std::env::var("FYMESHER_UV9M_WRAP").as_deref() {
        Err(_) | Ok("0") => false,
        Ok("1") => true,
        Ok(v) => panic!("FYMESHER_UV9M_WRAP must be 0 or 1, got {v:?}"),
    };
    for path in list {
        let path = std::path::Path::new(path);
        assert!(path.is_file(), "not a file: {}", path.display());
        let m = load_like_cli(path);
        let mut p = UvParams::default();
        p.wrap.on = wrap;
        let name = path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let tag = format!("{name}{}", if wrap { ":wrap" } else { ":default" });
        // every reported row (both widths, every expected role) passes the consistency gate; the default rows
        // (standalone, or the default arm under the cap) must carry a positive checked denominator. A wrap arm row
        // with no callback is reported as an intentional zero (share N/A), never as a 0 share.
        let req = [Role::Standalone, Role::DefaultUnderCap];
        shadow_unwrap(&tag, &m, &p, &req);
    }
}

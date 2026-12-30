//! FYM-G12 (goal G14): help completeness + snapshot of `fymesher --help` and of every subcommand's `--help`.
//!
//! The subcommand list is discovered from the help text itself (the "Commands:" section, recursively), never
//! hard-coded. The test fails when (a) a subcommand has an empty one-line description, (b) a flag / option / positional
//! argument has an empty prose description (even if clap appends `[default: ...]`), or (c) a help text differs from
//! the committed snapshot in `tests/snapshots/<path joined by __>.txt`.
//!
//! Refresh the snapshots on purpose (after an intended help-text change; review the diff before committing):
//!   FYMESHER_UPDATE_SNAPSHOTS=1 cargo test --locked -p fymesher-cli --test help_snapshot
//! A snapshot for a command that no longer exists is reported as stale (delete the file).

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::process::Command;

fn help_of(path: &[String]) -> String {
    let mut args: Vec<&str> = path.iter().map(String::as_str).collect();
    args.push("--help");
    let out = Command::new(env!("CARGO_BIN_EXE_fymesher")).args(&args).output().unwrap();
    assert!(out.status.success(), "`fymesher {}` failed: {}", args.join(" "), String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).unwrap()
}

fn indent(l: &str) -> usize {
    l.len() - l.trim_start().len()
}

/// Strip clap's auto-generated bracketed annotations (`[default: ...]`, `[possible values: ...]`, `[env: ...]`)
/// so a flag with no doc comment fails even when it declares a default value.
fn prose_desc(desc: &str) -> String {
    let mut s = desc.to_string();
    for prefix in ["[default:", "[possible values:", "[env:"] {
        while let Some(start) = s.find(prefix) {
            if let Some(rel_end) = s[start..].find(']') {
                s.replace_range(start..=start + rel_end, "");
            } else {
                break;
            }
        }
    }
    s.trim().to_string()
}

/// Entries of a help section (`Commands:`, `Options:`, `Arguments:`): (header line, description text).
/// In clap, command/argument headers and short+long options start at indent 2, while long-only options
/// align with the long column at indent 6 (`      --flag`); wrapped/multi-line descriptions sit deeper (indent >= 10).
fn section(help: &str, title: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    let mut inside = false;
    for l in help.lines() {
        if l == title {
            inside = true;
            continue;
        }
        if !inside {
            continue;
        }
        if l.trim().is_empty() {
            continue; // blank lines separate entries in the long layout
        }
        let ind = indent(l);
        if ind == 0 {
            break; // next section
        }
        let t = l.trim();
        let is_header = ind == 2 || (title == "Options:" && ind == 6 && t.starts_with('-'));
        if is_header {
            // `spec<2+ spaces>description` (compact layout) or `spec` alone with the description on the next lines
            out.push(match t.find("  ") {
                Some(i) => (t[..i].to_string(), t[i..].trim().to_string()),
                None => (t.to_string(), String::new()),
            });
        } else if let Some(last) = out.last_mut() {
            if !last.1.is_empty() {
                last.1.push(' '); // wrapped description
            }
            last.1.push_str(t);
        }
    }
    out
}

fn snapshot_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests").join("snapshots")
}

fn walk(path: Vec<String>, seen: &mut Vec<(Vec<String>, String)>) {
    let help = help_of(&path);
    let subs: Vec<String> = section(&help, "Commands:").into_iter().map(|(n, _)| n).filter(|n| n != "help").collect();
    seen.push((path.clone(), help));
    for s in subs {
        let mut p = path.clone();
        p.push(s);
        walk(p, seen);
    }
}

fn check_completeness(all: &[(Vec<String>, String)]) -> (usize, Vec<String>) {
    let mut problems: Vec<String> = Vec::new();
    let mut flags_walked = 0usize;
    for (path, help) in all {
        let name = if path.is_empty() { "fymesher".to_string() } else { format!("fymesher {}", path.join(" ")) };
        if help.lines().next().is_none_or(|l| l.trim().is_empty()) {
            problems.push(format!("{name}: help text has no description line"));
        }
        for (cmd, desc) in section(help, "Commands:") {
            if cmd != "help" && prose_desc(&desc).is_empty() {
                problems.push(format!("{name}: subcommand `{cmd}` has an empty description"));
            }
        }
        for (head, desc) in section(help, "Options:") {
            flags_walked += 1;
            if prose_desc(&desc).is_empty() {
                problems.push(format!("{name}: `{head}` (Options) has an empty description"));
            }
        }
        for (head, desc) in section(help, "Arguments:") {
            if prose_desc(&desc).is_empty() {
                problems.push(format!("{name}: `{head}` (Arguments) has an empty description"));
            }
        }
    }
    (flags_walked, problems)
}

#[test]
fn help_is_complete_and_matches_snapshots() {
    let mut all = Vec::new();
    walk(Vec::new(), &mut all);
    assert!(all.len() >= 19, "top-level help should list the subcommands: found {} help texts", all.len());

    let (flags_walked, problems) = check_completeness(&all);
    assert!(flags_walked >= 100, "expected to walk >= 100 CLI flags across subcommands, walked only {flags_walked}");
    assert!(problems.is_empty(), "incomplete help ({} problems):\n{}", problems.len(), problems.join("\n"));

    let dir = snapshot_dir();
    let update = std::env::var_os("FYMESHER_UPDATE_SNAPSHOTS").is_some();
    if update {
        std::fs::create_dir_all(&dir).unwrap();
    }
    let mut wanted: BTreeSet<String> = BTreeSet::new();
    let mut diffs: Vec<String> = Vec::new();
    for (path, help) in &all {
        let file = if path.is_empty() { "fymesher.txt".to_string() } else { format!("fymesher__{}.txt", path.join("__")) };
        wanted.insert(file.clone());
        let p = dir.join(&file);
        if update {
            std::fs::write(&p, help).unwrap();
            continue;
        }
        match std::fs::read_to_string(&p) {
            Ok(old) if old == *help => {}
            Ok(_) => diffs.push(format!("{file}: help text differs from the snapshot")),
            Err(_) => diffs.push(format!("{file}: no committed snapshot")),
        }
    }
    if !update {
        for e in std::fs::read_dir(&dir).unwrap() {
            let f = e.unwrap().file_name().to_string_lossy().to_string();
            if f.ends_with(".txt") && !wanted.contains(&f) {
                diffs.push(format!("{f}: stale snapshot (no such command any more)"));
            }
        }
    }
    assert!(
        diffs.is_empty(),
        "{}\nIf the help change is intended, refresh with:\n  FYMESHER_UPDATE_SNAPSHOTS=1 cargo test --locked -p fymesher-cli --test help_snapshot",
        diffs.join("\n")
    );
}

#[test]
fn subcommand_less_run_matches_top_level_help_and_walks_all() {
    // Bare invocation (no subcommand): clap exits 2 and prints top-level usage + Commands to stderr.
    let bare = Command::new(env!("CARGO_BIN_EXE_fymesher")).output().unwrap();
    assert_eq!(bare.status.code(), Some(2), "bare `fymesher` should exit 2, got {:?}", bare.status.code());
    let bare_err = String::from_utf8(bare.stderr).unwrap();
    // FYM-P1: the global `--progress` option shows as `[OPTIONS]`
    assert!(bare_err.contains("Usage: fymesher [OPTIONS] <COMMAND>"), "bare invocation missing Usage:\n{bare_err}");
    let bare_subs: Vec<String> = section(&bare_err, "Commands:")
        .into_iter()
        .map(|(n, _)| n)
        .filter(|n| n != "help")
        .collect();

    // Top-level `--help` discovery (no hard-coded subcommand list).
    let top_help = help_of(&[]);
    // E4: the no-argument banner must match `--help`'s description line, and `--help` documents exit codes 2, 3 and 4.
    assert_eq!(
        bare_err.lines().next(),
        top_help.lines().next(),
        "bare banner != `--help` description line:\nbare: {bare_err}\nhelp: {top_help}"
    );
    assert!(
        top_help.contains("exit 3") && top_help.contains("watertight") && top_help.contains("exit 4") && top_help.contains("budget"),
        "`--help` must document exit codes 3 (watertight) and 4 (budget):\n{top_help}"
    );
    let top_subs: Vec<String> = section(&top_help, "Commands:")
        .into_iter()
        .map(|(n, _)| n)
        .filter(|n| n != "help")
        .collect();
    assert!(!top_subs.is_empty(), "top-level --help must list subcommands");
    assert_eq!(bare_subs, top_subs, "bare invocation Commands: must match `fymesher --help`");

    // Walk every subcommand discovered from top-level help and verify every flag has a non-empty description.
    let mut walked = Vec::new();
    walk(Vec::new(), &mut walked);
    let walked_subs: Vec<String> = walked
        .iter()
        .filter(|(p, _)| p.len() == 1)
        .map(|(p, _)| p[0].clone())
        .collect();
    assert_eq!(walked_subs, top_subs, "walked subcommands must exactly match `fymesher --help`");

    let (flags_walked, problems) = check_completeness(&walked);
    assert!(flags_walked >= 100, "expected >= 100 flags walked, got {flags_walked}");
    assert!(problems.is_empty(), "incomplete help ({} problems):\n{}", problems.len(), problems.join("\n"));
    eprintln!("HELP_WALK subcommands={} ({}) flags={}", walked_subs.len(), walked_subs.join(", "), flags_walked);
}

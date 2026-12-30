//! Upper bounds of the count and size flags (`docs/API.md` section "Bounds"). The pure limits and validators live in
//! [`fymesher_core::bounds`] (FYM-L1b-3 N1: modules and drivers enforce the same bounds directly); this file re-exports
//! them and provides the clap `Count` value parser for CLI integer flags.

#[allow(unused_imports)]
pub use fymesher_core::bounds::*;

/// Value parser for an integer count flag in `lo..=hi`: `--samples 99999999999 is above the maximum 100000000 (...)`.
/// `why` says what the bound protects (shown with the error).
#[derive(Clone)]
pub struct Count {
    lo: u64,
    hi: u64,
    why: &'static str,
}

pub fn count(lo: u64, hi: u64, why: &'static str) -> Count {
    Count { lo, hi, why }
}

impl clap::builder::TypedValueParser for Count {
    type Value = usize;
    fn parse_ref(&self, _cmd: &clap::Command, arg: Option<&clap::Arg>, value: &std::ffi::OsStr) -> Result<usize, clap::Error> {
        let flag = arg.and_then(|a| a.get_long()).map(|l| format!("--{l}")).unwrap_or_else(|| "value".to_string());
        let v = value.to_string_lossy();
        let t = v.trim();
        let bad = |m: String| clap::Error::raw(clap::error::ErrorKind::ValueValidation, m);
        let low = || {
            if self.lo == 1 {
                bad(format!("{flag} must be a positive integer (>= 1), got '{v}'"))
            } else {
                bad(format!("{flag} must be an integer >= {}, got '{v}'", self.lo))
            }
        };
        let high = || bad(format!("{flag} {t} is above the maximum {} ({})", self.hi, self.why));
        let digits = t.strip_prefix(['+', '-']).unwrap_or(t);
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return Err(bad(format!("{flag} expects an integer, got '{v}'")));
        }
        match t.parse::<i128>() {
            Ok(n) if n < self.lo as i128 => Err(low()),
            Ok(n) if n > self.hi as i128 => Err(high()),
            Ok(n) => Ok(n as usize),
            // more digits than i128 holds
            Err(_) if t.starts_with('-') => Err(low()),
            Err(_) => Err(high()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn up3_rounds_up_so_the_shown_minimum_is_accepted() {
        for x in [1.234_567e-4, 0.999_99, 9.999_1e-7, 3.0, 1.0e-300, 0.012_345] {
            let s = up3(x);
            let back: f64 = s.parse().unwrap();
            assert!(back >= x, "{x} -> {s} ({back}) is below");
            assert!(back <= x * 1.011, "{x} -> {s} ({back}) rounds up too far");
        }
        assert_eq!(up3(1.234_567e-4), "1.24e-4");
        assert_eq!(up3(0.999_99), "1.00e0");
    }
}

#[cfg(test)]
mod params_tests {
    use super::*;
    use fymesher_core as c;

    fn int_fields(p: &str, v: &serde_json::Value, out: &mut Vec<String>) {
        match v {
            serde_json::Value::Object(m) => m.iter().for_each(|(k, x)| int_fields(&format!("{p}.{k}"), x, out)),
            serde_json::Value::Number(n) if !n.is_f64() => out.push(p.rsplit('.').next().unwrap().to_string()),
            _ => {}
        }
    }

    #[test]
    fn every_count_field_is_bounded_or_justified() {
        let mut keys = Vec::new();
        for v in [
            serde_json::to_value(c::clean::CleanParams::default()).unwrap(),
            serde_json::to_value(c::field::FieldParams::default()).unwrap(),
            serde_json::to_value(c::decimate::WorkParams::default()).unwrap(),
            serde_json::to_value(c::quad::guided::GuideParams::default()).unwrap(),
            serde_json::to_value(c::quad::QuadParams::default()).unwrap(),
            serde_json::to_value(c::features::VotingParams::default()).unwrap(),
        ] {
            int_fields("", &v, &mut keys);
        }
        #[cfg(feature = "route-b")]
        int_fields("", &serde_json::to_value(fymesher_quadwild::RouteBParams::default()).unwrap(), &mut keys);
        keys.sort();
        keys.dedup();
        assert!(keys.len() > 60, "the walk found {} keys", keys.len());
        for k in &keys {
            let b = PARAM_BOUNDS.iter().any(|(n, _, _)| n == k);
            let u = UNBOUNDED.iter().any(|(n, _)| n == k);
            assert!(b != u, "count field '{k}' must be in exactly one of PARAM_BOUNDS / UNBOUNDED (bounded: {b}, justified: {u})");
        }
    }

    /// `{"a":{"b":n}}` for the path "a.b".
    fn nested(path: &str, n: serde_json::Value) -> serde_json::Value {
        path.rsplit('.').fold(n, |v, k| serde_json::json!({ k: v }))
    }

    #[test]
    fn at_the_bound_ok_one_above_refused() {
        // every table entry, on a struct that holds it: the bound is accepted, bound+1 is an error naming the field
        for (k, max, _) in PARAM_BOUNDS {
            let one = |n: u64| check_params_value("--params", &nested(k, serde_json::json!(n)));
            assert!(one(*max).is_ok(), "{k} at {max}");
            let e = one(max + 1).unwrap_err().to_string();
            assert!(e.contains(k) && e.contains("--params") && !e.contains('\n'), "{k}: {e}");
        }
        // refit.rounds has its own bound, the leaf `rounds` keeps 1000
        assert!(check_params_value("--params", &serde_json::json!({"refit": {"rounds": 300}, "rounds": 1000})).is_ok());
        assert!(check_params_value("--params", &serde_json::json!({"refit": {"rounds": 301}})).is_err());
        // a dotted key matches the end of a deeper path too; a parent that only ends in the same letters does not
        assert!(check_params_value("--params", &serde_json::json!({"a": {"refit": {"rounds": 301}}})).is_err());
        assert!(check_params_value("--params", &serde_json::json!({"xrefit": {"rounds": 1000}})).is_ok());
        // lower bounds: the minimum is accepted, minimum-1 is an error naming the field
        for (k, min, _) in PARAM_MINS {
            let one = |n: u64| check_params_value("--params", &nested(k, serde_json::json!(n)));
            assert!(one(*min).is_ok(), "{k} at {min}");
            let e = one(min - 1).unwrap_err().to_string();
            assert!(e.contains(k) && e.contains("below the minimum") && !e.contains('\n'), "{k}: {e}");
        }
        for k in PARAM_NONEMPTY_LISTS {
            assert!(check_params_value("--params", &serde_json::json!({ *k: [1.0] })).is_ok());
            assert!(check_params_value("--params", &serde_json::json!({ *k: [] })).unwrap_err().to_string().contains(k));
        }
        for k in PARAM_FACTOR_LISTS {
            assert!(check_params_value("--params", &serde_json::json!({ *k: [MIN_FACTOR, 1.0, -1.0, MAX_FACTOR, -MAX_FACTOR, -MIN_FACTOR] })).is_ok());
            for bad in [[0.0], [-0.0], [5e-324], [1e-310], [1e-300], [0.99e-6], [1.01e6], [-1.01e6]] {
                let e = check_params_value("--params", &serde_json::json!({ *k: [1.0, bad[0]] })).unwrap_err().to_string();
                assert!(e.contains(k) && e.contains("<= abs(entry) <=") && !e.contains('\n'), "{k}: {e}");
            }
        }
        for k in PARAM_LISTS {
            let l = |n: usize| serde_json::json!({ *k: vec![1.0; n] });
            assert!(check_params_value("--params", &l(MAX_LIST)).is_ok());
            assert!(check_params_value("--params", &l(MAX_LIST + 1)).unwrap_err().to_string().contains(k));
        }
    }

    #[test]
    fn defaults_pass() {
        check_params("--params", &c::clean::CleanParams::default()).unwrap();
        check_params("--params", &c::field::FieldParams::default()).unwrap();
        check_params("--work", &c::decimate::WorkParams::default()).unwrap();
        check_params("--params", &c::quad::guided::GuideParams::default()).unwrap();
        check_params("--params", &c::quad::QuadParams::default()).unwrap();
        check_params("--params", &c::features::VotingParams::default()).unwrap();
        #[cfg(feature = "route-b")]
        check_params("--rb-params", &fymesher_quadwild::RouteBParams::default()).unwrap();
    }

    /// docs/API.md's JSON-fields table names every PARAM_BOUNDS key (exactly, as `a.key`, or by a `*_x` / `x_*`
    /// pattern) and the row shows that key's bound: a changed constant or a new field without a doc row fails.
    #[test]
    fn api_md_param_rows_match_param_bounds() {
        let api = include_str!("../../../docs/API.md");
        let sec = &api[api.find("| fields | bound | why |").expect("API.md JSON-fields table")..];
        let rows: Vec<(Vec<String>, String)> = sec
            .lines()
            .skip(2)
            .take_while(|l| l.trim_start().starts_with('|'))
            .map(|l| {
                let c: Vec<&str> = l.trim().trim_matches('|').split('|').map(str::trim).collect();
                let names = c[0].split('`').skip(1).step_by(2).map(str::to_string).collect();
                (names, c[1].to_string())
            })
            .collect();
        let hit = |pat: &str, k: &str| {
            pat == k || pat.strip_prefix('*').is_some_and(|s| k.ends_with(s)) || pat.strip_suffix('*').is_some_and(|s| k.starts_with(s))
        };
        let rows_of = |k: &str| -> Vec<&String> {
            let exact: Vec<&String> = rows.iter().filter(|(n, _)| n.iter().any(|p| hit(p, k))).map(|(_, b)| b).collect();
            if !exact.is_empty() {
                return exact;
            }
            rows.iter().filter(|(n, _)| n.iter().any(|p| hit(p.rsplit('.').next().unwrap(), k))).map(|(_, b)| b).collect()
        };
        let shown = |m: u64| if m == MAX_SAMPLES { "5e7".to_string() } else { m.to_string() };
        let has = |b: &str, op: &str, n: &str| {
            let pat = format!("{op} {n}");
            b.match_indices(&pat).any(|(i, _)| !b[i + pat.len()..].starts_with(|c: char| c.is_ascii_alphanumeric() || c == '.'))
        };
        for (k, max, _) in PARAM_BOUNDS {
            let r = rows_of(k);
            assert!(!r.is_empty(), "API.md has no JSON-fields row for '{k}'");
            for b in r {
                assert!(has(b, "<=", &shown(*max)), "API.md row for '{k}' says '{b}', bounds.rs says {max}");
            }
        }
        for (k, min, _) in PARAM_MINS {
            let r = rows_of(k);
            assert!(!r.is_empty(), "API.md has no JSON-fields row for '{k}'");
            assert!(r.iter().any(|b| has(b, ">=", &min.to_string())), "API.md has no '>= {min}' for '{k}'");
        }
        for k in PARAM_NONEMPTY_LISTS {
            assert!(rows.iter().any(|(n, b)| n.iter().any(|p| p == k) && has(b, ">=", "1")), "API.md: '{k}' has no '>= 1 entry' in its row");
        }
        let tok = format!("{MIN_FACTOR:e} <= abs(entry) <= {MAX_FACTOR:e}");
        let whole = |b: &str| {
            b.match_indices(&tok).any(|(i, _)| {
                !b[..i].ends_with(|c: char| c.is_ascii_alphanumeric() || c == '.' || c == '-')
                    && !b[i + tok.len()..].starts_with(|c: char| c.is_ascii_alphanumeric() || c == '.')
            })
        };
        for k in PARAM_FACTOR_LISTS {
            assert!(rows.iter().any(|(n, b)| n.iter().any(|p| p == k) && whole(b)), "API.md: '{k}' has no '{tok}' in its row");
        }
        for (k, _) in UNBOUNDED {
            assert!(rows.iter().any(|(n, b)| b.contains("not bounded") && n.iter().any(|p| p == k)), "API.md: '{k}' not in the not-bounded row");
        }
    }

    #[test]
    fn faces_and_edge_bounds_accept_the_bound_itself() {
        assert!(check_faces("--budgets", 10_000_000, 1280).is_ok());
        assert!(check_faces("--budgets", 10_000_001, 1280).is_err());
        assert!(check_faces("--budgets", 20_000_000, 20_000_000).is_ok());
        assert!(check_faces("--budgets", 20_000_001, 20_000_000).is_err());
    }
}

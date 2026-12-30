//! Sparse symmetric positive definite solve (`faer` supernodal LLT) whose result does not depend on the thread count.
//!
//! `faer`'s convenience API (`sp_cholesky`, `Llt::solve`) takes its parallelism from `get_global_parallelism()`
//! (`faer-0.24.4/src/sparse/solvers.rs:106,226`), whose default is `Par::Rayon(rayon::current_num_threads())`.
//! Both supernodal factorization (`spicy_matmul`, `cholesky_in_place`) and solve (`matmul_with_conj`, which splits
//! `lhs`/`rhs` into `nthreads` chunks and sums partial columns when `size >= 256 * 256`,
//! `faer-0.24.4/src/linalg/matmul/mod.rs:773,892,997-1028`) receive that `par`, so floating-point addition order
//! follows the thread count (FYM-FIX341: `quad` wrote different quads and `uv` different report digits at 1 and 4
//! threads). Factorization and solve here run with `Par::Seq`: one fixed order, without touching `faer`'s process-wide
//! setting.

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::sparse::linalg::cholesky::{factorize_symbolic_cholesky, LltRef, SymbolicCholesky, SymmetricOrdering};
use faer::sparse::SparseColMatRef;
use faer::{Conj, Par, Side};

pub(crate) struct Llt {
    symbolic: SymbolicCholesky<usize>,
    values: Vec<f64>,
}

impl Llt {
    /// Factor `a`, of which only the lower triangle is read. Ordering and parameters are `sp_cholesky`'s defaults.
    pub(crate) fn new(a: SparseColMatRef<'_, usize, f64>) -> Result<Llt, String> {
        let symbolic = factorize_symbolic_cholesky(a.symbolic(), Side::Lower, SymmetricOrdering::Amd, Default::default())
            .map_err(|e| format!("{e:?}"))?;
        let mut values = Vec::new();
        values.try_reserve_exact(symbolic.len_val()).map_err(|_| "OutOfMemory".to_string())?;
        values.resize(symbolic.len_val(), 0.0f64);
        let mut mem = MemBuffer::try_new(symbolic.factorize_numeric_llt_scratch::<f64>(Par::Seq, Default::default()))
            .map_err(|_| "OutOfMemory".to_string())?;
        symbolic
            .factorize_numeric_llt::<f64>(&mut values, a, Side::Lower, Default::default(), Par::Seq, MemStack::new(&mut mem), Default::default())
            .map_err(|e| format!("{e:?}"))?;
        Ok(Llt { symbolic, values })
    }

    /// Solve A x = `rhs`, in place.
    pub(crate) fn solve_in_place(&self, rhs: &mut faer::Mat<f64>) {
        let mut mem = MemBuffer::new(self.symbolic.solve_in_place_scratch::<f64>(rhs.ncols(), Par::Seq));
        LltRef::new(&self.symbolic, &self.values).solve_in_place_with_conj(Conj::No, rhs.as_mut(), Par::Seq, MemStack::new(&mut mem));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::sparse::{SparseColMat, Triplet};

    /// A shifted 7-point Laplacian on an n x n x n grid with irrational weights, so that every sum rounds. Three
    /// dimensions give supernodes large enough for `faer`'s parallel kernels (a 2D grid of 90 000 unknowns does not).
    fn grid(n: usize) -> (SparseColMat<usize, f64>, faer::Mat<f64>) {
        let mut t = Vec::new();
        for i in 0..n * n * n {
            let w = |k: usize| 1.0 + 0.37 * ((i * 7 + k) as f64).sin().abs();
            let mut d = 4.0;
            for (k, step) in [1, n, n * n].into_iter().enumerate() {
                if (i / step) % n + 1 < n {
                    t.push(Triplet::new(i + step, i, -w(k)));
                    d += w(k);
                }
            }
            t.push(Triplet::new(i, i, d));
        }
        let a = SparseColMat::try_new_from_triplets(n * n * n, n * n * n, &t).unwrap();
        let b = faer::Mat::from_fn(n * n * n, 1, |i, _| (i as f64).cos());
        (a, b)
    }

    #[test]
    fn solution_bits_do_not_depend_on_the_thread_count() {
        let (a, b) = grid(32);
        let bits = |threads: usize| {
            rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
                let mut x = b.clone();
                Llt::new(a.as_ref()).unwrap().solve_in_place(&mut x);
                (0..x.ncols()).flat_map(|c| (0..x.nrows()).map(move |i| (i, c))).map(|(i, c)| x[(i, c)].to_bits()).collect::<Vec<u64>>()
            })
        };
        let one = bits(1);
        for threads in [2, 4, 8] {
            let other = bits(threads);
            let differ = one.iter().zip(&other).filter(|(a, b)| a != b).count();
            assert_eq!(differ, 0, "{threads} threads: {differ} of {} values differ from 1 thread", one.len());
        }
    }
}

# mitodrift 1.1.1

- Fix a crash on large datasets (e.g. ~20K cells x ~8.5K variants): per-node
  cache offsets of size `n * C * L` overflowed 32-bit integers; all such
  offsets now use 64-bit arithmetic.
- Cut MCMC memory roughly 3-4x. All chains (and all MC3 temperatures) now
  share one immutable copy of the emission probabilities and tip messages;
  each chain's cache stores only internal-node messages; and the samplers,
  ML scorer and EM E-step read `logP` in place instead of copying it.
- Return memory freed by each pipeline stage (EM, model setup, ML) to the
  operating system, so a stage's peak no longer stays resident under MCMC.
- Results are unchanged: sampler traces, MC3 swap statistics, likelihoods
  and EM fits are bit-identical to 1.1.0 for the same inputs and seeds.

# mitodrift 1.0.2

- Initial public release.
- Add opt-in Metropolis-coupled MCMC (MC3) with persistent heated states,
  adjacent-temperature swaps, checkpoint/resume support, and swap diagnostics.
- Make native linking portable across Linux and macOS by using R's standard
  BLAS/LAPACK/Fortran linker variables.
- Qualify data.table helpers so the package works without attaching data.table.
- Accumulate ASDSF clade counts incrementally across MCMC batches instead of
  rescanning the full trace at every convergence check.
- Add configurable MCMC persistence cadence through `checkpoint_every` and
  `--tree_mcmc_checkpoint_every`; final traces are always persisted.
- Cache internal-edge ordinal lookup in the NNI proposal engine.
- Treat `conv_thres` as the sole stopping condition in convergence mode;
  `max_iter` only controls fixed-iteration runs.
- Update MC3 ensemble-temperature pairs concurrently with a flattened
  `RcppParallel` schedule and independent per-pair RNG streams; add
  `mc3_ncores` to use the additional allocated CPUs.

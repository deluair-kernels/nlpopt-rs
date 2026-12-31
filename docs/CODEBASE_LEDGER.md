# Codebase ledger

## Verified 2026-12-30

`crates/nlpopt-core/src/lib.rs` validates finite starting points, bound dimensions and option ranges before dispatch. All callbacks use f64. The Jacobian stores zero-based (constraint, variable, value) entries. The Hessian stores the lower triangle of the Lagrangian. Equalities precede nonnegative inequalities. Variable bounds are separate.

| Module | Computation | Absolute stopping residual |
| --- | --- | --- |
| `ip.rs` | Slack barrier, filter and correction, restoration, sparse LDLᵀ with inertia checks and refinement | Maximum stationarity, slack feasibility and complementarity error |
| `box_solver.rs` | Breakpoint search, compact BFGS and reduced Newton system | Infinity norm of the projected gradient mapping |
| `sqp.rs` | Cholesky transformation, active-set projection, elastic fallback, damped BFGS | Maximum projected stationarity, violation and inequality complementarity error |
| `trust.rs` | Symmetric sparse product and reusable truncated CG workspace | Gradient infinity norm |

`crates/nlpopt-cli/src/main.rs` runs Rosenbrock problems. `src/bin/kernel.rs` times the inner CG solve. The reference implementations and raw measurements live under `benchmarks/`.

## Local test receipt, 2026-12-30

`scripts/verify.sh` exited 0 on Apple M5 Max. Formatting, Clippy with warnings denied, 16 release tests, the README example and the workflow exclusion check passed. Tests exercise indefinite sparse fill, curved constraints, restoration, active and fixed variables, history rollover, dependent rows, inconsistent linearizations, negative curvature and radius truncation.

All four CLI solutions agreed with SciPy within 2e−6 per coordinate. The kernel passed exact Rust/C vector equality, exact four-way sum equality, common rounded-vector checksum and absolute residual checks. See [results.json](../benchmarks/results.json) for the inputs, versions, samples and residuals. The README example links a debug library because standalone Apple linkage rejected Rust release LTO bitcode.

## Scope limits, 2026-12-30

Natural-order sparse elimination can produce dense fill and has no numerical pivoting. Sparse buffers grow with new nonzero patterns. Dense SLSQP requires quadratic storage in the variable count. The benchmark measures one interior CG workload. Broader NLP suite performance and robustness remain unverified.

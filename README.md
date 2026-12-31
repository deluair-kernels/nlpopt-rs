# nlpopt-rs

Smooth nonlinear minimization in Rust with analytic derivatives. The core has no external dependencies. All methods share one problem interface and return a status, iterate, objective, iteration count and first-order residual.

## Choosing a method

| Method | Constraints | Step and globalization |
| --- | --- | --- |
| `InteriorPoint` | Equalities, inequalities, bounds | Primal-dual logarithmic barrier with a Wächter–Biegler-style filter, fraction-to-boundary steps, second-order correction and proximal Gauss–Newton restoration |
| `Lbfgsb` | Bounds | Generalized Cauchy point along the projected gradient path, compact limited-memory BFGS, free-variable Newton solve and weak Wolfe search |
| `Slsqp` | Equalities, inequalities, bounds | Kraft-style dense least-squares subproblems, active-set QR, elastic relaxation, damped BFGS and weighted L1 merit search |
| `TrustRegion` | Unconstrained | Steihaug–Toint Newton-CG, truncated at negative curvature or the trust boundary |

For inequalities $c_i(x) \ge 0$, the barrier minimizes $f(x)-\mu\sum_i\log s_i$ subject to $c_i(x)=s_i>0$ at feasibility. The filter compares barrier value and L1 constraint error. Sparse LDLᵀ factorization checks the KKT inertia and retries with diagonal shifts when necessary.

Newton-CG models $g^T p + p^T H p/2$ on $\|p\|_2 \le \Delta$. The actual-to-predicted decrease ratio controls acceptance and radius updates. The lower-level `CgWorkspace::step` accepts a matrix-vector product and reuses its buffers.

## Library

Add `nlpopt-core = { git = "https://github.com/deluair/nlpopt-rs" }` under Cargo's `[dependencies]`. This example minimizes squared distance to 2 over the interval [0, 1].

```rust
use nlpopt_core::{minimize, Method, Options, Problem, Status};

struct Distance;
impl Problem for Distance {
    fn objective(&self, x: &[f64], g: &mut [f64]) -> f64 {
        g[0] = 2.0 * (x[0] - 2.0);
        (x[0] - 2.0).powi(2)
    }
}

let result = minimize(&Distance, Method::Lbfgsb, vec![0.0],
                      &[0.0], &[1.0], Options::default());
assert_eq!(result.status, Status::Converged);
assert_eq!(result.x, [1.0]);
```

Use signed infinities for absent bounds. Return equality and inequality counts from `dimensions`. In `constraints`, write equality residuals first, then inequalities, and append zero-based Jacobian triplets. Both second-order solvers require `hessian` to return true and append the lower triangle of $\nabla^2(f+\lambda^T c)$. Inequality multipliers use the nonpositive sign convention. Buffers start empty and duplicate entries add.

## CLI

The CLI runs Rosenbrock examples. Supply an optional initial pair, defaulting to (0, 0). Output fields are status, iterations, objective, residual, x and y.

```sh
cargo run --release --bin nlpopt -- ip      # unit disk
cargo run --release --bin nlpopt -- slsqp   # unit disk
cargo run --release --bin nlpopt -- lbfgsb  # x <= 0.8
cargo run --release --bin nlpopt -- trust -1.2 1
```

## Kernel benchmark

[Measured samples and versions](benchmarks/results.json) on Apple M5 Max. Each median covers nine timed batches of 32 solves after two warmup batches. Times exclude compilation, process startup and output.

| Implementation | µs per solve | Time / Rust time |
| --- | ---: | ---: |
| rust | 141.49 | 1.000 |
| clang | 154.84 | 1.094 |
| numpy | 295.48 | 2.088 |
| scipy | 408.29 | 2.886 |

The system has 4,096 unknowns, tridiagonal coefficients (−1, 4, −1), unit right-hand side and absolute CG tolerance 1e−10. The solution lies inside radius 100. Rust and Clang use reusable storage, NumPy uses vector expressions and SciPy uses CSR CG. Rust fuses curvature and norm reductions. The C reference computes curvature separately. All sums match exactly. The verifier checks each coordinate to 1e−12, compares SHA-256 digests after rounding to ten decimal places and requires exact Rust/C vector equality.

Run `scripts/verify.sh` with Rust, rustfmt, Clippy, Clang and uv. It regenerates the JSON and prints updated table rows. Set `NLP_PYTHON` to reuse a Python environment with NumPy and SciPy. The timing covers only the CG kernel. Separate checks compare all four Rosenbrock solutions against SciPy.

## Limits

These are local solvers. First-order convergence can occur at a saddle, and a stall does not certify infeasibility. Scale variables and constraints before solving. The sparse factorization uses natural ordering without numerical pivoting, so fill and conditioning can limit problem size. The filter implementation tries one second-order correction per iteration. SLSQP stores dense matrices. L-BFGS-B accepts Armijo decrease at a feasible step limit. The CLI is a demonstration driver. Use the library for custom models.

[MIT license](LICENSE)

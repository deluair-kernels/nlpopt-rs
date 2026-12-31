"""Cross-check the four CLI solves and benchmark the interior CG step."""
import hashlib
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import scipy
from scipy import optimize, sparse

N = 4096
BATCH = 32
RUNS = 9
WARMUP = 2


def output(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def parity():
    records = {}
    for name, method in (("ip", "SLSQP"), ("slsqp", "SLSQP"),
                         ("trust", "trust-ncg"), ("lbfgsb", "L-BFGS-B")):
        status, it, value, res, *coords = output("target/release/nlpopt", name).split()
        assert status == "Converged" and float(res) <= 1e-7
        x = np.array(coords, dtype=float)
        kwargs = {}
        if name == "trust":
            kwargs["hess"] = optimize.rosen_hess
        elif name == "lbfgsb":
            kwargs["bounds"] = [(None, 0.8), (None, None)]
        else:
            kwargs["constraints"] = {"type": "ineq", "fun": lambda z: 1-z@z,
                                     "jac": lambda z: -2*z}
            assert x @ x <= 1 + 1e-7
        ref = optimize.minimize(optimize.rosen, np.zeros(2), method=method,
                                jac=optimize.rosen_der, tol=1e-11, **kwargs)
        assert ref.success, ref.message
        np.testing.assert_allclose(x, ref.x, atol=2e-6, rtol=0)
        np.testing.assert_allclose(float(value), optimize.rosen(x), atol=1e-13)
        records[name] = dict(x=x.tolist(), iterations=int(it), residual=float(res),
                             scipy_method=method, scipy_x=ref.x.tolist())
    return records


def native(path):
    data = np.array(output(path).split(), dtype=float)
    assert data.size == RUNS + N
    return data[:RUNS].tolist(), data[RUNS:]


def timed(solve):
    samples = []
    for i in range(WARMUP + RUNS):
        start = time.perf_counter_ns()
        for _ in range(BATCH):
            x = solve()
        elapsed = time.perf_counter_ns() - start
        if i >= WARMUP:
            samples.append(elapsed / BATCH)
    return samples, x


def main():
    solvers = parity()
    a = sparse.diags([-1., 4., -1.], [-1, 0, 1], shape=(N, N), format="csr")
    b = np.ones(N)

    def scipy_cg():
        x, info = sparse.linalg.cg(a, b, atol=1e-10, rtol=0.)
        assert info == 0
        return x

    def numpy_cg():
        x = np.zeros_like(b)
        r = b.copy()
        d = r.copy()
        rr = r @ r
        for _ in range(N):
            hd = 4*d
            hd[1:] -= d[:-1]
            hd[:-1] -= d[1:]
            curvature = d @ hd
            alpha = rr / curvature
            assert curvature > 0 and alpha*(2*(x@d) + alpha*(d@d)) < 10000 - x@x
            x += alpha*d
            r -= alpha*hd
            nxt = r @ r
            if np.sqrt(nxt) <= 1e-10:
                return x
            d = r + (nxt/rr)*d
            rr = nxt
        raise AssertionError("CG failed to converge")

    data = {"rust": native("target/release/kernel"), "clang": native("target/reference"),
            "numpy": timed(numpy_cg), "scipy": timed(scipy_cg)}
    metrics = {}
    for name, (samples, x) in data.items():
        residual = np.linalg.norm(a@x-b)
        assert residual <= 1.01e-10 and np.linalg.norm(x) < 100
        np.testing.assert_allclose(x, data["rust"][1], atol=1e-12, rtol=0)
        rounded = np.rint(x * 1e10).astype("<i8")
        metrics[name] = dict(samples_ns=samples, median_ns=statistics.median(samples),
                             sum=float(x.sum()), residual_l2=float(residual),
                             checksum=hashlib.sha256(rounded.tobytes()).hexdigest())
    np.testing.assert_array_equal(data["rust"][1], data["clang"][1])
    assert len({m["sum"] for m in metrics.values()}) == 1
    assert len({m["checksum"] for m in metrics.values()}) == 1
    for m in metrics.values():
        m["rust_speedup"] = m["median_ns"] / metrics["rust"]["median_ns"]
    cpu = (output("sysctl", "-n", "machdep.cpu.brand_string")
           if platform.system() == "Darwin" else platform.processor() or platform.machine())
    report = dict(kernel="tridiagonal (-1,4,-1) CG, rhs ones, radius 100, atol 1e-10",
                  n=N, runs=RUNS, warmup=WARMUP, batch=BATCH, host=platform.platform(),
                  cpu=cpu, rustc=output("rustc", "-V"), clang=output("clang", "--version").splitlines()[0],
                  python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                  checksum="SHA-256 of round(x * 1e10) as little-endian i64",
                  measurements=metrics, rosenbrock=solvers)
    Path("benchmarks/results.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    for name, m in metrics.items():
        print(f'| {name} | {m["median_ns"]/1000:.2f} | {m["rust_speedup"]:.3f} |')


if __name__ == "__main__":
    main()

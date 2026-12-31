use nlpopt_core::{CgStop, CgWorkspace};
use std::{hint::black_box, time::Instant};
const N: usize = 4096;
fn main() {
    let mut cg = CgWorkspace::new(N);
    let g = vec![-1.; N];
    let mut x = vec![0.; N];
    for run in 0..11 {
        let start = Instant::now();
        for _ in 0..32 {
            let stop = cg.step(black_box(&g), 100., 1e-10, &mut x, |v, w| {
                w[0] = 4. * v[0] - v[1];
                for i in 1..N - 1 {
                    w[i] = 4. * v[i] - v[i - 1] - v[i + 1];
                }
                w[N - 1] = 4. * v[N - 1] - v[N - 2];
            });
            assert_eq!(stop, CgStop::Residual);
            black_box(&x);
        }
        let elapsed = start.elapsed();
        if run >= 2 {
            println!("{}", elapsed.as_secs_f64() * 1e9 / 32.);
        }
    }
    for v in x {
        println!("{v:.17e}");
    }
}

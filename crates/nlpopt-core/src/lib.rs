//! Smooth nonlinear minimization. Constraint convention: equalities first,
//! followed by inequalities c(x) >= 0. Hessian of f + lambda^T c.
pub trait Problem {
    fn objective(&self, x: &[f64], gradient: &mut [f64]) -> f64;
    fn dimensions(&self) -> (usize, usize) {
        (0, 0)
    } // equality count, inequality count
    fn constraints(&self, _x: &[f64], _values: &mut [f64], _jacobian: &mut Sparse) {}
    fn hessian(&self, _x: &[f64], _lambda: &[f64], _lower: &mut Sparse) -> bool {
        false
    }
}
pub type Sparse = Vec<(usize, usize, f64)>;
#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub tol: f64,
    pub max_iter: usize,
    pub memory: usize,
    pub radius: f64,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            tol: 1e-7,
            max_iter: 500,
            memory: 10,
            radius: 1.,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Converged,
    MaxIterations,
    Stalled,
    InvalidInput,
    NonFinite,
    MissingHessian,
}
#[derive(Debug)]
pub struct Solution {
    pub x: Vec<f64>,
    pub value: f64,
    pub iterations: usize,
    pub status: Status,
    pub residual: f64,
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn inf(a: &[f64]) -> f64 {
    a.iter().fold(0f64, |m, x| m.max(x.abs()))
}

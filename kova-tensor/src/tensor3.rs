use crate::Matrix;

pub struct Tensor3 {
    batch: usize,
    time: usize,
    matrix: Matrix,
}

impl Tensor3 {
    pub fn new(batch: usize, time: usize, width: usize, data: Vec<f64>) -> Self {
        Self {
            batch,
            time,
            matrix: Matrix::new(batch * time, width, data),
        }
    }

    pub fn dimensions(&self) -> (usize, usize, usize) {
        (self.batch, self.time, self.matrix.dimensions().1)
    }

    pub fn get_at(&self, b: usize, t: usize, d: usize) -> f64 {
        assert!(b < self.batch && t < self.time);

        self.matrix.get_at(b * self.time + t, d)
    }

    pub fn as_matrix(&self) -> &Matrix {
        &self.matrix
    }
}

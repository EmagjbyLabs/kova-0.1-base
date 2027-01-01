pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Matrix {
    pub const fn new(rows: usize, cols: usize, data: Vec<f64>) -> Self {
        assert!(validate_matrix(rows, cols, data.len()));
        Self { rows, cols, data }
    }

    pub fn get_at(&self, row: usize, col: usize) -> f64 {
        assert!(self.is_within_bounds(row, col));
        self.data[to_index(row, col, self.cols)]
    }

    pub fn set_at(&mut self, row: usize, col: usize, to: f64) {
        assert!(self.is_within_bounds(row, col));
        self.data[to_index(row, col, self.cols)] = to;
    }

    pub fn dimensions(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    pub fn mul(&self, rhs: &Matrix) -> Matrix {
        assert!(self.cols == rhs.rows);
        let mut data: Vec<f64> = Vec::<f64>::with_capacity(self.rows * rhs.cols);

        for i in 0..self.rows {
            for j in 0..rhs.cols {
                let mut sum = 0f64;

                for k in 0..self.cols {
                    let a = self.data[to_index(i, k, self.cols)];
                    let b = rhs.data[to_index(k, j, rhs.cols)];

                    sum += a * b;
                }

                data.push(sum);
            }
        }

        Matrix::new(self.rows, rhs.cols, data)
    }

    pub fn tanh(&self) -> Matrix {
        let mut data = self.data.clone();
        data.iter_mut().for_each(|x| *x = x.tanh());

        Matrix::new(self.rows, self.cols, data)
    }

    pub fn add_bias(&self, bias: &Matrix) -> Matrix {
        assert_eq!(bias.rows, 1);
        assert_eq!(bias.cols, self.cols);
        let mut data = self.data.clone();
        data.iter_mut()
            .enumerate()
            .for_each(|(i, x)| *x += bias.data[i % bias.cols]);

        Matrix::new(self.rows, self.cols, data)
    }

    fn is_within_bounds(&self, row: usize, col: usize) -> bool {
        row < self.rows && col < self.cols
    }
}

const fn validate_matrix(rows: usize, cols: usize, data_len: usize) -> bool {
    data_len == rows * cols
}

fn to_index(row: usize, col: usize, width: usize) -> usize {
    row * width + col
}

#[cfg(test)]
mod tests {
    use super::Matrix;

    #[test]
    fn matrix_dimentions_are_correct() {
        let matrix = Matrix::new(2, 3, vec![0f64, 0f64, 0f64, 0f64, 0f64, 0f64]);
        assert_eq!(matrix.dimensions(), (2, 3));
    }

    #[test]
    fn row_and_col_indexing_works() {
        let matrix = Matrix::new(2, 3, vec![2f64, 6f64, 7f64, 2f64, 1f64, 4f64]);
        assert_eq!(matrix.get_at(0, 0), 2f64);
        assert_eq!(matrix.get_at(1, 2), 4f64);
        assert_eq!(matrix.get_at(0, 2), 7f64);
    }

    #[test]
    fn elements_can_be_modified() {
        let mut matrix = Matrix::new(2, 3, vec![2f64, 6f64, 7f64, 2f64, 1f64, 4f64]);
        assert_eq!(matrix.get_at(1, 2), 4f64);
        matrix.set_at(1, 2, 1.3f64);
        assert_eq!(matrix.get_at(1, 2), 1.3f64);
    }

    #[test]
    #[should_panic]
    fn illegal_dimentions_panic() {
        let matrix = Matrix::new(2, 3, vec![2f64, 6f64, 7f64, 2f64, 1f64, 4f64]);
        matrix.get_at(3, 3);
    }

    #[test]
    fn multiply_rectangular_matrices() {
        let a = Matrix::new(2, 3, vec![1., 2., 3., 4., 5., 6.]);
        let b = Matrix::new(3, 2, vec![7., 8., 9., 10., 11., 12.]);

        let result = a.mul(&b);

        assert_eq!(result.dimensions(), (2, 2));
        assert_eq!(result.data, vec![58., 64., 139., 154.]);
    }

    #[test]
    fn multiply_by_identity() {
        let a = Matrix::new(2, 2, vec![1., 2., 3., 4.]);
        let identity = Matrix::new(2, 2, vec![1., 0., 0., 1.]);

        assert_eq!(a.mul(&identity).data, a.data);
        assert_eq!(identity.mul(&a).data, a.data);
    }

    #[test]
    fn multiply_by_zero() {
        let a = Matrix::new(2, 2, vec![1., 2., 3., 4.]);
        let zero = Matrix::new(2, 2, vec![0.; 4]);

        assert_eq!(a.mul(&zero).data, vec![0.; 4]);
    }

    #[test]
    fn multiply_row_by_column() {
        let a = Matrix::new(1, 3, vec![1., 2., 3.]);
        let b = Matrix::new(3, 1, vec![4., 5., 6.]);

        let result = a.mul(&b);

        assert_eq!(result.dimensions(), (1, 1));
        assert_eq!(result.data, vec![32.]);
    }

    #[test]
    #[should_panic]
    fn incompatible_dimensions() {
        let a = Matrix::new(2, 3, vec![1.; 6]);
        let b = Matrix::new(2, 2, vec![1.; 4]);

        a.mul(&b);
    }
}

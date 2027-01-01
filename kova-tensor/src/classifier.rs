use crate::Matrix;

pub struct Classifier {
    w1: Matrix,
    b1: Matrix,
    w2: Matrix,
    b2: Matrix,
}

impl Classifier {
    pub const fn new(w1: Matrix, b1: Matrix, w2: Matrix, b2: Matrix) -> Self {
        Self { w1, b1, w2, b2 }
    }

    pub fn forward(&self, input: &Matrix) -> Matrix {
        input
            .mul(&self.w1)
            .add_bias(&self.b1)
            .tanh()
            .mul(&self.w2)
            .add_bias(&self.b2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_output_dimensions() {
        let classifier = Classifier::new(
            Matrix::new(3, 4, vec![0.1; 12]),
            Matrix::new(1, 4, vec![0.; 4]),
            Matrix::new(4, 2, vec![0.2; 8]),
            Matrix::new(1, 2, vec![0.; 2]),
        );

        let input = Matrix::new(5, 3, vec![1.; 15]);

        assert_eq!(classifier.forward(&input).dimensions(), (5, 2));
    }

    #[test]
    fn forward_zero_weights() {
        let classifier = Classifier::new(
            Matrix::new(2, 2, vec![0.; 4]),
            Matrix::new(1, 2, vec![0.; 2]),
            Matrix::new(2, 2, vec![0.; 4]),
            Matrix::new(1, 2, vec![0.; 2]),
        );

        let input = Matrix::new(1, 2, vec![5., 10.]);
        let output = classifier.forward(&input);

        assert_eq!(output.get_at(0, 0), 0.);
        assert_eq!(output.get_at(0, 1), 0.);
    }

    #[test]
    fn forward_output_bias() {
        let classifier = Classifier::new(
            Matrix::new(2, 2, vec![0.; 4]),
            Matrix::new(1, 2, vec![0.; 2]),
            Matrix::new(2, 2, vec![0.; 4]),
            Matrix::new(1, 2, vec![3., -2.]),
        );

        let input = Matrix::new(1, 2, vec![5., 10.]);
        let output = classifier.forward(&input);

        assert_eq!(output.get_at(0, 0), 3.);
        assert_eq!(output.get_at(0, 1), -2.);
    }

    #[test]
    fn forward_with_activation() {
        let classifier = Classifier::new(
            Matrix::new(1, 1, vec![2.]),
            Matrix::new(1, 1, vec![1.]),
            Matrix::new(1, 1, vec![3.]),
            Matrix::new(1, 1, vec![4.]),
        );

        let input = Matrix::new(1, 1, vec![1.]);
        let output = classifier.forward(&input);

        let expected = 3.0_f64.tanh() * 3. + 4.;

        assert!((output.get_at(0, 0) - expected).abs() < 1e-10);
    }
}

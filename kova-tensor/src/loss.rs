use crate::Matrix;

pub fn cross_entropy(logits: &Matrix, targets: &[usize]) -> f64 {
    let (rows, cols) = logits.dimensions();

    assert!(rows > 0 && cols > 0);
    assert_eq!(targets.len(), rows);

    let mut total_loss = 0f64;

    for (i, &target) in targets.iter().enumerate() {
        assert!(target < cols);

        let mut max = f64::NEG_INFINITY;

        for j in 0..cols {
            let curr = logits.get_at(i, j);

            if max < curr {
                max = curr;
            }
        }

        let mut sum = 0f64;

        for j in 0..cols {
            sum += (logits.get_at(i, j) - max).exp();
        }

        let correct_logit = logits.get_at(i, target);
        let loss = sum.ln() - (correct_logit - max);

        total_loss += loss;
    }

    total_loss / rows as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_logits() {
        let logits = Matrix::new(1, 3, vec![0., 0., 0.]);
        let loss = cross_entropy(&logits, &[0]);

        assert!((loss - 3.0_f64.ln()).abs() < 1e-10);
    }

    #[test]
    fn confident_correct_prediction() {
        let logits = Matrix::new(1, 3, vec![100., 0., 0.]);

        assert!(cross_entropy(&logits, &[0]) < 1e-10);
    }

    #[test]
    fn confident_wrong_prediction() {
        let logits = Matrix::new(1, 3, vec![100., 0., 0.]);

        assert!(cross_entropy(&logits, &[1]) > 99.);
    }

    #[test]
    fn large_logits_remain_stable() {
        let logits = Matrix::new(1, 3, vec![1000., 1000., 1000.]);
        let loss = cross_entropy(&logits, &[0]);

        assert!(loss.is_finite());
        assert!((loss - 3.0_f64.ln()).abs() < 1e-10);
    }

    #[test]
    fn shifting_logits_preserves_loss() {
        let a = Matrix::new(1, 3, vec![1., 2., 3.]);
        let b = Matrix::new(1, 3, vec![101., 102., 103.]);

        let difference = cross_entropy(&a, &[2]) - cross_entropy(&b, &[2]);

        assert!(difference.abs() < 1e-10);
    }

    #[test]
    fn batch_loss_is_mean() {
        let a = Matrix::new(1, 2, vec![2., 1.]);
        let b = Matrix::new(1, 2, vec![1., 3.]);
        let batch = Matrix::new(2, 2, vec![2., 1., 1., 3.]);

        let expected = (cross_entropy(&a, &[0]) + cross_entropy(&b, &[1])) / 2.;

        assert!((cross_entropy(&batch, &[0, 1]) - expected).abs() < 1e-10);
    }
}

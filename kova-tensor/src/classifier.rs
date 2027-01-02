use crate::{cross_entropy, Matrix};

pub struct Classifier {
    pub w1: Matrix,
    pub b1: Matrix,
    pub w2: Matrix,
    pub b2: Matrix,
}

impl Classifier {
    pub const fn new(w1: Matrix, b1: Matrix, w2: Matrix, b2: Matrix) -> Self {
        Self { w1, b1, w2, b2 }
    }

    pub fn train_step(&mut self, input: &Matrix, targets: &[usize], lr: f64) -> f64 {
        let logits = self.forward(input);
        let loss = cross_entropy(&logits, targets);
        let gradient = self.backward(input, targets);

        self.w1.apply_gradient(&gradient.dw1, lr);
        self.b1.apply_gradient(&gradient.db1, lr);
        self.w2.apply_gradient(&gradient.dw2, lr);
        self.b2.apply_gradient(&gradient.db2, lr);

        loss
    }

    pub fn forward(&self, input: &Matrix) -> Matrix {
        input
            .mul(&self.w1)
            .add_bias(&self.b1)
            .tanh()
            .mul(&self.w2)
            .add_bias(&self.b2)
    }

    pub fn backward(&self, input: &Matrix, targets: &[usize]) -> Gradients {
        let hidden = input.mul(&self.w1).add_bias(&self.b1).tanh();
        let logits = hidden.mul(&self.w2).add_bias(&self.b2);

        let mut dz = logits.softmax();

        let (rows, cols) = dz.dimensions();

        assert!(rows > 0 && cols > 0);
        assert_eq!(targets.len(), rows);

        for (i, &target) in targets.iter().enumerate() {
            assert!(target < cols);
            dz.set_at(i, target, dz.get_at(i, target) - 1.);
        }

        for i in 0..rows {
            for j in 0..cols {
                dz.set_at(i, j, dz.get_at(i, j) / rows as f64);
            }
        }

        let dw2 = hidden.transpose().mul(&dz);
        let db2 = dz.sum_rows();
        let dh = dz.mul(&self.w2.transpose());

        let da = dh.hadamard(&hidden.tanh_derivative());

        let dw1 = input.transpose().mul(&da);
        let db1 = da.sum_rows();

        Gradients::new(dw1, db1, dw2, db2)
    }
}

pub struct Gradients {
    pub dw1: Matrix,
    pub db1: Matrix,
    pub dw2: Matrix,
    pub db2: Matrix,
}

impl Gradients {
    pub const fn new(dw1: Matrix, db1: Matrix, dw2: Matrix, db2: Matrix) -> Self {
        Self { dw1, db1, dw2, db2 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cross_entropy;

    fn check_gradient(
        model: &mut Classifier,
        input: &Matrix,
        targets: &[usize],
        select: fn(&mut Classifier) -> &mut Matrix,
        gradient: &Matrix,
    ) {
        let epsilon = 1e-6;
        let (rows, cols) = select(model).dimensions();

        assert_eq!(gradient.dimensions(), (rows, cols));

        for i in 0..rows {
            for j in 0..cols {
                let original = select(model).get_at(i, j);

                select(model).set_at(i, j, original + epsilon);
                let plus = cross_entropy(&model.forward(input), targets);

                select(model).set_at(i, j, original - epsilon);
                let minus = cross_entropy(&model.forward(input), targets);

                select(model).set_at(i, j, original);

                let numerical = (plus - minus) / (2. * epsilon);
                let analytical = gradient.get_at(i, j);

                let tolerance = 1e-7 + 1e-5 * numerical.abs().max(analytical.abs());

                assert!(
                    (numerical - analytical).abs() <= tolerance,
                    "Gradient mismatch at ({i}, {j}): \
     numerical={numerical}, analytical={analytical}"
                );
            }
        }
    }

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

    #[test]
    fn backward_gradient_check() {
        let mut model = Classifier::new(
            Matrix::new(2, 3, vec![0.1, -0.2, 0.3, 0.4, 0.5, -0.6]),
            Matrix::new(1, 3, vec![0.1, -0.1, 0.2]),
            Matrix::new(3, 2, vec![0.3, -0.2, 0.1, 0.4, -0.5, 0.6]),
            Matrix::new(1, 2, vec![0.1, -0.2]),
        );

        let input = Matrix::new(3, 2, vec![1., 2., -1., 0.5, 0.3, -0.7]);
        let targets = [0, 1, 0];

        let g = model.backward(&input, &targets);

        check_gradient(&mut model, &input, &targets, |m| &mut m.w1, &g.dw1);
        check_gradient(&mut model, &input, &targets, |m| &mut m.b1, &g.db1);
        check_gradient(&mut model, &input, &targets, |m| &mut m.w2, &g.dw2);
        check_gradient(&mut model, &input, &targets, |m| &mut m.b2, &g.db2);
    }

    #[test]
    fn learn_xor() {
        let mut model = Classifier::new(
            Matrix::new(2, 4, vec![0.2, -0.3, 0.4, 0.1, -0.4, 0.5, 0.1, -0.2]),
            Matrix::new(1, 4, vec![0.1, -0.1, 0.05, -0.05]),
            Matrix::new(4, 2, vec![0.3, -0.2, -0.1, 0.4, 0.2, -0.3, -0.4, 0.1]),
            Matrix::new(1, 2, vec![0., 0.]),
        );

        let input = Matrix::new(4, 2, vec![0., 0., 0., 1., 1., 0., 1., 1.]);

        let targets = [0, 1, 1, 0];

        for epoch in 0..5000 {
            let loss = model.train_step(&input, &targets, 0.1);

            if epoch % 500 == 0 {
                println!("Epoch {epoch}: loss = {loss:.6}");
            }
        }

        let output = model.forward(&input).softmax();

        for (i, &target) in targets.iter().enumerate() {
            let p0 = output.get_at(i, 0);
            let p1 = output.get_at(i, 1);

            let prediction = usize::from(p1 > p0);

            println!("Expected: {target}, Predicted: {prediction}");

            assert_eq!(prediction, target);
        }

        let final_loss = cross_entropy(&model.forward(&input), &targets);
        println!("Final loss: {final_loss:.6}");
    }
}

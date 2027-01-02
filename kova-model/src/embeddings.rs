use crate::ModelConfig;
use kova_tensor::{Matrix, Tensor3};
use kova_tokenizer::TokenId;

pub struct Embeddings {
    token_table: Matrix,
    position_table: Matrix,
}

impl Embeddings {
    pub fn new(config: &ModelConfig, token_table: Matrix, position_table: Matrix) -> Self {
        assert_eq!(
            token_table.dimensions(),
            (config.vocab_size, config.d_model)
        );

        assert_eq!(
            position_table.dimensions(),
            (config.context_len, config.d_model)
        );

        Self {
            token_table,
            position_table,
        }
    }

    pub fn forward(&self, batch: &[Vec<TokenId>]) -> Tensor3 {
        assert!(!batch.is_empty());

        let time = batch[0].len();
        let (vocab_size, width) = self.token_table.dimensions();
        let (context_len, _) = self.position_table.dimensions();

        assert!(time <= context_len);
        assert!(batch.iter().all(|sequence| sequence.len() == time));

        let mut data = Vec::with_capacity(batch.len() * time * width);

        for sequence in batch {
            for (position, &token) in sequence.iter().enumerate() {
                let token = token as usize;
                assert!(token < vocab_size);

                for d in 0..width {
                    let token_value = self.token_table.get_at(token, d);
                    let pos_value = self.position_table.get_at(position, d);

                    data.push(token_value + pos_value);
                }
            }
        }

        Tensor3::new(batch.len(), time, width, data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Embeddings {
        let config = ModelConfig::new(3, 3, 2, 1);

        let token_table = Matrix::new(3, 2, vec![1., 2., 3., 4., 5., 6.]);

        let position_table = Matrix::new(3, 2, vec![10., 20., 30., 40., 50., 60.]);

        Embeddings::new(&config, token_table, position_table)
    }

    #[test]
    fn embedding_lookup() {
        let embeddings = fixture();

        let output = embeddings.forward(&[vec![1, 1, 2], vec![2, 0, 1]]);

        assert_eq!(output.dimensions(), (2, 3, 2));

        let expected = [
            [[13., 24.], [33., 44.], [55., 66.]],
            [[15., 26.], [31., 42.], [53., 64.]],
        ];

        for (b, batch) in expected.iter().enumerate() {
            for (t, token) in batch.iter().enumerate() {
                for (d, &value) in token.iter().enumerate() {
                    assert_eq!(output.get_at(b, t, d), value);
                }
            }
        }
    }

    #[test]
    #[should_panic]
    fn rejects_invalid_token() {
        fixture().forward(&[vec![3]]);
    }

    #[test]
    #[should_panic]
    fn rejects_overlong_sequence() {
        fixture().forward(&[vec![0, 1, 2, 0]]);
    }

    #[test]
    #[should_panic]
    fn rejects_unequal_sequence_lengths() {
        fixture().forward(&[vec![0, 1], vec![2]]);
    }
}

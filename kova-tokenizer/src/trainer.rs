use std::collections::HashMap;

use crate::{
    model::{BpeModel, Merge},
    Pair, TokenId,
};

pub struct BpeTrainer {
    vocab_cap: usize,
    min_frequency: usize,
}

impl BpeTrainer {
    pub const fn new(vocab_cap: usize, min_frequency: usize) -> Self {
        assert!(vocab_cap >= 256);
        assert!(min_frequency > 0);

        Self {
            vocab_cap,
            min_frequency,
        }
    }

    pub fn train(&self, documents: &[Vec<u8>]) -> BpeModel {
        assert!(self.vocab_cap >= 256);

        let mut vocab: Vec<Vec<u8>> = (0..=255u8).map(|byte| vec![byte]).collect();

        let mut merges = Vec::new();

        let mut documents: Vec<Vec<TokenId>> = documents
            .iter()
            .map(|doc| doc.iter().map(|&b| TokenId::from(b)).collect())
            .collect();

        while vocab.len() < self.vocab_cap {
            let counts = count_pairs(&documents);

            let Some(pair) = best_pair(&counts, self.min_frequency) else {
                break;
            };

            let token_id = TokenId::try_from(vocab.len()).unwrap();

            let mut token = vocab[pair.0 as usize].clone();
            token.extend_from_slice(&vocab[pair.1 as usize]);

            vocab.push(token);
            merges.push(Merge { pair, token_id });

            for document in &mut documents {
                *document = merge_pair(document, pair, token_id);
            }
        }

        BpeModel { vocab, merges }
    }
}

fn count_pairs(documents: &[Vec<TokenId>]) -> HashMap<Pair, usize> {
    let mut out = HashMap::<Pair, usize>::new();

    for document in documents {
        for pair in document.windows(2).map(|w| (w[0], w[1])) {
            *out.entry(pair).or_insert(0) += 1;
        }
    }

    out
}

pub(crate) fn merge_pair(document: &[TokenId], pair: Pair, token_id: TokenId) -> Vec<TokenId> {
    let mut out = Vec::with_capacity(document.len());
    let mut i = 0;

    while i < document.len() {
        if i + 1 < document.len() && (document[i], document[i + 1]) == pair {
            out.push(token_id);
            i += 2;
        } else {
            out.push(document[i]);
            i += 1;
        }
    }

    out
}

fn best_pair(counts: &HashMap<Pair, usize>, min_frequency: usize) -> Option<Pair> {
    counts
        .iter()
        .filter(|&(_, &count)| count >= min_frequency)
        .max_by_key(|&(&pair, &count)| (count, std::cmp::Reverse(pair)))
        .map(|(&pair, _)| pair)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base_vocabulary() {
        let model = BpeTrainer::new(256, 2).train(&[]);

        assert_eq!(model.vocab.len(), 256);
        assert!(model.merges.is_empty());

        for (i, j) in model.vocab.iter().enumerate() {
            assert_eq!(j, &vec![i as u8])
        }
    }

    #[test]
    fn learns_repeated_patterns() {
        let documents = vec![b"abab".to_vec(), b"abab".to_vec()];
        let model = BpeTrainer::new(258, 2).train(&documents);

        assert_eq!(model.vocab[256], b"ab");
        assert_eq!(model.vocab[257], b"abab");
        assert_eq!(model.merges.len(), 2);
    }

    #[test]
    fn deterministic_tie_break() {
        let counts = HashMap::from([((2, 3), 5), ((1, 2), 5)]);

        assert_eq!(best_pair(&counts, 2), Some((1, 2)));
    }

    #[test]
    fn no_cross_document_pairs() {
        let documents = vec![vec![1], vec![2]];

        assert!(count_pairs(&documents).is_empty());
    }

    #[test]
    fn overlapping_pairs() {
        assert_eq!(merge_pair(&[1, 1, 1], (1, 1), 256), vec![256, 1]);
    }

    #[test]
    fn stops_when_no_eligible_pairs() {
        let model = BpeTrainer::new(1024, 2).train(&[b"abc".to_vec()]);

        assert_eq!(model.vocab.len(), 256);
        assert!(model.merges.is_empty());
    }

    #[test]
    fn ranked_merges_with_frequency_ties() {
        let documents = vec![b"abac".to_vec(), b"abac".to_vec()];
        let model = BpeTrainer::new(259, 2).train(&documents);

        let actual: Vec<_> = model.merges.iter().map(|m| (m.pair, m.token_id)).collect();

        assert_eq!(
            actual,
            vec![((97, 98), 256), ((97, 99), 257), ((256, 257), 258),]
        );

        assert_eq!(model.vocab[258], b"abac");
    }
}

use std::path::Path;

use crate::{trainer::merge_pair, Pair, TokenId};

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct Merge {
    pub pair: Pair,
    pub token_id: TokenId,
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct BpeModel {
    pub vocab: Vec<Vec<u8>>,
    pub merges: Vec<Merge>,
}

impl BpeModel {
    pub fn load(path: &Path) -> std::io::Result<Self> {
        let file = std::fs::File::open(path)?;
        serde_json::from_reader(file).map_err(std::io::Error::other)
    }

    pub fn encode(&self, text: &str) -> Vec<TokenId> {
        let mut tokens: Vec<TokenId> = text.bytes().map(TokenId::from).collect();

        for merge in &self.merges {
            tokens = merge_pair(&tokens, merge.pair, merge.token_id);
        }

        tokens
    }

    pub fn decode(&self, tokens: &[TokenId]) -> std::io::Result<String> {
        let mut bytes = Vec::new();

        for &token in tokens {
            let data = self.vocab.get(token as usize).ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("Unknown token ID: {token}"),
                )
            })?;

            bytes.extend_from_slice(data);
        }

        String::from_utf8(bytes)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trainer::BpeTrainer;

    fn fixture() -> BpeModel {
        BpeTrainer::new(259, 2).train(&[b"abac".to_vec(), b"abac".to_vec()])
    }

    #[test]
    fn encode_in_rank_order() {
        let model = fixture();

        assert_eq!(model.encode("abac"), vec![258]);
        assert_eq!(model.encode("ab"), vec![256]);
        assert_eq!(model.encode("ac"), vec![257]);
    }

    #[test]
    fn encode_overlapping_pairs() {
        let model = BpeTrainer::new(257, 2).train(&[b"aaa".to_vec()]);

        assert_eq!(model.encode("aaa"), vec![256, 97]);
    }

    #[test]
    fn decode_merged_token() {
        let model = fixture();

        assert_eq!(model.decode(&[258]).unwrap(), "abac");
    }

    #[test]
    fn roundtrip_text() {
        let model = fixture();

        for text in [
            "Hello, Kova!",
            "abac abac",
            "Здравей, Генчо!",
            "🦀🔥😭",
            "fn main() {\r\n    println!(\"Hello\");\r\n}",
            "",
        ] {
            let tokens = model.encode(text);

            assert_eq!(model.decode(&tokens).unwrap(), text);
        }
    }

    #[test]
    fn rejects_unknown_token() {
        assert!(fixture().decode(&[9999]).is_err());
    }

    #[test]
    fn unicode_bytes_are_combined_before_decoding() {
        assert_eq!(fixture().decode(&[208, 150]).unwrap(), "Ж");
        assert!(fixture().decode(&[208]).is_err());
    }

    #[test]
    fn load_trained_artifact() {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../datasets/tokenizer.json");

        let model = BpeModel::load(&path).unwrap();

        let text = "fn main() {\n    // Kova 🦀\n}";
        let tokens = model.encode(text);

        assert_eq!(model.decode(&tokens).unwrap(), text);
    }
}

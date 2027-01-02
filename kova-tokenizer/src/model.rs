use crate::{Pair, TokenId};

pub struct Merge {
    pub pair: Pair,
    pub token_id: TokenId,
}

pub struct BpeModel {
    pub vocab: Vec<Vec<u8>>,
    pub merges: Vec<Merge>,
}

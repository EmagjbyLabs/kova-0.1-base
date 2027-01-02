#[derive(Debug, Clone, Copy)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub context_len: usize,
    pub d_model: usize,
    pub n_heads: usize,
}

impl ModelConfig {
    pub const fn new(
        vocab_size: usize,
        context_len: usize,
        d_model: usize,
        n_heads: usize,
    ) -> Self {
        assert!(vocab_size > 0);
        assert!(context_len > 0);
        assert!(d_model > 0);
        assert!(n_heads > 0);
        assert!(d_model % n_heads == 0);

        Self {
            vocab_size,
            context_len,
            d_model,
            n_heads,
        }
    }

    pub const fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }
}

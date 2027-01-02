#[derive(Debug, serde::Serialize)]
pub struct Document {
    path: String,
    byte_count: u64,
}

impl Document {
    pub fn new(path: impl Into<String>, byte_count: u64) -> Self {
        Self {
            path: path.into(),
            byte_count,
        }
    }

    pub const fn path(&self) -> &str {
        self.path.as_str()
    }

    pub const fn byte_count(&self) -> u64 {
        self.byte_count
    }
}

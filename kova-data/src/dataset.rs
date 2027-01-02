use std::path::Path;
use std::{collections::HashSet, fs, io};

use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};
use serde_json::json;
use walkdir::WalkDir;

use crate::document::Document;

pub struct Dataset {
    documents: Vec<Document>,
}

impl Dataset {
    pub fn collect(root: &Path) -> io::Result<Self> {
        let mut documents = Vec::new();

        for entry in WalkDir::new(root) {
            let entry = entry?;

            if !entry.file_type().is_file() {
                continue;
            }

            let path = entry
                .path()
                .strip_prefix(root)
                .unwrap()
                .to_string_lossy()
                .into_owned();

            let byte_count = entry.metadata()?.len();

            documents.push(Document::new(path, byte_count));
        }

        Ok(Self { documents })
    }

    pub fn deduplicate(&mut self, root: &Path) -> io::Result<()> {
        self.documents.sort_by(|a, b| a.path().cmp(b.path()));

        let mut seen = HashSet::new();
        let mut unique = Vec::new();

        for doc in &self.documents {
            let bytes = fs::read(root.join(doc.path()))?;

            if seen.insert(bytes) {
                unique.push(Document::new(doc.path().to_owned(), doc.byte_count()));
            }
        }

        self.documents = unique;

        Ok(())
    }

    pub fn split(mut self, seed: u64, train_ratio: f64) -> DatasetSplit {
        assert!(train_ratio > 0. && train_ratio < 1.);
        assert!(self.documents.len() >= 2);

        self.documents.sort_by(|a, b| a.path().cmp(b.path()));

        let mut rng = StdRng::seed_from_u64(seed);
        self.documents.shuffle(&mut rng);

        let count = self.documents.len();

        let train_count = ((count as f64 * train_ratio).round() as usize).clamp(1, count - 1);

        let validation = self.documents.split_off(train_count);

        DatasetSplit {
            seed,
            train_ratio,
            train: self.documents,
            validation,
        }
    }
}

pub struct DatasetSplit {
    seed: u64,
    train_ratio: f64,
    train: Vec<Document>,
    validation: Vec<Document>,
}

impl DatasetSplit {
    pub fn train_bytes(&self) -> u64 {
        self.train.iter().map(|doc| doc.byte_count()).sum()
    }

    pub fn validation_bytes(&self) -> u64 {
        self.validation.iter().map(|doc| doc.byte_count()).sum()
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        let manifest = json!({
            "seed": self.seed,
            "train_ratio": self.train_ratio,
            "train_bytes": self.train_bytes(),
            "validation_bytes": self.validation_bytes(),
            "train": &self.train,
            "validation": &self.validation,
        });

        let contents = serde_json::to_string_pretty(&manifest).map_err(io::Error::other)?;

        fs::write(path, contents)
    }
}

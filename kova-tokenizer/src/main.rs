use kova_tokenizer::trainer::BpeTrainer;
use serde::Deserialize;
use std::{fs, io, path::Path};

#[derive(Deserialize)]
struct Document {
    path: String,
}

#[derive(Deserialize)]
struct Split {
    train: Vec<Document>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let split: Split = serde_json::from_reader(fs::File::open("datasets/split.json")?)?;

    let documents = split
        .train
        .iter()
        .map(|doc| fs::read(Path::new("datasets/raw").join(&doc.path)))
        .collect::<io::Result<Vec<_>>>()?;

    let trainer = BpeTrainer::new(1024, 2);
    let model = trainer.train(&documents);

    println!("Vocabulary size: {}", model.vocab.len());
    println!("Learned merges: {}", model.merges.len());

    serde_json::to_writer_pretty(fs::File::create("datasets/tokenizer.json")?, &model)?;

    Ok(())
}

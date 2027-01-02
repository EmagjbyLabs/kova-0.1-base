mod dataset;
mod document;

use dataset::Dataset;
use std::{io, path::Path};

fn main() -> io::Result<()> {
    let root = Path::new("datasets/raw");

    let mut dataset = Dataset::collect(root)?;
    dataset.deduplicate(root)?;

    let split = dataset.split(67, 0.8);
    split.save(Path::new("datasets/split.json"))?;

    println!("Training bytes: {}", split.train_bytes());
    println!("Validation bytes: {}", split.validation_bytes());

    Ok(())
}

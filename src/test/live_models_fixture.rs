use std::fs;
use std::path::Path;
use std::path::PathBuf;

/// `local.toml`: the model folders of this machine, the keys `target` and `draft` that `xtask`'s `LocalModels`
/// reads; git ignores the file.
pub struct LiveModels {
    target: PathBuf,
    draft: PathBuf,
}

impl LiveModels {
    pub fn read() -> Self {
        let text = fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/local.toml"))
            .expect("local.toml is missing at the root: write its `target` and `draft` folders");
        let table: toml::Table = toml::from_str(&text).expect("local.toml is not TOML");
        let folder = |key: &str| PathBuf::from(table.get(key).and_then(toml::Value::as_str).expect("local.toml gives no `target` or `draft` folder"));
        Self { target: folder("target"), draft: folder("draft") }
    }

    /// The folder of the target's GGUF shards.
    pub fn target(&self) -> &Path {
        &self.target
    }

    /// The folder of the draft.
    pub fn draft(&self) -> &Path {
        &self.draft
    }

    /// The target's GGUF shards, in name order.
    pub fn target_shards(&self) -> Vec<PathBuf> {
        let mut shards: Vec<PathBuf> = fs::read_dir(&self.target)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.extension().is_some_and(|extension| extension == "gguf"))
            .collect();
        shards.sort();
        shards
    }
}

use std::path::PathBuf;

pub struct CheckSettings {
    target: PathBuf,
    fixtures: PathBuf,
    greedy: bool,
}

impl CheckSettings {
    pub fn new(target: PathBuf, fixtures: PathBuf, greedy: bool) -> Self {
        Self { target, fixtures, greedy }
    }

    pub fn target(&self) -> &std::path::Path {
        &self.target
    }

    pub fn fixtures(&self) -> &std::path::Path {
        &self.fixtures
    }

    pub fn greedy(&self) -> bool {
        self.greedy
    }
}

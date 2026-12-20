use std::path::PathBuf;

use crate::domain::settings::engine_settings_types::EngineSettings;

pub struct BenchSettings {
    streams: Vec<usize>,
    tokens: usize,
    profile: usize,
    journal: PathBuf,
    skip: Vec<(String, Vec<String>)>,
    threshold: Vec<f32>,
    tile_rows: Option<usize>,
    engine: EngineSettings,
}

impl BenchSettings {
    pub fn new(streams: Vec<usize>, tokens: usize, profile: usize, journal: PathBuf, variations: BenchVariations, engine: EngineSettings) -> Self {
        let BenchVariations { skip, threshold, tile_rows } = variations;
        Self { streams, tokens, profile, journal, skip, threshold, tile_rows, engine }
    }

    pub fn streams(&self) -> &[usize] {
        &self.streams
    }

    pub fn tokens(&self) -> usize {
        self.tokens
    }

    pub fn profile(&self) -> usize {
        self.profile
    }

    pub fn journal(&self) -> &std::path::Path {
        &self.journal
    }

    pub fn skip(&self) -> &[(String, Vec<String>)] {
        &self.skip
    }

    pub fn threshold(&self) -> &[f32] {
        &self.threshold
    }

    pub fn tile_rows(&self) -> Option<usize> {
        self.tile_rows
    }

    pub fn engine(&self) -> &EngineSettings {
        &self.engine
    }
}

pub struct BenchVariations {
    skip: Vec<(String, Vec<String>)>,
    threshold: Vec<f32>,
    tile_rows: Option<usize>,
}

impl BenchVariations {
    pub fn new(skip: Vec<(String, Vec<String>)>, threshold: Vec<f32>, tile_rows: Option<usize>) -> Self {
        Self { skip, threshold, tile_rows }
    }
}

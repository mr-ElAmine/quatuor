use crate::domain::settings::engine_settings_types::EngineSettings;
use crate::domain::settings::prompt_settings_types::PromptSettings;

pub struct RunChecks {
    check: bool,
    profile: usize,
    profile_prompt: bool,
    routes: bool,
    verification: Option<Vec<usize>>,
}

impl RunChecks {
    pub fn new(check: bool, profile: usize, profile_prompt: bool, routes: bool, verification: Option<Vec<usize>>) -> Self {
        Self { check, profile, profile_prompt, routes, verification }
    }

    pub fn check(&self) -> bool {
        self.check
    }

    pub fn profile(&self) -> usize {
        self.profile
    }

    pub fn profile_prompt(&self) -> bool {
        self.profile_prompt
    }

    pub fn routes(&self) -> bool {
        self.routes
    }

    pub fn verification(&self) -> Option<&[usize]> {
        self.verification.as_deref()
    }
}

pub struct RunSettings {
    prompt: PromptSettings,
    max_tokens: usize,
    context: usize,
    threshold: Option<f32>,
    checks: RunChecks,
    engine: EngineSettings,
}

impl RunSettings {
    pub fn new(prompt: PromptSettings, max_tokens: usize, context: usize, threshold: Option<f32>, checks: RunChecks, engine: EngineSettings) -> Self {
        Self { prompt, max_tokens, context, threshold, checks, engine }
    }

    pub fn prompt(&self) -> &PromptSettings {
        &self.prompt
    }

    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    pub fn context(&self) -> usize {
        self.context
    }

    pub fn threshold(&self) -> Option<f32> {
        self.threshold
    }

    pub fn checks(&self) -> &RunChecks {
        &self.checks
    }

    pub fn engine(&self) -> &EngineSettings {
        &self.engine
    }
}

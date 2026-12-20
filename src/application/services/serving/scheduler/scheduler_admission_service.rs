/// Where an admitted stream starts.
pub enum Start {
    /// The slot's own history.
    Live,
    /// The slot's mark.
    Mark,
    /// A head snapshot.
    Head(usize),
    Fresh,
}

/// Ties keep the earlier candidate, and a full prompt hit still needs a row to yield a token.
pub struct SchedulerAdmissionService<'a> {
    prompt: &'a [u32],
    best: (usize, usize, Start),
}

impl<'a> SchedulerAdmissionService<'a> {
    pub fn new(prompt: &'a [u32], oldest: usize) -> Self {
        Self { prompt, best: (0, oldest, Start::Fresh) }
    }

    pub fn consider(&mut self, tokens: &[u32], slot: usize, start: Start) {
        if tokens.len() > self.best.0 && tokens.len() < self.prompt.len() && self.prompt.starts_with(tokens) {
            self.best = (tokens.len(), slot, start);
        }
    }

    pub fn selected(self) -> (usize, usize, Start) {
        self.best
    }
}

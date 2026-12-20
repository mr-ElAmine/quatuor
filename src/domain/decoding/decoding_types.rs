use std::ops::AddAssign;

/// The rows of a cycle that get the head (output norm, LM head, argmax).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Heads {
    /// Every row: at most `VERIFY_ROWS` rows.
    Every,
    /// The last row of each stream: a prompt read needs only the token after it.
    Last,
}

/// Where the time of a cycle went, in seconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct CycleTime {
    /// Embeddings, PLE rows and row descriptions written by the CPU.
    inputs: f64,
    /// Encoding the command buffer.
    encode: f64,
    /// From the commit to the end of the wait.
    wait: f64,
    /// The GPU's own start-to-end time.
    gpu: f64,
}

impl CycleTime {
    pub fn new(inputs: f64, encode: f64, wait: f64, gpu: f64) -> Self {
        Self { inputs, encode, wait, gpu }
    }

    pub fn inputs(&self) -> f64 {
        self.inputs
    }

    pub fn encode(&self) -> f64 {
        self.encode
    }

    pub fn wait(&self) -> f64 {
        self.wait
    }

    pub fn gpu(&self) -> f64 {
        self.gpu
    }
}

/// Sums the times of cycles, part by part.
impl AddAssign for CycleTime {
    fn add_assign(&mut self, other: Self) {
        self.inputs += other.inputs;
        self.encode += other.encode;
        self.wait += other.wait;
        self.gpu += other.gpu;
    }
}

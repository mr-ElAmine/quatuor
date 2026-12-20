/// A tensor name of the target's GGUF: `blk.N.<part>` for a tensor of block N, otherwise a top-level name.
pub struct TensorName<'a> {
    text: &'a str,
}

impl<'a> TensorName<'a> {
    pub fn new(text: &'a str) -> Self {
        Self { text }
    }

    /// Whether the engine loads the tensor (V1 `wanted`): not the two embedding tables, which stay in the mapping,
    /// every tensor of the first `layers` blocks, and the head's tensors.
    pub fn is_wanted(&self, layers: usize) -> bool {
        if self.text == "token_embd.weight" || self.text == "per_layer_token_embd.weight" {
            return false;
        }
        match self.text.strip_prefix("blk.") {
            // The block number is matched against its rendering: No.Manual.Parsing keeps `parse` out of the domain.
            Some(rest) => rest.split('.').next().is_some_and(|block| (0..layers).any(|layer| block == layer.to_string())),
            None => self.text.starts_with("output"),
        }
    }
}

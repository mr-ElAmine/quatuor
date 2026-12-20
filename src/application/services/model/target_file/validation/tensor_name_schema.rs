/// A tensor name of the target's GGUF, in the grammar of V1's engine: `blk.{N}.{part}.weight` for a matrix or a
/// vector of block N, `blk.{N}.{tail}` for the two vectors of a GDN block that V1 names without `.weight`
/// (`ssm_dt.bias`, `ssm_a`), and `{part}.weight` for a tensor outside the blocks. The one owner of that grammar: it
/// renders the names that the engine looks up and parses the block number of a name that the file gives.
pub struct TensorName<'a> {
    text: &'a str,
}

impl<'a> TensorName<'a> {
    pub fn new(text: &'a str) -> Self {
        Self { text }
    }

    /// `blk.{block}.{part}.weight`: a matrix or a vector of a block, such as `blk.3.attn_q.weight`.
    pub fn render(block: usize, part: &str) -> String {
        format!("blk.{block}.{part}.weight")
    }

    /// `blk.{block}.{tail}`: a vector of a GDN block that V1 names without `.weight`, `ssm_dt.bias` or `ssm_a`.
    pub fn render_tail(block: usize, tail: &str) -> String {
        format!("blk.{block}.{tail}")
    }

    /// `{part}.weight`: a tensor outside the blocks, such as `output.weight`.
    pub fn render_top(part: &str) -> String {
        format!("{part}.weight")
    }

    /// The block number and the part of the name, which the three renderings take back: without `.weight`, and for a
    /// block's tensor without `blk.{N}.`. The block number is V1's: the text after `blk.` up to the next dot, parsed
    /// as a number. `blk.3.attn_q.weight` gives `(Some(3), "attn_q")`, `blk.3.ssm_a` gives `(Some(3), "ssm_a")` and
    /// `output.weight` gives `(None, "output")`; a block that is not a number gives none and the whole part.
    pub fn parts(&self) -> (Option<usize>, &'a str) {
        let part = self.text.strip_suffix(".weight").unwrap_or(self.text);
        let Some(rest) = part.strip_prefix("blk.") else {
            return (None, part);
        };
        let (number, tail) = rest.split_once('.').unwrap_or((rest, ""));
        match number.parse::<usize>() {
            Ok(block) => (Some(block), tail),
            Err(_) => (None, part),
        }
    }

    /// Whether the engine loads the tensor (V1 `wanted`): every tensor of the first `layers` blocks, by its parsed
    /// block number, and the head's tensors, whose names start with `output`. The two embedding tables, which stay in
    /// the mapping, lie outside the blocks and their names do not start with `output`.
    pub fn is_wanted(&self, layers: usize) -> bool {
        match self.parts() {
            (Some(block), _) => block < layers,
            (None, _) => self.text.starts_with("output"),
        }
    }
}

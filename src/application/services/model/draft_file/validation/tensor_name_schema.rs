/// The name of a draft tensor. Matrix labels keep only the part between the layer and the suffix.
pub struct DraftTensorName<'a> {
    layer: Option<usize>,
    part: &'a str,
    matrix: bool,
}

impl<'a> DraftTensorName<'a> {
    pub fn new(layer: Option<usize>, part: &'a str, matrix: bool) -> Self {
        Self { layer, part, matrix }
    }

    pub fn render(&self) -> String {
        let suffix = if self.matrix { ".weight" } else { "" };
        let part = self.part;
        match self.layer {
            Some(i) => format!("layers.{i}.{part}{suffix}"),
            None => format!("{part}{suffix}"),
        }
    }
}

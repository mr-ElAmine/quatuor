use serde::Serialize;

#[derive(Serialize)]
pub struct ModelListSchema {
    data: [Model; 1],
    object: &'static str,
}

#[derive(Serialize)]
struct Model {
    id: &'static str,
    object: &'static str,
    owned_by: &'static str,
}

impl ModelListSchema {
    pub fn new(id: &'static str) -> Self {
        Self { data: [Model { id, object: "model", owned_by: "local" }], object: "list" }
    }
}

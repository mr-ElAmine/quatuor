use crate::application::services::model::access::model_access_service::ModelAccessService;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::files::files_types::FilePath;
use crate::domain::interface::services::console_service_interface::ConsoleServiceInterface;
use crate::domain::model::model_gguf_types::GgufValue;
use crate::domain::settings::inspect_settings_types::InspectSettings;

pub struct InspectUseCase<'a> {
    settings: InspectSettings,
    models: ModelAccessService<'a>,
    console: &'a dyn ConsoleServiceInterface,
}

impl<'a> InspectUseCase<'a> {
    pub fn new(settings: InspectSettings, models: ModelAccessService<'a>, console: &'a dyn ConsoleServiceInterface) -> Self {
        Self { settings, models, console }
    }

    pub fn execute(&self) -> Result<(), AppError> {
        let args = &self.settings;
        let console = self.console;
        if let Some(dir) = args.target() {
            let gguf = self.models.target(dir)?;
            for (key, value) in gguf.model().key_values() {
                console.out_line(&format!("{key} = {}", Self::preview(value)))?;
            }
            let mut total = 0u64;
            for info in gguf.every_tensor().values() {
                total += info.range().len() as u64;
                console.out_line(&format!("{:<44} {:<8} {:?} {} bytes", info.name(), info.format().name(), info.dims(), info.range().len()))?;
            }
            console.out_line(&format!("{} tensors, {:.2} GiB", gguf.every_tensor().len(), total as f64 / (1u64 << 30) as f64))?;
            if let Some(name) = args.peek() {
                let info = gguf.tensor(name)?;
                let mut row = vec![0.0f32; info.row_len()];
                info.format().dequantize(gguf.rows_bytes(info, args.row(), 1)?, &mut row);
                console.out_line(&format!("{name} row {}: {:?}", args.row(), &row[..row.len().min(16)]))?;
            }
        }
        if let Some(path) = args.draft() {
            let draft = self.models.tensors().open(&FilePath::new(path.to_path_buf()))?;
            for (name, tensor) in draft.tensors() {
                console.out_line(&format!("{name:<60} {:?}", tensor.shape()))?;
            }
        }
        Ok(())
    }

    fn preview(value: &GgufValue) -> String {
        match value {
            GgufValue::Array(items) => {
                let head: Vec<String> = items.iter().take(6).map(Self::preview).collect();
                format!("[{}; {}{}]", items.len(), head.join(", "), if items.len() > 6 { ", ..." } else { "" })
            }
            GgufValue::Str(text) if text.len() > 80 => format!("{:?}... ({} bytes)", &text[..text.floor_char_boundary(80)], text.len()),
            GgufValue::Str(text) => format!("{text:?}"),
            GgufValue::U64(v) => v.to_string(),
            GgufValue::I64(v) => v.to_string(),
            GgufValue::F64(v) => v.to_string(),
            GgufValue::Bool(v) => v.to_string(),
        }
    }
}

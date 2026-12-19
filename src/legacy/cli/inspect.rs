//! `quatuor inspect`: what the model files hold.

use std::path::PathBuf;

use anyhow::Result;

use crate::domain::files::files_types::FilePath;
use crate::domain::model::model_gguf_types::GgufValue;
use crate::legacy::formats::quant::dequantize;
use crate::legacy::legacy_shim::{LegacyResult, LegacyShim};
use crate::legacy::model::target_file::Gguf;

#[derive(clap::Args)]
pub struct Args {
    /// Folder of the target GGUF shards.
    #[arg(long)]
    target: Option<PathBuf>,
    /// The draft `model.safetensors`.
    #[arg(long)]
    draft: Option<PathBuf>,
    /// Print the first values of this tensor, dequantized.
    #[arg(long)]
    peek: Option<String>,
    /// Row to read with `--peek`.
    #[arg(long, default_value_t = 0)]
    row: usize,
}

pub fn run(args: &Args, shim: &LegacyShim) -> Result<()> {
    if let Some(dir) = &args.target {
        let gguf = Gguf::open_dir(shim, dir)?;
        for (key, value) in gguf.meta_iter() {
            println!("{key} = {}", preview(value));
        }
        let mut total = 0u64;
        for info in gguf.tensors() {
            total += info.nbytes();
            println!("{:<44} {:<8} {:?} {} bytes", info.name, info.ty.name(), info.dims, info.nbytes());
        }
        println!("{} tensors, {:.2} GiB", gguf.tensors().count(), total as f64 / (1u64 << 30) as f64);
        if let Some(name) = &args.peek {
            let info = gguf.tensor(name)?;
            let mut row = vec![0.0f32; info.row_len()];
            dequantize(info.ty, gguf.row_bytes(info, args.row, 1), &mut row);
            println!("{name} row {}: {:?}", args.row, &row[..row.len().min(16)]);
        }
    }
    if let Some(path) = &args.draft {
        let draft = shim.tensor_files().open(&FilePath::new(path.clone())).legacy()?;
        for (name, tensor) in draft.tensors() {
            println!("{name:<60} {:?}", tensor.shape());
        }
    }
    Ok(())
}

fn preview(value: &GgufValue) -> String {
    match value {
        GgufValue::Array(items) => {
            let head: Vec<String> = items.iter().take(6).map(preview).collect();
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

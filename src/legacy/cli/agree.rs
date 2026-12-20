//! `quatuor agree`: how much a lossy option changes the model's predictions on a text.
//!
//! Two slots of one engine read the same tokens (teacher forcing), the first exactly, the
//! second with the option. Each row compares their next-token distributions: the greedy
//! choices, the divergence KL(exact || lossy), and how often each guesses the text's token.

use crate::domain::interface::services::tokenizer_service_interface::TokenizerServiceInterface;
use std::path::PathBuf;

use anyhow::{Context, Result, ensure};

use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::model::loading::model_loading_service::ModelLoadingService;
use crate::configuration::container::app_container::AppContainer;
use crate::domain::decoding::decoding_constants::VERIFY_ROWS;
use crate::domain::decoding::decoding_types::Heads;
use crate::domain::interface::services::decoder_service_interface::DecoderServiceInterface;
use crate::legacy::gpu::metal;
use crate::legacy::legacy_shim::LegacyResult;
use crate::legacy::legacy_shim::LegacyShim;
use crate::legacy::model::target_file::Gguf;

#[derive(clap::Args)]
pub struct Args {
    /// Folder of the target GGUF shards.
    #[arg(long)]
    target: PathBuf,
    /// The texts to read, one file each.
    #[arg(long, num_args = 1.., required = true)]
    text: Vec<PathBuf>,
    /// Tokens read from each text, at most.
    #[arg(long, default_value_t = 1024)]
    tokens: usize,
    /// Rows of each cycle.
    #[arg(long, default_value_t = 32)]
    rows: usize,
    /// An option under test: the expert kernels in half precision.
    #[arg(long)]
    half_experts: bool,
    /// An option under test: the dense matrix-tile kernels decode their weights in half.
    #[arg(long)]
    half_dense: bool,
    /// An option under test: the half expert kernels run on matrix tiles from this many rows
    /// per cycle. They start at 128 rows otherwise, above what --rows allows.
    #[arg(long)]
    tile_rows: Option<usize>,
}

/// The sums over the rows read.
#[derive(Default)]
struct Tally {
    rows: usize,
    same: usize,
    exact_right: usize,
    lossy_right: usize,
    divergence: f64,
    most: f64,
}

pub fn run(args: &Args, shim: &LegacyShim) -> Result<()> {
    ensure!((1..=VERIFY_ROWS).contains(&args.rows), "--rows runs from 1 to {VERIFY_ROWS}");
    let gguf = Gguf::open_dir(shim, &args.target)?;
    let tokenizer = AppContainer::tokenizer(gguf.target_file().vocabulary()).legacy()?;
    let context = (args.tokens + args.rows).next_multiple_of(256);
    let loader = ModelLoadingService::new(shim.weights(), gguf.target_file(), shim.clock(), 2, context);
    let mut engine = loader.load(GpuService::new(metal()?, None), Vec::new(), Vec::new(), |_| ()).legacy()?;
    if let Some(rows) = args.tile_rows {
        engine.set_tile_rows(rows);
    }
    let mut tally = Tally::default();
    for path in &args.text {
        let text = std::fs::read_to_string(path).with_context(|| format!("cannot read {}", path.display()))?;
        let mut tokens = tokenizer.encode(&text, false).legacy()?;
        tokens.truncate(args.tokens + 1);
        ensure!(tokens.len() > 1, "{} has fewer than two tokens", path.display());
        engine.reset(0).legacy()?;
        engine.reset(1).legacy()?;
        for (c, chunk) in tokens[..tokens.len() - 1].chunks(args.rows).enumerate() {
            engine.set_half_experts(false);
            engine.set_half_dense(false);
            let (_, exact) = engine.cycle(&chunk.iter().map(|&t| (0, t)).collect::<Vec<_>>(), false, Heads::Every).legacy()?;
            let exact = exact.to_vec();
            let reference: Vec<Vec<f32>> = (0..chunk.len()).map(|t| log_softmax(engine.logits(t))).collect();
            engine.set_half_experts(args.half_experts);
            engine.set_half_dense(args.half_dense);
            let (_, lossy) = engine.cycle(&chunk.iter().map(|&t| (1, t)).collect::<Vec<_>>(), false, Heads::Every).legacy()?;
            let lossy = lossy.to_vec();
            for (t, p) in reference.iter().enumerate() {
                let q = log_softmax(engine.logits(t));
                let divergence: f64 = p.iter().zip(&q).map(|(&lp, &lq)| f64::from(lp.exp()) * f64::from(lp - lq)).sum();
                let next = tokens[c * args.rows + t + 1];
                tally.rows += 1;
                tally.same += usize::from(exact[t] == lossy[t]);
                tally.exact_right += usize::from(exact[t] == next);
                tally.lossy_right += usize::from(lossy[t] == next);
                tally.divergence += divergence;
                tally.most = tally.most.max(divergence);
            }
        }
    }
    let share = |count: usize| 100.0 * count as f64 / tally.rows as f64;
    println!(
        "{} rows: same greedy token {:.2} %; text's token guessed {:.2} % exact, {:.2} % lossy; KL mean {:.5}, max {:.4} nats",
        tally.rows,
        share(tally.same),
        share(tally.exact_right),
        share(tally.lossy_right),
        tally.divergence / tally.rows as f64,
        tally.most
    );
    Ok(())
}

/// The natural logarithms of the softmax of `logits`.
fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let most = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits.iter().map(|&l| f64::from(l - most).exp()).sum();
    let shift = most + sum.ln() as f32;
    logits.iter().map(|&l| l - shift).collect()
}

//! `quatuor lab`: run the micro-benchmarks of the kernel laboratory.

use crate::application::services::journal::validation::journal_schema::JournalSchema;
use crate::domain::interface::services::tokenizer_service_interface::TokenizerServiceInterface;
use std::cell::RefCell;
use std::path::PathBuf;

use anyhow::Result;

use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::model::loading::model_loading_service::ModelLoadingService;
use crate::configuration::container::app_container::AppContainer;
use crate::domain::decoding::decoding_constants::VERIFY_ROWS;
use crate::domain::decoding::decoding_types::Heads;
use crate::domain::interface::services::decoder_service_interface::DecoderServiceInterface;
use crate::legacy::gpu::metal;
use crate::legacy::lab::{column, linear, machine, snapshot};
use crate::legacy::legacy_shim::LegacyResult;
use crate::legacy::legacy_shim::LegacyShim;
use crate::legacy::model::target_file::Gguf;

#[derive(clap::Args)]
pub struct Args {
    #[command(subcommand)]
    experiment: Experiment,
    /// Journal that receives the results.
    #[arg(long, global = true, default_value = "mesures/journal.jsonl")]
    journal: PathBuf,
    /// Timed runs of each point.
    #[arg(long, global = true, default_value_t = 7)]
    repeats: usize,
}

#[derive(clap::Subcommand)]
enum Experiment {
    /// The device, and the lane layout of a simdgroup matrix.
    Device,
    /// Read bandwidth of the GPU.
    Bandwidth {
        /// Size of the buffer to read, in MiB.
        #[arg(long, default_value_t = 1024)]
        mebibytes: usize,
    },
    /// Fixed cost of a dispatch and of a command buffer.
    Dispatch {
        #[arg(long, default_value_t = 1000)]
        count: usize,
    },
    /// Arithmetic peak with operands in registers.
    Peak,
    /// Wait of a tiny GPU task sent at a steady pace: a proxy of display fluidity while
    /// another process (the server) keeps the GPU busy.
    Fluidity {
        /// Duration of the measure.
        #[arg(long, default_value_t = 30.0)]
        seconds: f64,
        /// Interval between two probes, in milliseconds.
        #[arg(long, default_value_t = 16.0)]
        interval: f64,
    },
    /// Cost of a slot's snapshot and restore, and whether the stream resumes exactly: the
    /// server's reuse of prompt prefixes rests on it.
    Snapshot {
        /// Folder of the target GGUF shards.
        #[arg(long)]
        target: PathBuf,
        /// Text whose tokens the stream reads.
        #[arg(long)]
        text: PathBuf,
        /// Tokens read before the snapshot.
        #[arg(long, default_value_t = 600)]
        head: usize,
        /// Tokens read after it, in one cycle.
        #[arg(long, default_value_t = 100)]
        tail: usize,
    },
    /// Reads a long text past the indexer's top_k tokens, then recomputes on the CPU what the
    /// indexer kernels wrote for the last QSA layer of the last cycle.
    Indexer {
        /// Folder of the target GGUF shards.
        #[arg(long)]
        target: PathBuf,
        /// Text whose tokens the stream reads.
        #[arg(long)]
        text: PathBuf,
        /// Tokens read.
        #[arg(long, default_value_t = 3000)]
        tokens: usize,
        /// Rows per cycle.
        #[arg(long, default_value_t = 256)]
        rows: usize,
    },
    /// The highest logits of the next token after a text, read in cycles of `rows` rows: how
    /// close the greedy choice is to a tie.
    Top {
        /// Folder of the target GGUF shards.
        #[arg(long)]
        target: PathBuf,
        /// Text whose tokens the stream reads.
        #[arg(long)]
        text: PathBuf,
        /// Rows per cycle.
        #[arg(long, default_value_t = 256)]
        rows: usize,
        /// Logits shown.
        #[arg(long, default_value_t = 5)]
        count: usize,
        /// Also write the logits of every row of the last cycle to this file (f32, row after
        /// row), to compare two builds offline.
        #[arg(long)]
        dump: Option<PathBuf>,
        /// Keep the dense weights in float: the reference of the half kernels.
        #[arg(long)]
        float_dense: bool,
    },
    /// Cost of a GGUF linear map against the number of activation rows.
    Linear {
        /// Folder of the target GGUF shards.
        #[arg(long)]
        target: PathBuf,
        /// Tensor to apply.
        #[arg(long, default_value = "blk.0.attn_qkv_gate.weight")]
        tensor: String,
        /// Row counts to measure.
        #[arg(long, value_delimiter = ',', default_value = "1,2,4,8,16,24,32,48,64")]
        rows: Vec<usize>,
    },
    /// Cost of a column kernel on re-laid weights against the number of rows.
    Column {
        /// Folder of the target GGUF shards.
        #[arg(long)]
        target: PathBuf,
        /// Tensor to apply.
        #[arg(long, default_value = "blk.10.ffn_gate_exps.weight")]
        tensor: String,
        /// Row counts to measure.
        #[arg(long, value_delimiter = ',', default_value = "1,2,4,8")]
        rows: Vec<usize>,
        /// Measure the expert kernel on this many activation rows of 8 experts each instead.
        #[arg(long)]
        expert_rows: Option<usize>,
        /// SIMD groups per threadgroup, which split the super-blocks.
        #[arg(long, default_value_t = 4)]
        simd_groups: usize,
        /// Variants of the kernel, measured in turns.
        #[arg(long, value_enum, value_delimiter = ',', default_value = "base")]
        variant: Vec<column::Variant>,
        /// The kernel family of a dense product.
        #[arg(long, value_enum, default_value = "column")]
        family: column::Family,
        /// Row tiles of 8 per threadgroup of the register kernel (`frag`); by default 1 up
        /// to 8 rows, else 2.
        #[arg(long)]
        tiles: Option<usize>,
    },
}

pub fn run(args: &Args, shim: &LegacyShim) -> Result<()> {
    let gpu = RefCell::new(GpuService::new(metal()?, None));
    match &args.experiment {
        Experiment::Device => {
            let info = gpu.borrow().device();
            println!(
                "{}: buffers up to {} bytes, working set {} bytes recommended, {} bytes allocated, unified memory {}",
                info.name(),
                info.max_buffer_bytes(),
                info.recommended_working_set_bytes(),
                info.allocated_bytes(),
                info.unified_memory()
            );
            let map = machine::lane_map(&gpu)?;
            println!("lane -> first element (row, column): {map:?}");
        }
        Experiment::Bandwidth { mebibytes } => {
            let points = machine::bandwidth(&gpu, mebibytes << 20, args.repeats)?;
            for p in &points {
                println!(
                    "{:>8} bytes/thread  {:>8} threads  {:>7.1} GB/s  (best {:.2} ms, median {:.2} ms)",
                    p.bytes_per_thread,
                    p.threads,
                    p.gigabytes_per_second,
                    p.timing.best * 1e3,
                    p.timing.median * 1e3
                );
            }
            shim.journal().record(&args.journal, JournalSchema::entry("bandwidth", &points)).legacy()?;
        }
        Experiment::Dispatch { count } => {
            let cost = machine::dispatch_cost(&gpu, *count, args.repeats)?;
            println!("{cost:#?}");
            shim.journal().record(&args.journal, JournalSchema::entry("dispatch", &cost)).legacy()?;
        }
        Experiment::Fluidity { seconds, interval } => {
            let result = machine::fluidity(&gpu, *seconds, std::time::Duration::from_secs_f64(interval / 1e3))?;
            println!("{result:#?}");
            shim.journal().record(&args.journal, JournalSchema::entry("fluidity", &result)).legacy()?;
        }
        Experiment::Peak => {
            let peaks = machine::arithmetic_peak(&gpu, args.repeats)?;
            for p in &peaks {
                println!("{:<14} {:.3e} multiply-adds/s  (best {:.2} ms)", p.kernel, p.multiply_adds_per_second, p.timing.best * 1e3);
            }
            shim.journal().record(&args.journal, JournalSchema::entry("peak", &peaks)).legacy()?;
        }
        Experiment::Snapshot { target, text, head, tail } => {
            let gguf = Gguf::open_dir(shim, target)?;
            let tokenizer = AppContainer::tokenizer(gguf.target_file().vocabulary()).legacy()?;
            let tokens = tokenizer.encode(&std::fs::read_to_string(text)?, false).legacy()?;
            anyhow::ensure!(tokens.len() >= head + tail, "{} has {} tokens, fewer than --head plus --tail", text.display(), tokens.len());
            let loader = ModelLoadingService::new(shim.weights(), gguf.target_file(), shim.clock(), 2, (head + tail).next_multiple_of(256));
            let mut engine = loader.load(GpuService::new(metal()?, None), Vec::new(), Vec::new(), |_| ()).legacy()?;
            engine.set_half_experts(true);
            engine.set_half_dense(true);
            let point = snapshot::snapshot(&mut engine, &tokens[..*head], &tokens[*head..head + tail])?;
            println!("{point:#?}");
            shim.journal().record(&args.journal, JournalSchema::entry("snapshot", &point)).legacy()?;
        }
        Experiment::Indexer { target, text, tokens, rows } => {
            let gguf = Gguf::open_dir(shim, target)?;
            let tokenizer = AppContainer::tokenizer(gguf.target_file().vocabulary()).legacy()?;
            let mut ids = tokenizer.encode(&std::fs::read_to_string(text)?, false).legacy()?;
            anyhow::ensure!(ids.len() >= *tokens, "{} has {} tokens, fewer than --tokens", text.display(), ids.len());
            ids.truncate(*tokens);
            let loader = ModelLoadingService::new(shim.weights(), gguf.target_file(), shim.clock(), 1, tokens.next_multiple_of(256));
            let mut engine = loader.load(GpuService::new(metal()?, None), Vec::new(), Vec::new(), |_| ()).legacy()?;
            engine.set_half_experts(true);
            engine.set_half_dense(true);
            let mut last = 0;
            for chunk in ids.chunks(*rows) {
                engine.cycle(&chunk.iter().map(|&t| (0, t)).collect::<Vec<_>>(), false, Heads::Last).legacy()?;
                last = chunk.len();
            }
            let check = engine.check_indexer(0, *tokens, &(0..last).collect::<Vec<_>>()).legacy()?;
            println!("{check:#?}");
            shim.journal().record(&args.journal, JournalSchema::entry("indexer", &check)).legacy()?;
        }
        Experiment::Top { target, text, rows, count, dump, float_dense } => {
            let gguf = Gguf::open_dir(shim, target)?;
            let tokenizer = AppContainer::tokenizer(gguf.target_file().vocabulary()).legacy()?;
            let ids = tokenizer.encode(&std::fs::read_to_string(text)?, false).legacy()?;
            let loader = ModelLoadingService::new(shim.weights(), gguf.target_file(), shim.clock(), 1, (ids.len() + 1).next_multiple_of(256));
            let mut engine = loader.load(GpuService::new(metal()?, None), Vec::new(), Vec::new(), |_| ()).legacy()?;
            engine.set_half_experts(true);
            engine.set_half_dense(!float_dense);
            // With a dump, the last rows (at most VERIFY_ROWS, which get the head on every row)
            // run in a cycle of their own.
            let tail = if dump.is_some() { ids.len().min(VERIFY_ROWS) } else { 0 };
            let (body, last) = ids.split_at(ids.len() - tail);
            let mut chunks: Vec<&[u32]> = body.chunks(*rows).collect();
            if tail > 0 {
                chunks.push(last);
            }
            for (c, chunk) in chunks.iter().enumerate() {
                let heads = if dump.is_some() && c + 1 == chunks.len() { Heads::Every } else { Heads::Last };
                engine.cycle(&chunk.iter().map(|&t| (0, t)).collect::<Vec<_>>(), false, heads).legacy()?;
            }
            if let Some(path) = dump {
                let last = chunks.last().map_or(0, |c| c.len());
                let bytes: Vec<u8> = (0..last).flat_map(|t| engine.logits(t).iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).collect();
                std::fs::write(path, bytes)?;
            }
            let logits = engine.logits(if dump.is_some() { chunks.last().map_or(1, |c| c.len()) - 1 } else { 0 });
            let mut order: Vec<usize> = (0..logits.len()).collect();
            order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
            for &id in order.iter().take(*count) {
                println!("{:>10.4}  {id:>6}  {:?}", logits[id], String::from_utf8_lossy(&tokenizer.decode(&[id as u32], false)));
            }
        }
        Experiment::Linear { target, tensor, rows } => {
            let gguf = Gguf::open_dir(shim, target)?;
            let points = linear::measure(&gpu, &gguf, tensor, rows, args.repeats)?;
            for p in &points {
                println!(
                    "{:<20} rows {:>2}  {:>8.1} us  {:>6.1} GB/s  {:>7.1} GMAC/s  error {:.1e}",
                    p.kernel, p.rows, p.microseconds, p.weight_gigabytes_per_second, p.giga_multiply_adds_per_second, p.relative_error
                );
            }
            shim.journal().record(&args.journal, JournalSchema::entry("linear", &points)).legacy()?;
        }
        Experiment::Column { target, tensor, rows, expert_rows, simd_groups, variant, family, tiles } => {
            let gguf = Gguf::open_dir(shim, target)?;
            let bench = column::Bench { gpu: &gpu, gguf: &gguf, tensor, simd_groups: *simd_groups, variants: variant, repeats: args.repeats };
            let points = match expert_rows {
                Some(n) => column::experts(&bench, *n, 8)?,
                None => column::dense(&bench, rows, *family, *tiles)?,
            };
            for p in &points {
                println!(
                    "{:<20} {:>7.1} MB rows {}  {:>8.1} us  {:>6.1} GB/s  {:>7.1} GMAC/s  error {:.1e}",
                    p.kernel, p.weight_megabytes, p.rows, p.microseconds, p.weight_gigabytes_per_second, p.giga_multiply_adds_per_second, p.relative_error
                );
            }
            shim.journal().record(&args.journal, JournalSchema::entry("column", &points)).legacy()?;
        }
    }
    Ok(())
}

use std::sync::Arc;

use crate::application::services::decoding::decoder::decoder_service::DecoderService;
use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::journal::journal_service::JournalService;
use crate::application::services::journal::validation::journal_schema::JournalSchema;
use crate::application::services::model::access::model_access_service::ModelAccessService;
use crate::application::services::model::loading::model_loading_service::ModelLoadingService;
use crate::application::services::model::target_file::target_file_service::TargetFileService;
use crate::application::services::model::weights::weights_service::WeightsService;
use crate::application::usecases::lab::column_use_case::ColumnUseCase;
use crate::application::usecases::lab::lab_error_code::{LAB_SHAPE, LAB_SHORT_TEXT};
use crate::application::usecases::lab::linear_use_case::LinearUseCase;
use crate::application::usecases::lab::machine_use_case::MachineUseCase;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::decoding::decoding_constants::MAX_ROWS;
use crate::domain::decoding::decoding_constants::VERIFY_ROWS;
use crate::domain::decoding::decoding_types::Heads;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::interface::services::clock_service_interface::ClockServiceInterface;
use crate::domain::interface::services::console_service_interface::ConsoleServiceInterface;
use crate::domain::interface::services::decoder_service_interface::DecoderServiceInterface;
use crate::domain::interface::services::random_service_interface::RandomServiceInterface;
use crate::domain::interface::services::tokenizer_service_interface::TokenizerServiceInterface;
use crate::domain::lab::lab_types::ProductPoint;
use crate::domain::lab::lab_types::SnapshotPoint;
use crate::domain::settings::lab_settings_types::{Experiment, LabSettings};

pub struct LabUseCase<'a> {
    settings: LabSettings,
    models: ModelAccessService<'a>,
    console: &'a dyn ConsoleServiceInterface,
    clock: Arc<dyn ClockServiceInterface>,
    weights: &'a WeightsService,
    journal: JournalService<'a>,
    random: &'a dyn RandomServiceInterface,
}

impl<'a> LabUseCase<'a> {
    pub fn new(
        settings: LabSettings,
        models: ModelAccessService<'a>,
        console: &'a dyn ConsoleServiceInterface,
        clock: Arc<dyn ClockServiceInterface>,
        weights: &'a WeightsService,
        journal: JournalService<'a>,
        random: &'a dyn RandomServiceInterface,
    ) -> Self {
        Self { settings, models, console, clock, weights, journal, random }
    }

    pub fn execute<A: GpuInfrastructureInterface>(&self, mut gpu: GpuService<A>) -> Result<(), AppError> {
        let args = &self.settings;
        let machine = MachineUseCase::new(self.clock.as_ref(), self.random, self.console);
        match args.experiment() {
            Experiment::Device => {
                self.device(&mut gpu)?;
            }
            Experiment::Bandwidth { mebibytes } => {
                let points = machine.bandwidth(&mut gpu, mebibytes << 20, args.repeats())?;
                for p in &points {
                    self.console.out_line(&format!(
                        "{:>8} bytes/thread  {:>8} threads  {:>7.1} GB/s  (best {:.2} ms, median {:.2} ms)",
                        p.bytes_per_thread(),
                        p.threads(),
                        p.gigabytes_per_second(),
                        p.timing().best() * 1e3,
                        p.timing().median() * 1e3
                    ))?;
                }
                self.journal.record(args.journal(), JournalSchema::entry("bandwidth", &points))?;
            }
            Experiment::Dispatch { count } => {
                let cost = machine.dispatch_cost(&mut gpu, *count, args.repeats())?;
                self.console.out_line(&format!("{cost:#?}"))?;
                self.journal.record(args.journal(), JournalSchema::entry("dispatch", &cost))?;
            }
            Experiment::Fluidity { seconds, interval } => {
                let result = machine.fluidity(&mut gpu, *seconds, interval / 1e3)?;
                self.console.out_line(&format!("{result:#?}"))?;
                self.journal.record(args.journal(), JournalSchema::entry("fluidity", &result))?;
            }
            Experiment::Peak => {
                let peaks = MachineUseCase::arithmetic_peak(&mut gpu, args.repeats())?;
                for p in &peaks {
                    self.console.out_line(&format!(
                        "{:<14} {:.3e} multiply-adds/s  (best {:.2} ms)",
                        p.kernel(),
                        p.multiply_adds_per_second(),
                        p.timing().best() * 1e3
                    ))?;
                }
                self.journal.record(args.journal(), JournalSchema::entry("peak", &peaks))?;
            }
            Experiment::Snapshot { target, text, head, tail } => {
                let (gguf, tokenizer) = self.models.open(target)?;
                let tokens = tokenizer.encode(&self.models.text(text)?, false)?;
                if tokens.len() < head + tail {
                    return Err(AppError::new(LAB_SHORT_TEXT, format!("{} has {} tokens, fewer than --head plus --tail", text.display(), tokens.len())));
                }
                let mut engine = self.decoder(gpu, &gguf, 2, head + tail, true)?;
                let point = self.snapshot(&mut engine, &tokens[..*head], &tokens[*head..head + tail])?;
                self.console.out_line(&format!("{point:#?}"))?;
                self.journal.record(args.journal(), JournalSchema::entry("snapshot", &point))?;
            }
            Experiment::Indexer { target, text, tokens, rows } => {
                let (gguf, tokenizer) = self.models.open(target)?;
                let mut ids = tokenizer.encode(&self.models.text(text)?, false)?;
                if ids.len() < *tokens {
                    return Err(AppError::new(LAB_SHORT_TEXT, format!("{} has {} tokens, fewer than --tokens", text.display(), ids.len())));
                }
                ids.truncate(*tokens);
                let mut engine = self.decoder(gpu, &gguf, 1, *tokens, true)?;
                let mut last = 0;
                for chunk in ids.chunks(*rows) {
                    engine.cycle(&chunk.iter().map(|&t| (0, t)).collect::<Vec<_>>(), false, Heads::Last)?;
                    last = chunk.len();
                }
                let check = engine.check_indexer(0, *tokens, &(0..last).collect::<Vec<_>>())?;
                self.console.out_line(&format!("{check:#?}"))?;
                self.journal.record(args.journal(), JournalSchema::entry("indexer", &check))?;
            }
            Experiment::Top { target, text, rows, count, dump, float_dense } => {
                let (gguf, tokenizer) = self.models.open(target)?;
                let ids = tokenizer.encode(&self.models.text(text)?, false)?;
                let mut engine = self.decoder(gpu, &gguf, 1, ids.len() + 1, !float_dense)?;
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
                    engine.cycle(&chunk.iter().map(|&t| (0, t)).collect::<Vec<_>>(), false, heads)?;
                }
                if let Some(path) = dump {
                    let last = chunks.last().map_or(0, |c| c.len());
                    let bytes: Vec<u8> = (0..last).flat_map(|t| engine.logits(t).iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).collect();
                    self.models.write(path, &bytes)?;
                }
                let logits = engine.logits(if dump.is_some() { chunks.last().map_or(1, |c| c.len()) - 1 } else { 0 });
                let mut order: Vec<usize> = (0..logits.len()).collect();
                order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
                for &id in order.iter().take(*count) {
                    self.console.out_line(&format!("{:>10.4}  {id:>6}  {:?}", logits[id], String::from_utf8_lossy(&tokenizer.decode(&[id as u32], false))))?;
                }
            }
            Experiment::Linear { target, tensor, rows } => {
                let gguf = self.models.target(target)?;
                let points = LinearUseCase::new(self.random).measure(&mut gpu, &gguf, tensor, rows, args.repeats())?;
                self.products(&points)?;
                self.journal.record(args.journal(), JournalSchema::entry("linear", &points))?;
            }
            Experiment::Column { target, tensor, rows, expert_rows, simd_groups, variant, family, tiles } => {
                let gguf = self.models.target(target)?;
                let bench = ColumnUseCase::new(&gguf, tensor, *simd_groups, variant, args.repeats(), self.random, self.clock.as_ref())?;
                let points = match expert_rows {
                    Some(n) => bench.experts(&mut gpu, *n, 8)?,
                    None => bench.dense(&mut gpu, rows, *family, *tiles)?,
                };
                self.products(&points)?;
                self.journal.record(args.journal(), JournalSchema::entry("column", &points))?;
            }
        }
        Ok(())
    }

    fn products(&self, points: &[ProductPoint]) -> Result<(), AppError> {
        for p in points {
            let rows = match p.weight_megabytes() {
                Some(mb) => format!("{mb:>7.1} MB rows {}", p.rows()),
                None => format!("rows {:>2}", p.rows()),
            };
            self.console.out_line(&format!(
                "{:<20} {rows}  {:>8.1} us  {:>6.1} GB/s  {:>7.1} GMAC/s  error {:.1e}",
                p.kernel(),
                p.microseconds(),
                p.weight_gigabytes_per_second(),
                p.giga_multiply_adds_per_second(),
                p.relative_error()
            ))?;
        }
        Ok(())
    }

    fn decoder<'b, A: GpuInfrastructureInterface>(
        &'b self,
        gpu: GpuService<A>,
        gguf: &'b TargetFileService,
        slots: usize,
        length: usize,
        half_dense: bool,
    ) -> Result<DecoderService<'b, A>, AppError> {
        let loader = ModelLoadingService::new(self.weights, gguf, self.clock.clone(), slots, length.next_multiple_of(256));
        let mut engine = loader.load(gpu, Vec::new(), Vec::new(), |_| ())?;
        engine.set_half_experts(true);
        engine.set_half_dense(half_dense);
        Ok(engine)
    }

    fn device<A: GpuInfrastructureInterface>(&self, gpu: &mut GpuService<A>) -> Result<(), AppError> {
        let info = gpu.device();
        self.console.out_line(&format!(
            "{}: buffers up to {} bytes, working set {} bytes recommended, {} bytes allocated, unified memory {}",
            info.name(),
            info.max_buffer_bytes(),
            info.recommended_working_set_bytes(),
            info.allocated_bytes(),
            info.unified_memory()
        ))?;
        let map = MachineUseCase::lane_map(gpu)?;
        self.console.out_line(&format!("lane -> first element (row, column): {map:?}"))?;
        Ok(())
    }

    /// Reads `head` in slot 0 and snapshots it, then reads `tail` after it; restores the
    /// snapshot in slot 1, then in slot 0 without its KV rows, and reads `tail` again each time.
    fn snapshot<A: GpuInfrastructureInterface>(&self, engine: &mut DecoderService<'_, A>, head: &[u32], tail: &[u32]) -> Result<SnapshotPoint, AppError> {
        if tail.is_empty() || tail.len() > MAX_ROWS {
            return Err(AppError::new(LAB_SHAPE, format!("the tail holds 1 to {MAX_ROWS} tokens")));
        }
        let rows = |slot: usize, tokens: &[u32]| tokens.iter().map(|&t| (slot, t)).collect::<Vec<_>>();
        engine.reset(0)?;
        engine.reset(1)?;
        for chunk in head.chunks(MAX_ROWS) {
            engine.cycle(&rows(0, chunk), false, Heads::Last)?;
        }
        let start = self.clock.now();
        let with_kv = engine.snapshot(0, true)?;
        let snapshot_milliseconds = self.clock.seconds_since(start) * 1e3;
        let without_kv = engine.snapshot(0, false)?;
        let bits = |engine: &DecoderService<'_, A>| engine.logits(0).iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        engine.cycle(&rows(0, tail), false, Heads::Last)?;
        let reference = bits(engine);
        let start = self.clock.now();
        engine.restore(1, &with_kv)?;
        let restore_milliseconds = self.clock.seconds_since(start) * 1e3;
        engine.cycle(&rows(1, tail), false, Heads::Last)?;
        let other_slot_exact = bits(engine) == reference;
        engine.restore(0, &without_kv)?;
        engine.cycle(&rows(0, tail), false, Heads::Last)?;
        let own_slot_exact = bits(engine) == reference;
        Ok(SnapshotPoint::new(head.len(), with_kv.target().bytes(), snapshot_milliseconds, restore_milliseconds, other_slot_exact, own_slot_exact))
    }
}

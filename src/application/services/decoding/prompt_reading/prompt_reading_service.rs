use crate::domain::app_error::app_error_types::AppError;
use crate::domain::decoding::decoding_constants::MAX_ROWS;
use crate::domain::decoding::decoding_types::{CycleRows, Heads};
use crate::domain::interface::services::decoder_service_interface::DecoderServiceInterface;

#[derive(Default)]
pub struct PromptReadingService {
    rows: CycleRows,
}

impl PromptReadingService {
    pub fn read(&mut self, decoder: &mut impl DecoderServiceInterface, slot: usize, prompt: &[u32], prefetch: bool) -> Result<u32, AppError> {
        let mut next = 0;
        for (c, chunk) in prompt.chunks(MAX_ROWS).enumerate() {
            if prefetch {
                decoder.prefetch(prompt, Self::chunk_after(prompt.len(), c))?;
            }
            self.rows.clear();
            self.rows.extend(chunk.iter().map(|&token| (slot, token)));
            next = decoder.cycle(&self.rows, false, Heads::Last)?.1.last().copied().unwrap_or(0);
            decoder.ingest(&[(slot, 0, self.rows.len())])?;
        }
        Ok(next)
    }

    pub fn chunk_after(len: usize, c: usize) -> std::ops::Range<usize> {
        ((c + 1) * MAX_ROWS).min(len)..((c + 2) * MAX_ROWS).min(len)
    }
}

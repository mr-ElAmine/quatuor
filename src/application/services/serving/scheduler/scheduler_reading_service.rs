use crate::domain::decoding::decoding_constants::MAX_ROWS;
use crate::domain::decoding::decoding_types::CycleRows;
use crate::domain::decoding::decoding_types::{ReadingLeaders, ReadingParts};

#[derive(Default)]
pub struct SchedulerReadingService<'a> {
    leaders: ReadingLeaders<'a>,
    rows: CycleRows,
    parts: ReadingParts,
}

impl<'a> SchedulerReadingService<'a> {
    pub fn nominate(&mut self, head: &'a [u32], slot: usize, read: usize) {
        match self.leaders.iter_mut().find(|l| l.0 == head) {
            Some(leader) if leader.2 < read => *leader = (head, slot, read),
            Some(_) => {}
            None => self.leaders.push((head, slot, read)),
        }
    }

    pub fn add(&mut self, slot: usize, prompt: &[u32], head: usize, read: usize) -> bool {
        let end = if read < head {
            if !self.leaders.iter().any(|l| l.1 == slot) {
                return true;
            }
            head
        } else {
            prompt.len()
        };
        let count = (end - read).min(MAX_ROWS - self.rows.len());
        if count == 0 {
            return false;
        }
        self.parts.push((slot, self.rows.len(), count));
        self.rows.extend(prompt[read..read + count].iter().map(|&t| (slot, t)));
        true
    }

    pub fn into_parts(self) -> ReadingParts {
        self.parts
    }

    pub fn parts(&self) -> &[(usize, usize, usize)] {
        &self.parts
    }

    pub fn rows(&self) -> &[(usize, u32)] {
        &self.rows
    }
}

use std::fmt;

use crate::domain::kernel::kernel_types::Kernel;

/// The name of a dispatch in the profile and in the skip filter: V1's label, a part of the model and its kernel.
#[derive(Clone, Copy)]
pub struct Label<'a> {
    /// The tensor kind (`attn_q`) or the expert part (`experts gate+up`); empty when the kernel alone names it.
    part: &'a str,
    kernel: Kernel,
}

impl<'a> Label<'a> {
    pub fn new(part: &'a str, kernel: Kernel) -> Self {
        Self { part, kernel }
    }

    /// The label of a dispatch that its kernel alone names.
    pub fn kernel(kernel: Kernel) -> Self {
        Self { part: "", kernel }
    }

    pub fn to_kernel(self) -> Kernel {
        self.kernel
    }
}

impl fmt::Display for Label<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.part.is_empty() { write!(formatter, "{}", self.kernel) } else { write!(formatter, "{} {}", self.part, self.kernel) }
    }
}

use crate::application::services::infrastructure::gpu::gpu_profile_service::ProfileTotals;
use crate::application::services::profile::profile_error_code::PROFILE_MISSING;
use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::interface::services::console_service_interface::ConsoleServiceInterface;

pub struct ProfileService<'a> {
    console: &'a dyn ConsoleServiceInterface,
}

impl<'a> ProfileService<'a> {
    pub fn new(console: &'a dyn ConsoleServiceInterface) -> Self {
        Self { console }
    }

    pub fn finish(&self, profile: Option<ProfileTotals>, cycles: usize) -> Result<(), AppError> {
        self.print(profile.or_fail(PROFILE_MISSING, || String::from("the profile was on"))?, cycles)
    }

    /// Prints a profile of `cycles` cycles, the most costly label first.
    pub fn print(&self, profile: ProfileTotals, cycles: usize) -> Result<(), AppError> {
        let total: f64 = profile.values().map(|&(_, s)| s).sum();
        let mut lines: Vec<_> = profile.into_iter().collect();
        lines.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
        self.console.out_line(&format!("profile of {cycles} cycles, {:.2} ms of GPU per cycle:", total * 1e3 / cycles as f64))?;
        for (label, (count, seconds)) in lines {
            let per_cycle = seconds * 1e3 / cycles as f64;
            self.console.out_line(&format!(
                "{per_cycle:8.3} ms {:5.1} %  {:5} x {:7.1} us  {label}",
                100.0 * seconds / total,
                count / cycles,
                seconds * 1e6 / count as f64
            ))?;
        }
        Ok(())
    }
}

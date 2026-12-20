use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::gpu::gpu_types::{Bind, GpuQueue, Launch};
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::interface::services::clock_service_interface::ClockServiceInterface;
use crate::domain::interface::services::console_service_interface::ConsoleServiceInterface;
use crate::domain::interface::services::random_service_interface::RandomServiceInterface;
use crate::domain::kernel::kernel_abi_types::{LabFmaParams, LabStreamParams};
use crate::domain::kernel::lab_kernel_types::{LabKernel, MachineKernel};
use crate::domain::lab::lab_types::{ArithmeticPeak, BandwidthPoint, DispatchCost, Fluidity, Timing};

pub struct MachineUseCase<'a> {
    clock: &'a dyn ClockServiceInterface,
    random: &'a dyn RandomServiceInterface,
    console: &'a dyn ConsoleServiceInterface,
}

impl<'a> MachineUseCase<'a> {
    pub fn new(clock: &'a dyn ClockServiceInterface, random: &'a dyn RandomServiceInterface, console: &'a dyn ConsoleServiceInterface) -> Self {
        Self { clock, random, console }
    }

    /// Read bandwidth of the GPU over a buffer of `buffer_bytes`, for several thread grains.
    pub fn bandwidth<A: GpuInfrastructureInterface>(
        &self,
        gpu: &mut GpuService<A>,
        buffer_bytes: usize,
        repeats: usize,
    ) -> Result<Vec<BandwidthPoint>, AppError> {
        let pipeline = LabKernel::Machine(MachineKernel::ReadStream);
        let mut source = gpu.buffer(buffer_bytes)?;
        // Real pages: an untouched zero-filled buffer would not exercise the memory.
        let settled = gpu.settle(None)?;
        self.random.fill_words(0x9E37_79B9_7F4A_7C15, gpu.write::<u64>(&mut source, &settled));
        let mut points = Vec::new();
        for bytes_per_thread in [1 << 10, 1 << 12, 1 << 14, 1 << 16, 1 << 18, 1 << 20] {
            let threads = buffer_bytes / bytes_per_thread;
            if threads < 32 {
                continue;
            }
            let sums = gpu.buffer(threads * 4)?;
            let params = LabStreamParams { vectors_per_thread: (bytes_per_thread / 16) as u32 };
            let binds = [Bind::from(&source), Bind::from(&sums)];
            let mut samples = Vec::with_capacity(repeats);
            for _ in 0..repeats {
                let mut commands = gpu.commands(GpuQueue::Main)?;
                gpu.dispatch_lab(&mut commands, pipeline, &binds, &params, Launch::linear(threads / 32, 32))?;
                samples.push(gpu.finish(commands)?.1.seconds());
            }
            let timing = Timing::of(samples);
            points.push(BandwidthPoint::new(buffer_bytes, bytes_per_thread, threads, buffer_bytes as f64 / timing.best() / 1e9, timing));
        }
        Ok(points)
    }

    /// Fixed cost of a dispatch inside a command buffer, and of a whole command buffer round trip.
    pub fn dispatch_cost<A: GpuInfrastructureInterface>(&self, gpu: &mut GpuService<A>, dispatches: usize, repeats: usize) -> Result<DispatchCost, AppError> {
        let pipeline = LabKernel::Machine(MachineKernel::Noop);
        let target = gpu.buffer(32 * 4)?;
        let mut run = |count: usize| -> Result<(f64, f64), AppError> {
            let started = self.clock.now();
            let mut commands = gpu.commands(GpuQueue::Main)?;
            for _ in 0..count {
                gpu.dispatch_lab(&mut commands, pipeline, &[Bind::from(&target)], &(), Launch::linear(1, 32))?;
            }
            let timing = gpu.finish(commands)?.1;
            Ok((timing.seconds(), self.clock.seconds_since(started)))
        };
        let mut gpu_many = Vec::new();
        let mut wall_many = Vec::new();
        let mut wall_one = Vec::new();
        for _ in 0..repeats {
            let (gpu_time, wall) = run(dispatches)?;
            gpu_many.push(gpu_time);
            wall_many.push(wall);
            wall_one.push(run(1)?.1);
        }
        Ok(DispatchCost::new(
            dispatches,
            Timing::of(gpu_many).median() / dispatches as f64 * 1e6,
            Timing::of(wall_many).median() / dispatches as f64 * 1e6,
            Timing::of(wall_one).median() * 1e6,
        ))
    }

    /// The waits of the probes sent over `seconds`: one dispatch of `lab_noop` every `interval`,
    /// timed on the host clock from its commit to its completion. Another application's GPU
    /// work waits about as long behind the work already queued, so this is a proxy of how fluid
    /// the display and the other applications stay. Prints the worst waits every 5 seconds.
    pub fn fluidity<A: GpuInfrastructureInterface>(&self, gpu: &mut GpuService<A>, seconds: f64, interval: f64) -> Result<Fluidity, AppError> {
        let pipeline = LabKernel::Machine(MachineKernel::Noop);
        let target = gpu.buffer(32 * 4)?;
        let summary = |waits: &[f64], seconds: f64| {
            let mut sorted = waits.to_vec();
            sorted.sort_by(f64::total_cmp);
            let at = |q: f64| 1e3 * sorted[((sorted.len() - 1) as f64 * q).round() as usize];
            Fluidity::new(
                seconds,
                interval * 1e3,
                sorted.len(),
                at(0.5),
                at(0.9),
                at(0.99),
                at(1.0),
                100.0 * sorted.iter().filter(|&&w| w > 1.0 / 60.0).count() as f64 / sorted.len() as f64,
            )
        };
        let begun = self.clock.now();
        let mut next = 0.0;
        let mut waits = Vec::new();
        let mut window = Vec::new();
        while self.clock.seconds_since(begun) < seconds {
            let rest = next - self.clock.seconds_since(begun);
            if rest > 0.0 {
                self.clock.sleep(rest);
            }
            let sent = self.clock.now();
            let mut commands = gpu.commands(GpuQueue::Main)?;
            gpu.dispatch_lab(&mut commands, pipeline, &[Bind::from(&target)], &(), Launch::linear(1, 32))?;
            gpu.finish(commands)?;
            let wait = self.clock.seconds_since(sent);
            waits.push(wait);
            window.push(wait);
            // A probe that waited longer than the interval sends the next one at once, without
            // a backlog.
            next = (next + interval).max(self.clock.seconds_since(begun));
            if window.len() as f64 * interval >= 5.0 {
                let w = summary(&window, 5.0);
                self.console.out_line(&format!(
                    "{:>5.0} s  median {:.2} ms  p99 {:.2} ms  max {:.2} ms  over a frame {:.1} %",
                    self.clock.seconds_since(begun),
                    w.median(),
                    w.p99(),
                    w.max(),
                    w.over_frame_percent()
                ))?;
                window.clear();
            }
        }
        Ok(summary(&waits, self.clock.seconds_since(begun)))
    }

    /// Multiply-adds per second with every operand in registers: plain FMA, then the 8x8 matrix form.
    pub fn arithmetic_peak<A: GpuInfrastructureInterface>(gpu: &mut GpuService<A>, repeats: usize) -> Result<Vec<ArithmeticPeak>, AppError> {
        let threads = 1 << 18;
        let iterations = 1 << 14;
        let output = gpu.buffer(threads * 4)?;
        let params = LabFmaParams { iterations };
        let mut peaks = Vec::new();
        // Multiply-adds per thread and per iteration: two float4 FMAs, or one 8x8x8 product over 32 lanes.
        for (kernel, per_thread_iteration) in [
            (MachineKernel::FmaPeak, 8.0),
            (MachineKernel::FmaPeak8, 8.0),
            (MachineKernel::FmaPeak8Half, 8.0),
            (MachineKernel::MmaPeak, 16.0),
            (MachineKernel::MmaPeak4, 16.0),
            (MachineKernel::MmaPeak4Half, 16.0),
            (MachineKernel::MmaPeak4Mixed, 16.0),
        ] {
            let pipeline = LabKernel::Machine(kernel);
            let mut samples = Vec::with_capacity(repeats);
            for _ in 0..repeats {
                let mut commands = gpu.commands(GpuQueue::Main)?;
                gpu.dispatch_lab(&mut commands, pipeline, &[Bind::from(&output)], &params, Launch::linear(threads / 256, 256))?;
                samples.push(gpu.finish(commands)?.1.seconds());
            }
            let timing = Timing::of(samples);
            peaks.push(ArithmeticPeak::new(kernel.to_string(), threads, threads as f64 * f64::from(iterations) * per_thread_iteration / timing.best(), timing));
        }
        Ok(peaks)
    }

    /// For each lane of a SIMD group, the (row, column) of the first of its two matrix elements.
    pub fn lane_map<A: GpuInfrastructureInterface>(gpu: &mut GpuService<A>) -> Result<Vec<(usize, usize)>, AppError> {
        let pipeline = LabKernel::Machine(MachineKernel::LaneProbe);
        let output = gpu.buffer(64 * 4)?;
        let mut commands = gpu.commands(GpuQueue::Main)?;
        gpu.dispatch_lab(&mut commands, pipeline, &[Bind::from(&output)], &(), Launch::linear(1, 32))?;
        let (settled, _) = gpu.finish(commands)?;
        let stored = gpu.read::<f32>(&output, &settled);
        let mut map = vec![(usize::MAX, usize::MAX); 32];
        for (index, value) in stored.iter().enumerate().take(64) {
            let value = *value as usize;
            if value.is_multiple_of(2) {
                map[value / 2] = (index / 8, index % 8);
            }
        }
        Ok(map)
    }
}

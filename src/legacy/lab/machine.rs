//! What the GPU itself gives: read bandwidth, cost of a dispatch, arithmetic peak.

use std::cell::RefCell;
use std::time::{Duration, Instant};

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use serde::Serialize;

use super::Timing;
use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::domain::gpu::gpu_types::{Bind, GpuQueue, Launch};
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::legacy::gpu::KernelNames;
use crate::legacy::legacy_shim::LegacyResult;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct StreamParams {
    vectors_per_thread: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FmaParams {
    iterations: u32,
}

#[derive(Debug, Serialize)]
pub struct BandwidthPoint {
    pub buffer_bytes: usize,
    pub bytes_per_thread: usize,
    pub threads: usize,
    pub gigabytes_per_second: f64,
    pub timing: Timing,
}

/// Read bandwidth of the GPU over a buffer of `buffer_bytes`, for several thread grains.
pub fn bandwidth<A: GpuInfrastructureInterface>(gpu: &RefCell<GpuService<A>>, buffer_bytes: usize, repeats: usize) -> Result<Vec<BandwidthPoint>> {
    let pipeline = KernelNames::default().lab_kernel("lab_read_stream")?;
    let mut source = gpu.borrow().buffer(buffer_bytes).legacy()?;
    // Real pages: an untouched zero-filled buffer would not exercise the memory.
    let settled = gpu.borrow_mut().settle(None).legacy()?;
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    for word in gpu.borrow().write::<u64>(&mut source, &settled) {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *word = state;
    }
    let mut points = Vec::new();
    for bytes_per_thread in [1 << 10, 1 << 12, 1 << 14, 1 << 16, 1 << 18, 1 << 20] {
        let threads = buffer_bytes / bytes_per_thread;
        if threads < 32 {
            continue;
        }
        let sums = gpu.borrow().buffer(threads * 4).legacy()?;
        let params = StreamParams { vectors_per_thread: (bytes_per_thread / 16) as u32 };
        let binds = [Bind::from(&source), Bind::from(&sums)];
        let mut samples = Vec::with_capacity(repeats);
        for _ in 0..repeats {
            let mut commands = gpu.borrow_mut().commands(GpuQueue::Main).legacy()?;
            gpu.borrow_mut().dispatch_lab(&mut commands, pipeline, &binds, &params, Launch::linear(threads / 32, 32)).legacy()?;
            samples.push(gpu.borrow_mut().finish(commands).legacy()?.1.seconds());
        }
        let timing = Timing::of(samples);
        points.push(BandwidthPoint { buffer_bytes, bytes_per_thread, threads, gigabytes_per_second: buffer_bytes as f64 / timing.best / 1e9, timing });
    }
    Ok(points)
}

#[derive(Debug, Serialize)]
pub struct DispatchCost {
    pub dispatches: usize,
    pub gpu_microseconds_each: f64,
    pub wall_microseconds_each: f64,
    pub empty_command_wall_microseconds: f64,
}

/// Fixed cost of a dispatch inside a command buffer, and of a whole command buffer round trip.
pub fn dispatch_cost<A: GpuInfrastructureInterface>(gpu: &RefCell<GpuService<A>>, dispatches: usize, repeats: usize) -> Result<DispatchCost> {
    let pipeline = KernelNames::default().lab_kernel("lab_noop")?;
    let target = gpu.borrow().buffer(32 * 4).legacy()?;
    let run = |count: usize| -> Result<(f64, f64)> {
        let started = Instant::now();
        let mut commands = gpu.borrow_mut().commands(GpuQueue::Main).legacy()?;
        for _ in 0..count {
            gpu.borrow_mut().dispatch_lab(&mut commands, pipeline, &[Bind::from(&target)], &(), Launch::linear(1, 32)).legacy()?;
        }
        let timing = gpu.borrow_mut().finish(commands).legacy()?.1;
        Ok((timing.seconds(), started.elapsed().as_secs_f64()))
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
    Ok(DispatchCost {
        dispatches,
        gpu_microseconds_each: Timing::of(gpu_many).median / dispatches as f64 * 1e6,
        wall_microseconds_each: Timing::of(wall_many).median / dispatches as f64 * 1e6,
        empty_command_wall_microseconds: Timing::of(wall_one).median * 1e6,
    })
}

/// How long a tiny GPU task waits while other work runs, in milliseconds.
#[derive(Debug, Serialize)]
pub struct Fluidity {
    pub seconds: f64,
    pub interval_milliseconds: f64,
    pub probes: usize,
    pub median: f64,
    pub p90: f64,
    pub p99: f64,
    pub max: f64,
    /// Share of the probes that waited longer than one frame at 60 Hz (16.7 ms).
    pub over_frame_percent: f64,
}

/// The waits of the probes sent over `seconds`: one dispatch of `lab_noop` every `interval`,
/// timed on the host clock from its commit to its completion. Another application's GPU
/// work waits about as long behind the work already queued, so this is a proxy of how fluid
/// the display and the other applications stay. Prints the worst waits every 5 seconds.
pub fn fluidity<A: GpuInfrastructureInterface>(gpu: &RefCell<GpuService<A>>, seconds: f64, interval: Duration) -> Result<Fluidity> {
    let pipeline = KernelNames::default().lab_kernel("lab_noop")?;
    let target = gpu.borrow().buffer(32 * 4).legacy()?;
    let summary = |waits: &[f64], seconds: f64| {
        let mut sorted = waits.to_vec();
        sorted.sort_by(f64::total_cmp);
        let at = |q: f64| 1e3 * sorted[((sorted.len() - 1) as f64 * q).round() as usize];
        Fluidity {
            seconds,
            interval_milliseconds: interval.as_secs_f64() * 1e3,
            probes: sorted.len(),
            median: at(0.5),
            p90: at(0.9),
            p99: at(0.99),
            max: at(1.0),
            over_frame_percent: 100.0 * sorted.iter().filter(|&&w| w > 1.0 / 60.0).count() as f64 / sorted.len() as f64,
        }
    };
    let begun = Instant::now();
    let mut next = begun;
    let mut waits = Vec::new();
    let mut window = Vec::new();
    while begun.elapsed().as_secs_f64() < seconds {
        if let Some(rest) = next.checked_duration_since(Instant::now()) {
            std::thread::sleep(rest);
        }
        let sent = Instant::now();
        let mut commands = gpu.borrow_mut().commands(GpuQueue::Main).legacy()?;
        gpu.borrow_mut().dispatch_lab(&mut commands, pipeline, &[Bind::from(&target)], &(), Launch::linear(1, 32)).legacy()?;
        gpu.borrow_mut().finish(commands).legacy()?;
        let wait = sent.elapsed().as_secs_f64();
        waits.push(wait);
        window.push(wait);
        // A probe that waited longer than the interval sends the next one at once, without
        // a backlog.
        next = (next + interval).max(Instant::now());
        if window.len() as f64 * interval.as_secs_f64() >= 5.0 {
            let w = summary(&window, 5.0);
            println!(
                "{:>5.0} s  median {:.2} ms  p99 {:.2} ms  max {:.2} ms  over a frame {:.1} %",
                begun.elapsed().as_secs_f64(),
                w.median,
                w.p99,
                w.max,
                w.over_frame_percent
            );
            window.clear();
        }
    }
    Ok(summary(&waits, begun.elapsed().as_secs_f64()))
}

#[derive(Debug, Serialize)]
pub struct ArithmeticPeak {
    pub kernel: &'static str,
    pub threads: usize,
    pub multiply_adds_per_second: f64,
    pub timing: Timing,
}

/// Multiply-adds per second with every operand in registers: plain FMA, then the 8x8 matrix form.
pub fn arithmetic_peak<A: GpuInfrastructureInterface>(gpu: &RefCell<GpuService<A>>, repeats: usize) -> Result<Vec<ArithmeticPeak>> {
    let threads = 1 << 18;
    let iterations = 1 << 14;
    let output = gpu.borrow().buffer(threads * 4).legacy()?;
    let params = FmaParams { iterations };
    let mut peaks = Vec::new();
    // Multiply-adds per thread and per iteration: two float4 FMAs, or one 8x8x8 product over 32 lanes.
    for (kernel, per_thread_iteration) in [
        ("lab_fma_peak", 8.0),
        ("lab_fma_peak8", 8.0),
        ("lab_fma_peak8_half", 8.0),
        ("lab_mma_peak", 16.0),
        ("lab_mma_peak4", 16.0),
        ("lab_mma_peak4_half", 16.0),
        ("lab_mma_peak4_mixed", 16.0),
    ] {
        let pipeline = KernelNames::default().lab_kernel(kernel)?;
        let mut samples = Vec::with_capacity(repeats);
        for _ in 0..repeats {
            let mut commands = gpu.borrow_mut().commands(GpuQueue::Main).legacy()?;
            gpu.borrow_mut().dispatch_lab(&mut commands, pipeline, &[Bind::from(&output)], &params, Launch::linear(threads / 256, 256)).legacy()?;
            samples.push(gpu.borrow_mut().finish(commands).legacy()?.1.seconds());
        }
        let timing = Timing::of(samples);
        peaks.push(ArithmeticPeak {
            kernel,
            threads,
            multiply_adds_per_second: threads as f64 * f64::from(iterations) * per_thread_iteration / timing.best,
            timing,
        });
    }
    Ok(peaks)
}

/// For each lane of a SIMD group, the (row, column) of the first of its two matrix elements.
pub fn lane_map<A: GpuInfrastructureInterface>(gpu: &RefCell<GpuService<A>>) -> Result<Vec<(usize, usize)>> {
    let pipeline = KernelNames::default().lab_kernel("lab_lane_probe")?;
    let output = gpu.borrow().buffer(64 * 4).legacy()?;
    let mut commands = gpu.borrow_mut().commands(GpuQueue::Main).legacy()?;
    gpu.borrow_mut().dispatch_lab(&mut commands, pipeline, &[Bind::from(&output)], &(), Launch::linear(1, 32)).legacy()?;
    let (settled, _) = gpu.borrow_mut().finish(commands).legacy()?;
    let stored = gpu.borrow().read::<f32>(&output, &settled);
    let mut map = vec![(usize::MAX, usize::MAX); 32];
    for (index, value) in stored.iter().enumerate().take(64) {
        let value = *value as usize;
        if value.is_multiple_of(2) {
            map[value / 2] = (index / 8, index % 8);
        }
    }
    Ok(map)
}

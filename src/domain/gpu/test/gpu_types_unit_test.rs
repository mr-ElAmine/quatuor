use crate::domain::gpu::gpu_types::{Bind, GpuTiming, Launch};

#[test]
fn a_linear_launch_spreads_along_x_without_threadgroup_memory() {
    assert_eq!(Launch::linear(7, 256), Launch::new([7, 1, 1], [256, 1, 1], 0));
}

#[test]
fn a_bind_moves_further_from_its_offset() {
    let buffer = [0u8; 4];
    let bind = Bind::new(&buffer, 16).at(32);
    assert_eq!(bind.offset(), 48);
    assert!(std::ptr::eq(bind.buffer(), &raw const buffer));
    assert_eq!(Bind::from(&buffer).offset(), 0);
}

#[test]
fn a_timing_lasts_from_its_start_to_its_end() {
    let timing = GpuTiming::new(1.25, 3.5, None);
    assert!((timing.seconds() - 2.25).abs() < f64::EPSILON);
    assert_eq!(timing.dispatches(), None);
    let timed = GpuTiming::new(0.0, 1.0, Some(vec![(String::from("argmax"), 0.5)]));
    assert_eq!(timed.dispatches(), Some(&[(String::from("argmax"), 0.5)][..]));
}

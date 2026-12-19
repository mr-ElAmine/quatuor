use std::sync::Arc;

use mockall::predicate::eq;

use crate::application::services::infrastructure::clock::test::clock_mock::MockClockService;
use crate::application::services::infrastructure::gpu::gpu_profile_service::GpuProfileService;
use crate::application::services::infrastructure::gpu::test::gpu_infrastructure_mock::GpuCall;
use crate::application::services::infrastructure::gpu::test::gpu_infrastructure_mock::GpuCalls;
use crate::application::services::infrastructure::gpu::test::gpu_infrastructure_mock::GpuInfrastructureMock;
use crate::domain::clock::clock_types::Instant;
use crate::domain::gpu::gpu_types::GpuTimer;
use crate::domain::gpu::gpu_types::GpuTiming;

#[test]
fn the_tick_is_measured_once_over_a_50_ms_sleep() {
    let mut clock = MockClockService::new();
    clock.expect_now().times(1).return_const(Instant::new(4.0));
    clock.expect_sleep().with(eq(0.05)).times(1).return_const(());
    clock.expect_seconds_since().with(eq(Instant::new(4.0))).times(1).return_const(0.0625);
    let calls = GpuCalls::default();
    let adapter = GpuInfrastructureMock::new(Arc::clone(&calls), 1024);
    let mut profile = GpuProfileService::new(Arc::new(clock), 2048);
    assert_eq!(profile.timer(&adapter), GpuTimer::new(2048, 0.0625));
    assert_eq!(profile.timer(&adapter), GpuTimer::new(2048, 0.0625));
    assert_eq!(*calls.lock().unwrap(), [GpuCall::SampleTimestamps, GpuCall::SampleTimestamps]);
}

#[test]
fn each_timed_dispatch_adds_its_time_to_its_label() {
    let mut profile = GpuProfileService::new(Arc::new(MockClockService::new()), 2048);
    let dispatches = vec![(String::from("argmax"), 0.25), (String::from("attn_q column_q8_0_r8"), 0.5), (String::from("argmax"), 0.125)];
    profile.add(&GpuTiming::new(0.0, 1.0, Some(dispatches)));
    profile.add(&GpuTiming::new(0.0, 1.0, None));
    let totals: Vec<(String, (usize, f64))> = profile.totals().into_iter().collect();
    assert_eq!(totals, [(String::from("argmax"), (2, 0.375)), (String::from("attn_q column_q8_0_r8"), (1, 0.5))]);
}

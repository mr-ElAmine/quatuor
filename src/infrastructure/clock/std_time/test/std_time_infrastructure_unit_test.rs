use crate::domain::interface::infrastructure::clock_infrastructure_interface::ClockInfrastructureInterface;
use crate::infrastructure::clock::std_time::std_time_infrastructure::StdTimeInfrastructure;

/// 2026-01-01T00:00:00Z: any reading of this machine's clock comes later.
const START_OF_2026: u64 = 1_767_225_600;

#[test]
fn unix_seconds_reads_the_wall_clock() {
    assert!(StdTimeInfrastructure.unix_seconds() > START_OF_2026);
}

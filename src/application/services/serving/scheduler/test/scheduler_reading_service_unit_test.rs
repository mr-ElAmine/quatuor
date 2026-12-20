use crate::application::services::serving::scheduler::scheduler_reading_service::SchedulerReadingService;
use crate::domain::decoding::decoding_constants::MAX_ROWS;

#[test]
fn only_the_furthest_reader_completes_each_shared_head() {
    let mut reading = SchedulerReadingService::default();
    let first = [1, 2, 3, 4];
    let second = [1, 2, 3, 5];
    let third = [1, 2, 3, 6];
    let other = [7, 8, 9];
    reading.nominate(&first[..3], 0, 0);
    reading.nominate(&second[..3], 1, 1);
    reading.nominate(&third[..3], 2, 1);
    reading.nominate(&other[..2], 3, 0);
    assert!(reading.add(0, &first, 3, 0));
    assert!(reading.add(1, &second, 3, 1));
    assert!(reading.add(2, &third, 3, 1));
    assert!(reading.add(3, &other, 2, 0));
    assert_eq!(reading.rows(), [(1, 2), (1, 3), (3, 7), (3, 8)]);
    assert_eq!(reading.into_parts().as_slice(), [(1, 0, 2), (3, 2, 2)]);
}

#[test]
fn the_cycle_shares_its_row_budget_in_slot_order() {
    let mut reading = SchedulerReadingService::default();
    assert!(reading.add(0, &[1; MAX_ROWS], 2, 2));
    assert!(reading.add(1, &[4, 5, 6], 0, 0));
    assert!(!reading.add(2, &[7], 0, 0));
    assert_eq!(reading.parts(), [(0, 0, MAX_ROWS - 2), (1, MAX_ROWS - 2, 2)]);
    assert_eq!(&reading.rows()[MAX_ROWS - 2..], [(1, 4), (1, 5)]);
}

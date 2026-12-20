use crate::application::services::serving::scheduler::scheduler_admission_service::{SchedulerAdmissionService, Start};

#[test]
fn an_exact_match_a_mismatch_and_an_empty_prefix_leave_the_oldest_slot() {
    let mut admission = SchedulerAdmissionService::new(&[1, 2, 3], 5);
    admission.consider(&[1, 2, 3], 0, Start::Live);
    admission.consider(&[1, 9], 1, Start::Mark);
    admission.consider(&[], 3, Start::Head(0));
    assert!(matches!(admission.selected(), (0, 5, Start::Fresh)));
}

#[test]
fn the_first_longest_strict_prefix_wins() {
    let mut admission = SchedulerAdmissionService::new(&[1, 2, 3, 4], 0);
    admission.consider(&[1], 0, Start::Live);
    admission.consider(&[1, 2], 1, Start::Mark);
    admission.consider(&[1, 2], 2, Start::Live);
    admission.consider(&[1, 2], 0, Start::Head(3));
    assert!(matches!(admission.selected(), (2, 1, Start::Mark)));
}

#[test]
fn a_longer_shared_head_goes_to_the_oldest_slot() {
    let mut admission = SchedulerAdmissionService::new(&[8, 9, 10], 2);
    admission.consider(&[8], 1, Start::Mark);
    admission.consider(&[8, 9], 2, Start::Head(3));
    assert!(matches!(admission.selected(), (2, 2, Start::Head(3))));
}

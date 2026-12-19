use crate::domain::clock::clock_types::Instant;

#[test]
fn seconds_since_is_the_difference_of_the_readings() {
    assert_eq!(Instant::new(2.5).seconds_since(Instant::new(1.25)), 1.25);
}

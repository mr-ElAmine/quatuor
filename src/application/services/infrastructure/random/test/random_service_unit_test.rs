use crate::application::services::infrastructure::random::random_service::RandomService;
use crate::application::services::infrastructure::random::test::random_mock::{MockRandomInfrastructure, MockRandomService};
use crate::domain::interface::services::random_service_interface::RandomServiceInterface;

#[test]
fn the_seed_and_the_buffer_reach_the_adapter() {
    let mut adapter = MockRandomInfrastructure::new();
    adapter.expect_fill_uniform().times(1).returning(|seed, out| {
        assert_eq!(seed, 23);
        out.fill(0.25);
    });
    let service = RandomService::new(Box::new(adapter));
    assert_eq!(service.noise(23, 5), vec![0.25; 5]);
}

#[test]
fn noise_initializes_all_values() {
    let mut random = MockRandomService::new();
    random.expect_fill_uniform().times(1).returning(|_, out| out.fill(-0.25));
    assert_eq!(random.noise(71, 3), vec![-0.25; 3]);
}

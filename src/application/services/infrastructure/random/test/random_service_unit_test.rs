use mockall::predicate::eq;

use crate::application::services::infrastructure::random::random_service::RandomService;
use crate::application::services::infrastructure::random::test::random_mock::MockRandomInputs;
use crate::domain::interface::services::random_service_interface::RandomServiceInterface;

fn scripted_inputs() -> MockRandomInputs {
    let mut inputs = MockRandomInputs::new();
    inputs.expect_floats().with(eq(71), eq(3)).times(1).return_once(|_, _| vec![-0.25, 0.0, 0.75]);
    inputs
}

#[test]
fn noise_keeps_the_scripted_inputs_in_order() {
    let service = RandomService::new(Box::new(scripted_inputs()));
    assert_eq!(service.noise(71, 3), scripted_inputs().noise(71, 3));
}

#[test]
fn an_empty_input_requests_no_values() {
    let mut adapter = MockRandomInputs::new();
    adapter.expect_floats().with(eq(23), eq(0)).times(1).return_once(|_, _| Vec::new());
    let service = RandomService::new(Box::new(adapter));
    assert_eq!(service.noise(23, 0), Vec::<f32>::new());
}

#[test]
fn bandwidth_words_and_expert_indices_keep_their_order() {
    let mut adapter = MockRandomInputs::new();
    adapter.expect_words().with(eq(19), eq(3)).times(1).return_once(|_, _| vec![17, 0, u64::MAX]);
    adapter.expect_indices().with(eq(37), eq(8), eq(2)).times(1).return_once(|_, _, _| vec![6, 2]);
    let service = RandomService::new(Box::new(adapter));
    let mut words = [0; 3];
    service.fill_words(19, &mut words);
    assert_eq!(words, [17, 0, u64::MAX]);
    assert_eq!(service.sample(37, 8, 2), [6, 2]);
}

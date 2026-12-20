use std::collections::BTreeMap;

use crate::application::services::infrastructure::console::test::console_mock::MockConsoleService;
use crate::application::services::infrastructure::tokenizer::test::tokenizer_mock::TokenizerPromptsMock;
use crate::application::services::serving::queue::queue_service::QueueService;
use crate::domain::http::http_types::HttpMethod;
use crate::domain::settings::serve_settings_types::ServerSettings;
use crate::domain::text::chat_types::Effort;
use crate::entrypoints::api::api_root::api_root_entrypoint::ApiRootEntrypoint;
use crate::entrypoints::api::test::exchange_mock::MockExchange;
use crate::test::fixed_clock_mock::FixedClock;

#[test]
fn only_public_messages_reach_the_client() {
    let (jobs, _inbox) = QueueService::open();
    let mut exchange = MockExchange::new();
    exchange.expect_method().return_const(HttpMethod::Post);
    exchange.expect_path().return_const("/v1/chat/completions".to_owned());
    exchange.expect_read_body().times(1).return_once(|_| Ok(br#"{"messages":[{"role":"x","content":"?"}]}"#.to_vec()));
    exchange.expect_respond_json().times(1).return_once(|status, body| {
        assert_eq!(status, 400);
        assert_eq!(body, br#"{"error":{"message":"unknown role \"x\"","type":"invalid_request_error"}}"#);
        Ok(())
    });
    let settings = ServerSettings::new(0, 3, Effort::Off, 1, 128, None);
    let tok = TokenizerPromptsMock::new(BTreeMap::new(), BTreeMap::new(), 0);
    ApiRootEntrypoint::new(&settings, &tok, &FixedClock, jobs, &MockConsoleService::new()).handle(&mut exchange);
}

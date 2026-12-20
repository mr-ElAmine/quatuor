use mockall::mock;

use crate::domain::app_error::app_error_types::AppError;
use crate::domain::http::http_types::{HttpExchangeInterface, HttpMethod};

type Written = Result<(), AppError>;
type ReadBody = Result<Vec<u8>, AppError>;

mock! {
    pub Exchange {}

    impl HttpExchangeInterface for Exchange {
        fn method(&self) -> HttpMethod;
        fn path(&self) -> &str;
        fn read_body(&mut self, limit: usize) -> ReadBody;
        fn respond_text(&mut self, text: &str) -> Written;
        fn respond_json(&mut self, status: u16, body: &[u8]) -> Written;
        fn stream_start(&mut self) -> Written;
        fn stream_chunk(&mut self, text: &str) -> Written;
        fn stream_end(&mut self) -> Written;
    }
}

use crate::domain::app_error::app_error_types::AppError;

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum HttpMethod {
    Get,
    Post,
    Other,
}

pub trait HttpExchangeInterface {
    fn method(&self) -> HttpMethod;
    fn path(&self) -> &str;
    fn read_body(&mut self, limit: usize) -> Result<Vec<u8>, AppError>;
    fn respond_text(&mut self, text: &str) -> Result<(), AppError>;
    fn respond_json(&mut self, status: u16, body: &[u8]) -> Result<(), AppError>;
    fn stream_start(&mut self) -> Result<(), AppError>;
    fn stream_chunk(&mut self, text: &str) -> Result<(), AppError>;
    fn stream_end(&mut self) -> Result<(), AppError>;
}

pub type RequestHandler<'a> = dyn Fn(&mut dyn HttpExchangeInterface) + Sync + 'a;
pub type ServerWork<'a> = Box<dyn FnOnce() -> Result<(), AppError> + 'a>;

use std::io::{Read, Write};
use std::thread;

use tiny_http::{Header, Method, Request, Response, Server};

use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::http::http_types::{HttpExchangeInterface, HttpMethod, RequestHandler, ServerWork};
use crate::domain::interface::infrastructure::server_infrastructure_interface::ServerInfrastructureInterface;
use crate::infrastructure::server::server_error_code::{SERVER_IO_FAILED, SERVER_LISTEN_FAILED};

pub struct TinyHttpInfrastructure;

impl ServerInfrastructureInterface for TinyHttpInfrastructure {
    fn serve(&self, port: u16, ready: ServerWork<'_>, handler: &RequestHandler<'_>, work: ServerWork<'_>) -> Result<(), AppError> {
        let server = match Server::http(("127.0.0.1", port)) {
            Ok(s) => s,
            Err(e) => return Err(AppError::new(SERVER_LISTEN_FAILED, format!("cannot listen on 127.0.0.1:{port}: {e}"))),
        };
        ready()?;
        thread::scope(|scope| {
            scope.spawn(|| {
                for request in server.incoming_requests() {
                    scope.spawn(move || handler(&mut Exchange::Pending(request)));
                }
            });
            let result = work();
            server.unblock();
            result
        })
    }
}

enum Exchange {
    Pending(Request),
    Streaming(Box<dyn Write + Send>),
    Done,
}

impl Exchange {
    fn take(&mut self) -> Result<Request, AppError> {
        if let Self::Pending(request) = std::mem::replace(self, Self::Done) {
            Ok(request)
        } else {
            Err(AppError::new(SERVER_IO_FAILED, "the response already started"))
        }
    }

    fn writer(&mut self) -> Result<&mut dyn Write, AppError> {
        match self {
            Self::Streaming(out) => Ok(&mut **out),
            Self::Pending(_) | Self::Done => Err(AppError::new(SERVER_IO_FAILED, "the stream has not started")),
        }
    }

    fn io(answer: std::io::Result<()>) -> Result<(), AppError> {
        if let Err(e) = answer {
            return Err(AppError::new(SERVER_IO_FAILED, e.to_string()));
        }
        Ok(())
    }
}

impl HttpExchangeInterface for Exchange {
    fn method(&self) -> HttpMethod {
        let Self::Pending(r) = self else { return HttpMethod::Other };
        if r.method() == &Method::Get {
            HttpMethod::Get
        } else if r.method() == &Method::Post {
            HttpMethod::Post
        } else {
            HttpMethod::Other
        }
    }

    fn path(&self) -> &str {
        let Self::Pending(r) = self else { return "" };
        r.url().split('?').next().unwrap_or_default()
    }

    fn read_body(&mut self, limit: usize) -> Result<Vec<u8>, AppError> {
        let Self::Pending(request) = self else { return Err(AppError::new(SERVER_IO_FAILED, "the request was answered")) };
        let mut body = Vec::new();
        Self::io(request.as_reader().take(limit as u64 + 1).read_to_end(&mut body).map(|_| ()))?;
        Ok(body)
    }

    fn respond_text(&mut self, text: &str) -> Result<(), AppError> {
        Self::io(self.take()?.respond(Response::from_string(text)))
    }

    fn respond_json(&mut self, status: u16, body: &[u8]) -> Result<(), AppError> {
        let header = Header::from_bytes("Content-Type", "application/json").ok().or_fail(SERVER_IO_FAILED, || String::from("a valid header"))?;
        Self::io(self.take()?.respond(Response::from_data(body.to_vec()).with_status_code(status).with_header(header)))
    }

    fn stream_start(&mut self) -> Result<(), AppError> {
        let mut out = self.take()?.into_writer();
        Self::io(out.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n\r\n"))?;
        *self = Self::Streaming(out);
        Ok(())
    }

    fn stream_chunk(&mut self, text: &str) -> Result<(), AppError> {
        let out = self.writer()?;
        write!(out, "{:x}\r\n{text}\r\n", text.len()).or_fail(SERVER_IO_FAILED, || String::from("the client left"))?;
        Self::io(out.flush())
    }

    fn stream_end(&mut self) -> Result<(), AppError> {
        let out = self.writer()?;
        Self::io(out.write_all(b"0\r\n\r\n"))?;
        Self::io(out.flush())
    }
}

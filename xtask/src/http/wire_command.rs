use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::time::Duration;

use regex::bytes::Regex;
use serde::Deserialize;

use crate::check::check_error_extension::OrFail;
use crate::check::check_error_types::{CheckError, Checked};
use crate::check::workspace_types::Workspace;
use crate::http::server_types::Server;
use crate::parity::parity_live_command::ParityLiveCommand;

/// G5 compares bytes, including chunk boundaries and the order and spelling of headers.
pub struct WireCommand {
    fields: [(Regex, &'static [u8]); 3],
}

#[derive(Deserialize)]
struct Corpus {
    order: Vec<WireRequest>,
}
#[derive(Deserialize)]
struct WireRequest {
    case: String,
    request_head_file: Option<String>,
    body_length: Option<usize>,
    body_prefix: Option<String>,
}

impl WireRequest {
    fn request(&self, folder: &Path) -> Checked<Vec<u8>> {
        let Some(head) = &self.request_head_file else {
            return Ok(fs::read(folder.join(format!("{}.request", self.case)))?);
        };
        let mut bytes = fs::read(folder.join(head))?;
        let size = self.body_length.or_fail(|| String::from("missing body length"))?;
        let prefix = self.body_prefix.as_ref().or_fail(|| String::from("missing body prefix"))?;
        let suffix = b"\"}]}";
        CheckError::require(size >= prefix.len() + suffix.len(), "short body")?;
        let end = bytes.len() + size - suffix.len();
        bytes.extend_from_slice(prefix.as_bytes());
        bytes.resize(end, b'a');
        bytes.extend_from_slice(suffix);
        Ok(bytes)
    }
}

impl WireCommand {
    pub(super) fn new() -> Checked<Self> {
        Ok(Self {
            fields: [
                (Regex::new(r#""created":\d+"#)?, br#""created":0"#),
                (Regex::new(r#""id":"chatcmpl-[0-9a-f]+""#)?, br#""id":"chatcmpl-X""#),
                (Regex::new(r#""timings":\{[^}]*\}"#)?, br#""timings":{}"#),
            ],
        })
    }

    fn masked(&self, data: &[u8]) -> Vec<u8> {
        self.fields.iter().fold(data.to_vec(), |value, (pattern, replacement)| pattern.replace_all(&value, *replacement).into_owned())
    }

    pub(super) fn normalize(&self, data: &[u8], head_only: bool) -> Checked<Vec<Vec<u8>>> {
        let mut headers = [httparse::EMPTY_HEADER; 64];
        let mut response = httparse::Response::new(&mut headers);
        let httparse::Status::Complete(offset) = response.parse(data).or_fail(|| String::from("invalid HTTP response"))? else {
            return Err(CheckError::new(String::from("incomplete HTTP response")));
        };
        let mut body = &data[offset..];
        let mut items = Vec::new();
        let mut chunked = false;
        for line in std::str::from_utf8(&data[..offset]).or_fail(|| String::from("invalid wire header"))?.split("\r\n") {
            chunked |= line == "Transfer-Encoding: chunked";
            if line.starts_with("Date: ") {
                items.push(b"Date: <date>".to_vec());
            } else if !head_only && line.starts_with("Content-Length: ") {
                CheckError::require(line == format!("Content-Length: {}", body.len()), "incorrect Content-Length")?;
                items.push(format!("Content-Length: {}", self.masked(body).len()).into_bytes());
            } else {
                items.push(line.as_bytes().to_vec());
            }
        }
        if !chunked {
            items.push(self.masked(body));
            return Ok(items);
        }
        while body != b"0\r\n\r\n" {
            let httparse::Status::Complete((start, size)) = httparse::parse_chunk_size(body).or_fail(|| String::from("bad chunk length"))? else {
                return Err(CheckError::new(String::from("missing final chunk")));
            };
            let end = start.checked_add(size as usize).or_fail(|| String::from("chunk size overflow"))?;
            CheckError::require(
                size > 0 && body.starts_with(format!("{size:x}\r\n").as_bytes()) && body.get(end..).is_some_and(|tail| tail.starts_with(b"\r\n")),
                "bad chunk framing",
            )?;
            items.push(self.masked(&body[start..end]));
            body = &body[end + 2..];
        }
        Ok(items)
    }

    fn play(request: &[u8]) -> Checked<Vec<u8>> {
        let mut socket = TcpStream::connect(Server::ADDRESS)?;
        let timeout = Some(Duration::from_secs(600));
        socket.set_read_timeout(timeout)?;
        socket.set_write_timeout(timeout)?;
        socket.write_all(request)?;
        let mut bytes = Vec::new();
        socket.read_to_end(&mut bytes)?;
        Ok(bytes)
    }

    pub fn verify(folder: &Path, live: bool) -> Checked {
        let corpus = &Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/http/v1");
        let list: Corpus = serde_json::from_slice(&fs::read(corpus.join("corpus.json"))?)?;
        let wire = Self::new()?;
        CheckError::require(list.order.len() == 64, "incomplete HTTP corpus")?;
        for case in list.order {
            let path = format!("{}.response", case.case);
            let request = case.request(corpus)?;
            if live {
                fs::write(folder.join(&path), Self::play(&request)?)?;
            }
            let normalized = |file: &Path| wire.normalize(&fs::read(file.join(&path))?, request.starts_with(b"HEAD "));
            CheckError::require(normalized(corpus)? == normalized(folder)?, format!("{} differs from the V1 response", folder.join(&path).display()))?;
        }
        writeln!(std::io::stdout(), "http-parity: 64 wire responses matched V1")?;
        Ok(())
    }

    pub fn run(workspace: &Workspace) -> Checked {
        for (name, binary) in [("v1", ParityLiveCommand::REFERENCE_BINARY), ("current", ParityLiveCommand::BINARY)] {
            let folder = workspace.path(".cache/http-parity").join(name);
            Server::check(workspace, binary, &folder, |_| Self::verify(&folder, true))?;
        }
        Ok(())
    }
}

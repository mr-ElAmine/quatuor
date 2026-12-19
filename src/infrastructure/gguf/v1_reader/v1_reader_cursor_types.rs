use crate::domain::app_error::app_error_types::AppError;
use crate::domain::model::model_gguf_types::GgufValue;
use crate::infrastructure::gguf::gguf_error_code::GGUF_FORMAT_INVALID;

/// V1's reader of a GGUF header: a position in the bytes of a shard, moved forward by each field it reads.
pub struct GgufCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> GgufCursor<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    /// The bytes read so far: the header's end once the tensor records are read.
    pub fn position(&self) -> usize {
        self.pos
    }

    fn end() -> AppError {
        AppError::new(GGUF_FORMAT_INVALID, "unexpected end of file")
    }

    pub fn take(&mut self, n: usize) -> Result<&'a [u8], AppError> {
        // V1 compared `pos + n` with the length; `checked_add` also refuses a length near `usize::MAX`.
        let Some(slice) = self.pos.checked_add(n).and_then(|end| self.data.get(self.pos..end)) else {
            return Err(Self::end());
        };
        self.pos += n;
        Ok(slice)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], AppError> {
        match self.take(N)?.first_chunk::<N>() {
            Some(bytes) => Ok(*bytes),
            None => Err(Self::end()),
        }
    }

    pub fn u32(&mut self) -> Result<u32, AppError> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    pub fn u64(&mut self) -> Result<u64, AppError> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    pub fn string(&mut self) -> Result<String, AppError> {
        let len = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.take(len)?).into_owned())
    }

    /// A metadata value of type `ty`: every integer as `U64` or `I64`, every float as `F64`.
    pub fn value(&mut self, ty: u32) -> Result<GgufValue, AppError> {
        Ok(match ty {
            0 => GgufValue::U64(u64::from(self.array::<1>()?[0])),
            1 => GgufValue::I64(i64::from(i8::from_le_bytes(self.array()?))),
            2 => GgufValue::U64(u64::from(u16::from_le_bytes(self.array()?))),
            3 => GgufValue::I64(i64::from(i16::from_le_bytes(self.array()?))),
            4 => GgufValue::U64(u64::from(self.u32()?)),
            5 => GgufValue::I64(i64::from(self.u32()? as i32)),
            6 => GgufValue::F64(f64::from(f32::from_le_bytes(self.array()?))),
            7 => GgufValue::Bool(self.array::<1>()?[0] != 0),
            8 => GgufValue::Str(self.string()?),
            9 => {
                let element = self.u32()?;
                let len = self.u64()? as usize;
                // A length past the file only reserves the first million values.
                let mut values = Vec::with_capacity(len.min(1 << 20));
                for _ in 0..len {
                    values.push(self.value(element)?);
                }
                GgufValue::Array(values)
            }
            10 => GgufValue::U64(self.u64()?),
            11 => GgufValue::I64(self.u64()? as i64),
            12 => GgufValue::F64(f64::from_le_bytes(self.array()?)),
            other => return Err(AppError::new(GGUF_FORMAT_INVALID, format!("unknown metadata type {other}"))),
        })
    }
}

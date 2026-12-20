use std::collections::BTreeMap;

use crate::application::services::model::model_config::model_config_service::ModelConfigService;
use crate::application::services::model::target_file::target_file_error_code::TARGET_FILE_TENSOR_INVALID;
use crate::application::services::model::target_file::target_file_error_code::TARGET_FILE_TENSOR_MISSING;
use crate::application::services::model::target_file::target_file_error_code::TARGET_FILE_VOCABULARY_INVALID;
use crate::application::services::model::target_file::validation::tensor_name_schema::TensorName;
use crate::domain::app_error::app_error_extension::Execution;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::files::files_types::FilePath;
use crate::domain::interface::services::gguf_service_interface::GgufServiceInterface;
use crate::domain::interface::services::target_file_service_interface::TargetFileServiceInterface;
use crate::domain::model::model_gguf_types::GgufModel;
use crate::domain::model::model_gguf_types::GgufTensor;
use crate::domain::model::model_gguf_types::GgufValue;
use crate::domain::model::model_types::ModelConfig;
use crate::domain::model::model_types::RowSelection;
use crate::domain::model::model_types::TensorRef;
use crate::domain::model::model_vocabulary_types::TokenizerVocabulary;
use crate::domain::quant::quant_column_types::ColumnMatrix;
use crate::domain::quant::quant_types::GgmlType;

/// The target's GGUF shards, mapped: every tensor typed with V1's checks, the hyperparameters, the vocabulary, the
/// tensors the engine loads, and the two embedding tables whose rows the engine reads on the CPU.
pub struct TargetFileService {
    model: GgufModel,
    every: BTreeMap<String, TensorRef>,
    tensors: Vec<TensorRef>,
    config: ModelConfig,
    vocabulary: TokenizerVocabulary,
    embedding: TensorRef,
    ple_table: TensorRef,
}

impl TargetFileService {
    /// Opens every `*.gguf` shard of the folder; fails as V1 did on a tensor of an unknown type, of part of a block,
    /// or past the end of its file, then on the vocabulary and the configuration.
    pub fn open(gguf: &dyn GgufServiceInterface, model_config: &ModelConfigService, folder: &FilePath) -> Result<Self, AppError> {
        let model = gguf.open(folder)?;
        let mut every = BTreeMap::new();
        for tensor in model.tensors().values() {
            let shard = model.shards().get(tensor.shard()).or_fail(TARGET_FILE_TENSOR_INVALID, || format!("tensor {} lies in no shard", tensor.name()))?;
            let typed = Self::typed(tensor, shard.bytes().len()).or_fail(TARGET_FILE_TENSOR_INVALID, || format!("invalid GGUF file {}", shard.path()))?;
            every.insert(typed.name().to_owned(), typed);
        }
        let vocabulary = Self::vocabulary_of(gguf, &model)?;
        let config = model_config.read(&model)?;
        let tensors = every.values().filter(|tensor| TensorName::new(tensor.name()).is_wanted(config.layers())).cloned().collect();
        let embedding = Self::find(&every, &TensorName::render_top("token_embd"))?.clone();
        let ple_table = Self::find(&every, &TensorName::render_top("per_layer_token_embd"))?.clone();
        Ok(Self { model, every, tensors, config, vocabulary, embedding, ple_table })
    }

    /// The typed view of a tensor of a shard of `file_len` bytes, with V1's checks of its type and its extent.
    fn typed(tensor: &GgufTensor, file_len: usize) -> Result<TensorRef, AppError> {
        let name = tensor.name();
        let format = GgmlType::from_id(tensor.type_id())
            .or_fail(TARGET_FILE_TENSOR_INVALID, || format!("unsupported GGML tensor type {}", tensor.type_id()))
            .or_fail(TARGET_FILE_TENSOR_INVALID, || format!("tensor {name}"))?;
        let dims: Vec<usize> = tensor.dims().iter().map(|&dim| dim as usize).collect();
        let row = format
            .row_bytes(dims.first().copied().unwrap_or(1))
            .or_fail(TARGET_FILE_TENSOR_INVALID, || "a row holds whole quantization blocks".to_owned())
            .or_fail(TARGET_FILE_TENSOR_INVALID, || format!("tensor {name}"))?;
        let start = tensor.offset() as usize;
        let end = dims
            .iter()
            .skip(1)
            .try_fold(row, |bytes, &dim| bytes.checked_mul(dim))
            .and_then(|bytes| start.checked_add(bytes))
            .filter(|&end| end <= file_len)
            .or_fail(TARGET_FILE_TENSOR_INVALID, || format!("tensor {name} runs past the end of the file"))?;
        Ok(TensorRef::target(name.to_owned(), format, dims, tensor.shard(), start..end))
    }

    /// The tokenizer's keys, read in V1's order.
    fn vocabulary_of(gguf: &dyn GgufServiceInterface, model: &GgufModel) -> Result<TokenizerVocabulary, AppError> {
        let name = gguf.meta_str(model, "tokenizer.ggml.model")?;
        let pre = gguf.meta_str(model, "tokenizer.ggml.pre")?;
        let tokens = Self::strings(model, "tokenizer.ggml.tokens")?;
        let types = gguf.meta_u64_array(model, "tokenizer.ggml.token_type")?;
        let merges = Self::strings(model, "tokenizer.ggml.merges")?;
        let eos = gguf.meta_u64(model, "tokenizer.ggml.eos_token_id")? as u32;
        Ok(TokenizerVocabulary::new(name, pre, tokens, types, merges, eos))
    }

    /// An array of strings of the metadata, with the texts of V1's tokenizer.
    fn strings(model: &GgufModel, key: &str) -> Result<Vec<String>, AppError> {
        let values = model.key_values().get(key).and_then(GgufValue::as_array).or_fail(TARGET_FILE_VOCABULARY_INVALID, || format!("missing {key}"))?;
        values.iter().map(|value| value.as_str().map(str::to_owned).or_fail(TARGET_FILE_VOCABULARY_INVALID, || format!("{key} holds a non-string"))).collect()
    }

    fn find<'m>(every: &'m BTreeMap<String, TensorRef>, name: &str) -> Result<&'m TensorRef, AppError> {
        every.get(name).or_fail(TARGET_FILE_TENSOR_MISSING, || format!("missing tensor {name}"))
    }

    /// The model's metadata and shards, for the diagnostics that print them.
    pub fn model(&self) -> &GgufModel {
        &self.model
    }

    /// Every tensor of the model, in name order.
    pub fn every_tensor(&self) -> &BTreeMap<String, TensorRef> {
        &self.every
    }

    /// The tensor of that name, among every tensor of the model.
    pub fn tensor(&self, name: &str) -> Result<&TensorRef, AppError> {
        Self::find(&self.every, name)
    }

    /// The stored bytes of a tensor.
    pub fn bytes(&self, tensor: &TensorRef) -> Result<&[u8], AppError> {
        let shard = self.model.shards().get(tensor.shard());
        shard
            .and_then(|shard| shard.bytes().get(tensor.range()))
            .or_fail(TARGET_FILE_TENSOR_INVALID, || format!("tensor {} lies outside the model's files", tensor.name()))
    }

    /// The stored bytes of `count` rows of a tensor, from row `first`.
    pub fn rows_bytes(&self, tensor: &TensorRef, first: usize, count: usize) -> Result<&[u8], AppError> {
        let row = tensor.range().len() / tensor.rows().max(1);
        let bytes = self.bytes(tensor)?;
        let start = first.saturating_mul(row);
        bytes.get(start..start.saturating_add(count.saturating_mul(row))).or_fail(TARGET_FILE_TENSOR_INVALID, || {
            format!("rows {first} to {} of tensor {} run past its {} rows", first.saturating_add(count), tensor.name(), tensor.rows())
        })
    }

    /// The column layout of a matrix, and the check that `codes` and `scales` fit `rows` of its rows.
    fn layout(tensor: &TensorRef, rows: usize, codes: usize, scales: usize) -> Result<ColumnMatrix, AppError> {
        let layout = ColumnMatrix::of(tensor.format())
            .filter(|_| tensor.is_matrix())
            .or_fail(TARGET_FILE_TENSOR_INVALID, || format!("tensor {} is not a matrix of the column kernels", tensor.name()))?;
        let planes = layout.planes(rows, tensor.row_len());
        if planes != (codes, scales) {
            let name = tensor.name();
            return Err(AppError::new(
                TARGET_FILE_TENSOR_INVALID,
                format!("{rows} rows of {name} fill {planes:?} code words and scales, not {:?}", (codes, scales)),
            ));
        }
        Ok(layout)
    }
}

impl TargetFileServiceInterface for TargetFileService {
    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn tensors(&self) -> &[TensorRef] {
        &self.tensors
    }

    fn repack(&self, tensor: &TensorRef, selection: RowSelection<'_>, codes: &mut [u32], scales: &mut [u16]) -> Result<(), AppError> {
        let in_dim = tensor.row_len();
        match selection {
            RowSelection::Rows(ids) => {
                let layout = Self::layout(tensor, ids.len(), codes.len(), scales.len())?;
                if let Some(&id) = ids.iter().find(|&&id| id as usize >= tensor.rows()) {
                    return Err(AppError::new(TARGET_FILE_TENSOR_INVALID, format!("row {id} of tensor {} is past its {} rows", tensor.name(), tensor.rows())));
                }
                let bytes = self.bytes(tensor)?;
                let row = bytes.len() / tensor.rows().max(1);
                layout.repack(in_dim, ids.len(), |r| &bytes[ids[r] as usize * row..][..row], codes, scales);
            }
            RowSelection::All | RowSelection::Expert(_) => {
                let (first, rows) = match selection {
                    RowSelection::Expert(expert) => {
                        let rows = tensor.dims().get(1).copied().unwrap_or(0);
                        (expert.saturating_mul(rows), rows)
                    }
                    RowSelection::All | RowSelection::Rows(_) => (0, tensor.rows()),
                };
                let layout = Self::layout(tensor, rows, codes.len(), scales.len())?;
                let bytes = self.rows_bytes(tensor, first, rows)?;
                let row = bytes.len() / rows.max(1);
                layout.repack(in_dim, rows, |r| &bytes[r * row..][..row], codes, scales);
            }
        }
        Ok(())
    }

    fn dequantize(&self, tensor: &TensorRef, out: &mut [f32]) -> Result<(), AppError> {
        let elements: usize = tensor.dims().iter().product();
        if out.len() != elements {
            return Err(AppError::new(TARGET_FILE_TENSOR_INVALID, format!("tensor {} holds {elements} values, not {}", tensor.name(), out.len())));
        }
        tensor.format().dequantize(self.bytes(tensor)?, out);
        Ok(())
    }

    fn embedding_row(&self, token: u32, out: &mut [f32]) -> Result<(), AppError> {
        if out.len() != self.embedding.row_len() {
            return Err(AppError::new(TARGET_FILE_TENSOR_INVALID, format!("an embedding row holds {} values, not {}", self.embedding.row_len(), out.len())));
        }
        self.embedding.format().dequantize(self.rows_bytes(&self.embedding, token as usize, 1)?, out);
        Ok(())
    }

    fn ple_rows(&self, rows: &[usize], out: &mut [f32]) -> Result<(), AppError> {
        let width = self.ple_table.row_len();
        if out.len() != rows.len() * width {
            return Err(AppError::new(TARGET_FILE_TENSOR_INVALID, format!("{} PLE rows hold {} values, not {}", rows.len(), rows.len() * width, out.len())));
        }
        for (&row, values) in rows.iter().zip(out.chunks_exact_mut(width)) {
            self.ple_table.format().dequantize(self.rows_bytes(&self.ple_table, row, 1)?, values);
        }
        Ok(())
    }

    fn prefetch(&self, token: u32, rows: &[usize]) -> Result<(), AppError> {
        let shards = self.model.shards();
        for (tensor, row) in [(&self.embedding, token as usize)].into_iter().chain(rows.iter().map(|&row| (&self.ple_table, row))) {
            let size = tensor.range().len() / tensor.rows().max(1);
            let start = tensor.range().start.saturating_add(row.saturating_mul(size));
            let shard = shards.get(tensor.shard()).or_fail(TARGET_FILE_TENSOR_INVALID, || format!("tensor {} lies in no shard", tensor.name()))?;
            // V1 dropped a refused advice (departure 6): it now fails with the mmap tool's code.
            shard.will_need(start..start.saturating_add(size))?;
        }
        Ok(())
    }

    fn vocabulary(&self) -> &TokenizerVocabulary {
        &self.vocabulary
    }
}

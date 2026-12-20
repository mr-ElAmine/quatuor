use crate::application::services::infrastructure::gpu::gpu_service::GpuService;
use crate::application::services::model::linear::linear_types::LinearMatrix;
use crate::application::services::model::target::target_error_code::TARGET_WEIGHT_MISSING;
use crate::application::services::model::target::target_weights_constants::INDEXER_K_NORM;
use crate::application::services::model::target::target_weights_constants::INDEXER_K_PROJ;
use crate::application::services::model::target::target_weights_constants::INDEXER_Q_NORM;
use crate::application::services::model::target::target_weights_constants::INDEXER_Q_PROJ;
use crate::application::services::model::target_file::validation::tensor_name_schema::TensorName;
use crate::application::services::model::weights::weights_types::WeightMatrix;
use crate::domain::app_error::app_error_types::AppError;
use crate::domain::gpu::gpu_types::Bind;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;

/// The target's weights on the GPU: the codes, scales and vectors arenas, and the tables that the dispatches read, one
/// `LayerWeights` per layer and the head's, built once at load (`TargetLoaderService`).
pub struct TargetWeights<A: GpuInfrastructureInterface> {
    codes: A::Buffer,
    scales: A::Buffer,
    vectors: A::Buffer,
    layers: Vec<LayerWeights>,
    head: HeadWeights,
}

/// A matrix of the target: its place and shape in the codes and scales arenas, and the label part of its dispatches,
/// one of the parts of `target_weights_constants.rs`.
#[derive(Clone, Copy)]
pub struct TargetMatrix {
    matrix: WeightMatrix,
    part: &'static str,
}

/// A vector of the target: its byte offset in the vectors arena. No label names a vector: the dispatches that bind
/// one are named by their kernel alone, as V1's.
#[derive(Clone, Copy)]
pub struct TargetVector {
    offset: usize,
}

/// The weights of one layer, in the order the cycle reads them.
pub struct LayerWeights {
    hc_attn: HcWeights,
    mixer: MixerWeights,
    hc_ffn: HcWeights,
    ffn: FfnWeights,
    /// The PLE layer's only.
    ple: Option<PleWeights>,
}

/// A hyper-connection mixer: its norm vector, inject (down) and up matrices.
pub struct HcWeights {
    norm: TargetVector,
    down: TargetMatrix,
    up: TargetMatrix,
}

/// The block between the two mixers of a layer: GDN for a recurrent layer, QSA otherwise.
pub enum MixerWeights {
    Gdn(GdnWeights),
    Qsa(QsaWeights),
}

pub struct GdnWeights {
    qkv_gate: TargetMatrix,
    beta_alpha: TargetMatrix,
    conv: TargetVector,
    dt_bias: TargetVector,
    a: TargetVector,
    norm: TargetVector,
    out: TargetMatrix,
}

pub struct QsaWeights {
    q: TargetMatrix,
    k: TargetMatrix,
    v: TargetMatrix,
    q_norm: TargetVector,
    k_norm: TargetVector,
    output: TargetMatrix,
    /// Boxed: read only past the indexer's budget, it would make a QSA block twice the size of a GDN block.
    indexer: Box<IndexerWeights>,
}

/// The indexer of a QSA block. V1 looks its tensors up only when the indexer runs, and fails there on a missing one:
/// each is an `Option`, and its getter fails as V1 did, naming the tensor of block `block`.
pub struct IndexerWeights {
    block: usize,
    q_proj: Option<TargetMatrix>,
    k_proj: Option<TargetMatrix>,
    q_norm: Option<TargetVector>,
    k_norm: Option<TargetVector>,
}

pub struct FfnWeights {
    gate_inp: TargetMatrix,
    gate_shexp: TargetMatrix,
    up_shexp: TargetMatrix,
    gate_inp_shexp: TargetVector,
    gate_exps: TargetMatrix,
    up_exps: TargetMatrix,
    down_exps: TargetMatrix,
    down_shexp: TargetMatrix,
}

pub struct PleWeights {
    key: TargetMatrix,
    value: TargetMatrix,
    norm_key: TargetVector,
    norm_query: TargetVector,
    norm_conv: TargetVector,
    conv: TargetVector,
}

/// The head: its hyper-connection mixer and the LM head.
pub struct HeadWeights {
    hc: HcWeights,
    output: TargetMatrix,
}

impl<A: GpuInfrastructureInterface> TargetWeights<A> {
    pub fn new(codes: A::Buffer, scales: A::Buffer, vectors: A::Buffer, layers: Vec<LayerWeights>, head: HeadWeights) -> Self {
        Self { codes, scales, vectors, layers, head }
    }

    pub fn layer(&self, layer: usize) -> &LayerWeights {
        &self.layers[layer]
    }

    pub fn head(&self) -> &HeadWeights {
        &self.head
    }

    /// The matrix as the linear service reads it, bound in the arenas.
    pub fn linear(&self, matrix: TargetMatrix) -> LinearMatrix<'_, A::Buffer> {
        LinearMatrix::new(matrix.matrix(), &self.codes, &self.scales, matrix.part())
    }

    /// The code words and the scales of the matrix, bound in their arenas.
    pub fn codes(&self, matrix: TargetMatrix) -> (Bind<'_, A::Buffer>, Bind<'_, A::Buffer>) {
        let linear = self.linear(matrix);
        (linear.codes(), linear.scales())
    }

    /// The vector, bound in the vectors arena.
    pub fn vector(&self, vector: TargetVector) -> Bind<'_, A::Buffer> {
        Bind::new(&self.vectors, vector.offset())
    }

    /// The vectors arena, which the GDN replay reads at the offsets of each layer's two vectors.
    pub fn vectors(&self) -> &A::Buffer {
        &self.vectors
    }

    /// The bytes of the three arenas.
    pub fn bytes(&self, gpu: &GpuService<A>) -> usize {
        gpu.buffer_length(&self.codes) + gpu.buffer_length(&self.scales) + gpu.buffer_length(&self.vectors)
    }
}

impl TargetMatrix {
    pub fn new(matrix: WeightMatrix, part: &'static str) -> Self {
        Self { matrix, part }
    }

    /// V1's failure for a matrix that is not on the GPU.
    pub fn missing(name: &str) -> AppError {
        AppError::new(TARGET_WEIGHT_MISSING, format!("no matrix {name} on the GPU"))
    }

    pub fn matrix(self) -> WeightMatrix {
        self.matrix
    }

    /// The tensor kind that names the matrix's dispatches (`attn_q`).
    pub fn part(self) -> &'static str {
        self.part
    }
}

impl TargetVector {
    pub fn new(offset: usize) -> Self {
        Self { offset }
    }

    /// V1's failure for a vector that is not on the GPU.
    pub fn missing(name: &str) -> AppError {
        AppError::new(TARGET_WEIGHT_MISSING, format!("no vector {name} on the GPU"))
    }

    /// The byte offset in the vectors arena.
    pub fn offset(self) -> usize {
        self.offset
    }
}

impl LayerWeights {
    pub fn new(hc_attn: HcWeights, mixer: MixerWeights, hc_ffn: HcWeights, ffn: FfnWeights, ple: Option<PleWeights>) -> Self {
        Self { hc_attn, mixer, hc_ffn, ffn, ple }
    }

    pub fn hc_attn(&self) -> &HcWeights {
        &self.hc_attn
    }

    pub fn mixer(&self) -> &MixerWeights {
        &self.mixer
    }

    pub fn hc_ffn(&self) -> &HcWeights {
        &self.hc_ffn
    }

    pub fn ffn(&self) -> &FfnWeights {
        &self.ffn
    }

    pub fn ple(&self) -> Option<&PleWeights> {
        self.ple.as_ref()
    }
}

impl HcWeights {
    pub fn new(norm: TargetVector, down: TargetMatrix, up: TargetMatrix) -> Self {
        Self { norm, down, up }
    }

    pub fn norm(&self) -> TargetVector {
        self.norm
    }

    pub fn down(&self) -> TargetMatrix {
        self.down
    }

    pub fn up(&self) -> TargetMatrix {
        self.up
    }
}

impl GdnWeights {
    pub fn new(
        qkv_gate: TargetMatrix,
        beta_alpha: TargetMatrix,
        conv: TargetVector,
        dt_bias: TargetVector,
        a: TargetVector,
        norm: TargetVector,
        out: TargetMatrix,
    ) -> Self {
        Self { qkv_gate, beta_alpha, conv, dt_bias, a, norm, out }
    }

    pub fn qkv_gate(&self) -> TargetMatrix {
        self.qkv_gate
    }

    pub fn beta_alpha(&self) -> TargetMatrix {
        self.beta_alpha
    }

    pub fn conv(&self) -> TargetVector {
        self.conv
    }

    pub fn dt_bias(&self) -> TargetVector {
        self.dt_bias
    }

    pub fn a(&self) -> TargetVector {
        self.a
    }

    pub fn norm(&self) -> TargetVector {
        self.norm
    }

    pub fn out(&self) -> TargetMatrix {
        self.out
    }
}

impl QsaWeights {
    pub fn new(
        q: TargetMatrix,
        k: TargetMatrix,
        v: TargetMatrix,
        q_norm: TargetVector,
        k_norm: TargetVector,
        output: TargetMatrix,
        indexer: Box<IndexerWeights>,
    ) -> Self {
        Self { q, k, v, q_norm, k_norm, output, indexer }
    }

    pub fn q(&self) -> TargetMatrix {
        self.q
    }

    pub fn k(&self) -> TargetMatrix {
        self.k
    }

    pub fn v(&self) -> TargetMatrix {
        self.v
    }

    pub fn q_norm(&self) -> TargetVector {
        self.q_norm
    }

    pub fn k_norm(&self) -> TargetVector {
        self.k_norm
    }

    pub fn output(&self) -> TargetMatrix {
        self.output
    }

    pub fn indexer(&self) -> &IndexerWeights {
        &self.indexer
    }
}

impl IndexerWeights {
    pub fn new(block: usize, q_proj: Option<TargetMatrix>, k_proj: Option<TargetMatrix>, q_norm: Option<TargetVector>, k_norm: Option<TargetVector>) -> Self {
        Self { block, q_proj, k_proj, q_norm, k_norm }
    }

    pub fn q_proj(&self) -> Result<TargetMatrix, AppError> {
        let Some(matrix) = self.q_proj else {
            return Err(TargetMatrix::missing(&TensorName::render(self.block, INDEXER_Q_PROJ)));
        };
        Ok(matrix)
    }

    pub fn k_proj(&self) -> Result<TargetMatrix, AppError> {
        let Some(matrix) = self.k_proj else {
            return Err(TargetMatrix::missing(&TensorName::render(self.block, INDEXER_K_PROJ)));
        };
        Ok(matrix)
    }

    pub fn q_norm(&self) -> Result<TargetVector, AppError> {
        let Some(vector) = self.q_norm else {
            return Err(TargetVector::missing(&TensorName::render(self.block, INDEXER_Q_NORM)));
        };
        Ok(vector)
    }

    pub fn k_norm(&self) -> Result<TargetVector, AppError> {
        let Some(vector) = self.k_norm else {
            return Err(TargetVector::missing(&TensorName::render(self.block, INDEXER_K_NORM)));
        };
        Ok(vector)
    }
}

impl FfnWeights {
    pub fn new(
        gate_inp: TargetMatrix,
        gate_shexp: TargetMatrix,
        up_shexp: TargetMatrix,
        gate_inp_shexp: TargetVector,
        gate_exps: TargetMatrix,
        up_exps: TargetMatrix,
        down_exps: TargetMatrix,
        down_shexp: TargetMatrix,
    ) -> Self {
        Self { gate_inp, gate_shexp, up_shexp, gate_inp_shexp, gate_exps, up_exps, down_exps, down_shexp }
    }

    pub fn gate_inp(&self) -> TargetMatrix {
        self.gate_inp
    }

    pub fn gate_shexp(&self) -> TargetMatrix {
        self.gate_shexp
    }

    pub fn up_shexp(&self) -> TargetMatrix {
        self.up_shexp
    }

    pub fn gate_inp_shexp(&self) -> TargetVector {
        self.gate_inp_shexp
    }

    pub fn gate_exps(&self) -> TargetMatrix {
        self.gate_exps
    }

    pub fn up_exps(&self) -> TargetMatrix {
        self.up_exps
    }

    pub fn down_exps(&self) -> TargetMatrix {
        self.down_exps
    }

    pub fn down_shexp(&self) -> TargetMatrix {
        self.down_shexp
    }
}

impl PleWeights {
    pub fn new(key: TargetMatrix, value: TargetMatrix, norm_key: TargetVector, norm_query: TargetVector, norm_conv: TargetVector, conv: TargetVector) -> Self {
        Self { key, value, norm_key, norm_query, norm_conv, conv }
    }

    pub fn key(&self) -> TargetMatrix {
        self.key
    }

    pub fn value(&self) -> TargetMatrix {
        self.value
    }

    pub fn norm_key(&self) -> TargetVector {
        self.norm_key
    }

    pub fn norm_query(&self) -> TargetVector {
        self.norm_query
    }

    pub fn norm_conv(&self) -> TargetVector {
        self.norm_conv
    }

    pub fn conv(&self) -> TargetVector {
        self.conv
    }
}

impl HeadWeights {
    pub fn new(hc: HcWeights, output: TargetMatrix) -> Self {
        Self { hc, output }
    }

    pub fn hc(&self) -> &HcWeights {
        &self.hc
    }

    pub fn output(&self) -> TargetMatrix {
        self.output
    }
}

use crate::domain::gpu::gpu_types::Bind;
use crate::domain::gpu::gpu_types::GpuLibrary;
use crate::domain::gpu::gpu_types::GpuQueue;
use crate::domain::gpu::gpu_types::GpuTimer;
use crate::domain::gpu::gpu_types::Launch;
use crate::domain::interface::infrastructure::gpu_infrastructure_interface::GpuInfrastructureInterface;
use crate::domain::kernel::kernel_abi_types::Step;
use crate::domain::kernel::kernel_types::Kernel;
use crate::domain::kernel::kernel_types::ModelKernel;
use crate::infrastructure::gpu::objc2_metal::objc2_metal_infrastructure::Objc2MetalBuffer;
use crate::infrastructure::gpu::objc2_metal::objc2_metal_infrastructure::Objc2MetalCommands;
use crate::infrastructure::gpu::objc2_metal::objc2_metal_infrastructure::Objc2MetalInfrastructure;

// No test here makes Metal report an error status. On this GPU, the ways to get one are a kernel that runs past the
// GPU watchdog, which stalls every GPU client of the machine (the display included) for seconds, and an access outside
// a buffer's pages, a GPU page fault whose handling depends on the driver. Neither is safe on the machine that runs
// the gates, and the port offers no other way: it binds only buffers that the adapter made.

/// The values of each row: all distinct.
const WIDTH: usize = 5_000;

/// The kernel of the dispatches: the index of each row's largest value, V1's greedy token.
const ARGMAX: Kernel = Kernel::Model(ModelKernel::Argmax);

/// The GPU and the pipeline of `argmax`.
struct Argmax {
    gpu: Objc2MetalInfrastructure,
    pipeline: <Objc2MetalInfrastructure as GpuInfrastructureInterface>::Pipeline,
}

/// Rows of values in a GPU buffer, and the index of each row's largest value, found by the CPU.
struct Rows {
    buffer: Objc2MetalBuffer,
    expected: Vec<u32>,
}

impl Argmax {
    fn new() -> Self {
        let mut gpu = Objc2MetalInfrastructure::new().unwrap();
        let pipeline = gpu.pipeline(GpuLibrary::Production, &ARGMAX.to_string()).unwrap();
        Self { gpu, pipeline }
    }

    /// `rows` rows of `WIDTH` distinct values written by the host; `seed` changes them.
    fn rows(&self, rows: usize, seed: usize) -> Rows {
        let values: Vec<f32> = (0..rows * WIDTH).map(|index| ((index * 7_919 + seed) % 10_007) as f32).collect();
        let mut buffer = self.gpu.buffer(size_of_val(values.as_slice())).unwrap();
        self.gpu.host_mut(&mut buffer).copy_from_slice(bytemuck::cast_slice(&values));
        let expected = values.chunks(WIDTH).map(|row| (0..WIDTH).fold(0, |best, index| if row[index] > row[best] { index } else { best }) as u32).collect();
        Rows { buffer, expected }
    }

    /// A buffer of `count` tokens, all bits set, so that a token the GPU does not write shows.
    fn tokens(&self, count: usize) -> Objc2MetalBuffer {
        let mut buffer = self.gpu.buffer(count * size_of::<u32>()).unwrap();
        self.gpu.host_mut(&mut buffer).fill(u8::MAX);
        buffer
    }

    /// Encodes the argmax of every row of `rows` into `tokens`.
    fn dispatch(&self, commands: &mut Objc2MetalCommands, rows: &Rows, tokens: Bind<'_, Objc2MetalBuffer>) {
        let step = Step { width: WIDTH as u32, ..Step::default() };
        let binds = [Bind::from(&rows.buffer), tokens];
        self.gpu.dispatch(commands, &self.pipeline, &binds, bytemuck::bytes_of(&step), Launch::linear(rows.expected.len(), 1024));
    }

    /// The tokens, once the GPU is done with them.
    fn read(&self, tokens: &Objc2MetalBuffer) -> Vec<u32> {
        bytemuck::cast_slice(self.gpu.host(tokens)).to_vec()
    }
}

#[test]
#[ignore = "real GPU: make live"]
fn a_buffer_is_zero_filled_and_keeps_its_length_and_what_the_host_writes() {
    let gpu = Objc2MetalInfrastructure::new().unwrap();
    let bytes = 1 << 20;
    let mut buffer = gpu.buffer(bytes).unwrap();
    assert_eq!(gpu.buffer_length(&buffer), bytes);
    assert!(gpu.host(&buffer).iter().all(|&byte| byte == 0));
    for (index, byte) in gpu.host_mut(&mut buffer).iter_mut().enumerate() {
        *byte = (index % 251) as u8;
    }
    assert!(gpu.host(&buffer).iter().enumerate().all(|(index, &byte)| byte == (index % 251) as u8));
    // Metal allocates 16 bytes for an empty buffer; its length and its host view stay empty.
    let empty = gpu.buffer(0).unwrap();
    assert_eq!(gpu.buffer_length(&empty), 0);
    assert_eq!(gpu.host(&empty), [0u8; 0]);
    assert_ne!(gpu.buffer_identity(&buffer), gpu.buffer_identity(&empty));
}

#[test]
#[ignore = "real GPU: make live"]
fn a_dispatch_of_argmax_finds_the_largest_value_of_each_row() {
    let argmax = Argmax::new();
    let rows = argmax.rows(3, 0);
    let tokens = argmax.tokens(3);
    let mut commands = argmax.gpu.open(GpuQueue::Main, None).unwrap();
    argmax.dispatch(&mut commands, &rows, Bind::from(&tokens));
    let timing = argmax.gpu.wait(argmax.gpu.submit(commands)).unwrap();
    assert_eq!(argmax.read(&tokens), rows.expected);
    assert!(timing.seconds() > 0.0, "{} s", timing.seconds());
    assert!(timing.dispatches().is_none());
}

#[test]
#[ignore = "real GPU: make live"]
fn a_command_buffer_split_twice_runs_its_three_parts_before_its_wait_returns() {
    let argmax = Argmax::new();
    let parts: Vec<Rows> = (0..3).map(|part| argmax.rows(1, 1_000 * part)).collect();
    let tokens = argmax.tokens(parts.len());
    let mut commands = argmax.gpu.open(GpuQueue::Main, None).unwrap();
    for (index, rows) in parts.iter().enumerate() {
        if index > 0 {
            argmax.gpu.split(&mut commands).unwrap();
        }
        argmax.dispatch(&mut commands, rows, Bind::new(&tokens, index * size_of::<u32>()));
    }
    let timing = argmax.gpu.wait(argmax.gpu.submit(commands)).unwrap();
    let expected: Vec<u32> = parts.iter().flat_map(|rows| rows.expected.iter().copied()).collect();
    assert_eq!(argmax.read(&tokens), expected);
    assert!(timing.seconds() > 0.0, "{} s", timing.seconds());
}

#[test]
#[ignore = "real GPU: make live"]
fn the_side_queue_runs_a_dispatch() {
    let argmax = Argmax::new();
    let rows = argmax.rows(2, 7);
    let tokens = argmax.tokens(2);
    let mut commands = argmax.gpu.open(GpuQueue::Side, None).unwrap();
    argmax.dispatch(&mut commands, &rows, Bind::from(&tokens));
    argmax.gpu.wait(argmax.gpu.submit(commands)).unwrap();
    assert_eq!(argmax.read(&tokens), rows.expected);
}

#[test]
#[ignore = "real GPU: make live"]
fn a_timed_command_buffer_gives_each_labelled_dispatch_a_positive_time() {
    let argmax = Argmax::new();
    let (first, second) = (argmax.rows(4, 3), argmax.rows(4, 5));
    let tokens = argmax.tokens(8);
    // One second per GPU tick: the test checks the labels and the order of the samples, not their unit.
    let mut commands = argmax.gpu.open(GpuQueue::Main, Some(GpuTimer::new(2, 1.0))).unwrap();
    argmax.gpu.next_pass(&mut commands, "first argmax").unwrap();
    argmax.dispatch(&mut commands, &first, Bind::from(&tokens));
    argmax.gpu.next_pass(&mut commands, "second argmax").unwrap();
    argmax.dispatch(&mut commands, &second, Bind::new(&tokens, 4 * size_of::<u32>()));
    let timing = argmax.gpu.wait(argmax.gpu.submit(commands)).unwrap();
    let dispatches = timing.dispatches().unwrap();
    let labels: Vec<&str> = dispatches.iter().map(|(label, _)| label.as_str()).collect();
    assert_eq!(labels, ["first argmax", "second argmax"]);
    assert!(dispatches.iter().all(|&(_, ticks)| ticks > 0.0), "{dispatches:?}");
    assert_eq!(argmax.read(&tokens), [first.expected, second.expected].concat());
}

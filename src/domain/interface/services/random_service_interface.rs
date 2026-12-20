pub trait RandomServiceInterface: Send + Sync {
    fn noise(&self, seed: u64, count: usize) -> Vec<f32>;
    fn fill_words(&self, seed: u64, out: &mut [u64]);
    fn sample(&self, seed: u64, population: usize, count: usize) -> Vec<usize>;
}

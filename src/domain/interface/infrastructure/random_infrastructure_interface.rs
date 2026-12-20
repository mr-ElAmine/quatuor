pub trait RandomInfrastructureInterface: Send + Sync {
    fn fill_uniform(&self, seed: u64, out: &mut [f32]);
    fn fill_words(&self, seed: u64, out: &mut [u64]);
    fn sample(&self, seed: u64, population: usize, count: usize) -> Vec<usize>;
}

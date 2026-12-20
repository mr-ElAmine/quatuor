pub trait RandomServiceInterface: Send + Sync {
    fn fill_uniform(&self, seed: u64, out: &mut [f32]);
    fn fill_words(&self, seed: u64, out: &mut [u64]);
    fn sample(&self, seed: u64, population: usize, count: usize) -> Vec<usize>;
    fn noise(&self, seed: u64, count: usize) -> Vec<f32> {
        let mut out = vec![0.0; count];
        self.fill_uniform(seed, &mut out);
        out
    }
}

use mockall::mock;

use crate::domain::interface::infrastructure::random_infrastructure_interface::RandomInfrastructureInterface;
use crate::domain::interface::services::random_service_interface::RandomServiceInterface;

mock! {
    /// Script the exact lab inputs by seed and length at either port.
    pub RandomInputs {
        pub fn floats(&self, seed: u64, count: usize) -> Vec<f32>;
        pub fn words(&self, seed: u64, count: usize) -> Vec<u64>;
        pub fn indices(&self, seed: u64, population: usize, count: usize) -> Vec<usize>;
    }
}

impl RandomInfrastructureInterface for MockRandomInputs {
    fn fill_uniform(&self, seed: u64, out: &mut [f32]) {
        out.copy_from_slice(&self.floats(seed, out.len()));
    }

    fn fill_words(&self, seed: u64, out: &mut [u64]) {
        out.copy_from_slice(&self.words(seed, out.len()));
    }

    fn sample(&self, seed: u64, population: usize, count: usize) -> Vec<usize> {
        self.indices(seed, population, count)
    }
}

impl RandomServiceInterface for MockRandomInputs {
    fn noise(&self, seed: u64, count: usize) -> Vec<f32> {
        self.floats(seed, count)
    }

    fn fill_words(&self, seed: u64, out: &mut [u64]) {
        RandomInfrastructureInterface::fill_words(self, seed, out);
    }

    fn sample(&self, seed: u64, population: usize, count: usize) -> Vec<usize> {
        RandomInfrastructureInterface::sample(self, seed, population, count)
    }
}

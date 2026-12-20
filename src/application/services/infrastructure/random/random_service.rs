use crate::domain::interface::infrastructure::random_infrastructure_interface::RandomInfrastructureInterface;
use crate::domain::interface::services::random_service_interface::RandomServiceInterface;

pub struct RandomService {
    adapter: Box<dyn RandomInfrastructureInterface>,
}

impl RandomService {
    pub fn new(adapter: Box<dyn RandomInfrastructureInterface>) -> Self {
        Self { adapter }
    }
}

impl RandomServiceInterface for RandomService {
    fn fill_uniform(&self, seed: u64, out: &mut [f32]) {
        self.adapter.fill_uniform(seed, out);
    }

    fn fill_words(&self, seed: u64, out: &mut [u64]) {
        self.adapter.fill_words(seed, out);
    }

    fn sample(&self, seed: u64, population: usize, count: usize) -> Vec<usize> {
        self.adapter.sample(seed, population, count)
    }
}

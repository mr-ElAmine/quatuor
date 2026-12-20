use rand::rngs::StdRng;
use rand::seq::index;
use rand::{RngExt, SeedableRng};

use crate::domain::interface::infrastructure::random_infrastructure_interface::RandomInfrastructureInterface;

/// Reproducible inputs for the GPU experiments.
pub struct RandInfrastructure;

impl RandomInfrastructureInterface for RandInfrastructure {
    fn fill_uniform(&self, seed: u64, out: &mut [f32]) {
        let mut rng = StdRng::seed_from_u64(seed);
        for v in out {
            *v = rng.random_range(-1.0..1.0);
        }
    }

    fn fill_words(&self, seed: u64, out: &mut [u64]) {
        StdRng::seed_from_u64(seed).fill(out);
    }

    fn sample(&self, seed: u64, population: usize, count: usize) -> Vec<usize> {
        index::sample(&mut StdRng::seed_from_u64(seed), population, count).into_vec()
    }
}

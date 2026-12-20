use mockall::mock;

use crate::domain::interface::infrastructure::random_infrastructure_interface::RandomInfrastructureInterface;
use crate::domain::interface::services::random_service_interface::RandomServiceInterface;

mock! {pub RandomInfrastructure {} impl RandomInfrastructureInterface for RandomInfrastructure{fn fill_uniform(&self,seed:u64,out:&mut [f32]);
fn fill_words(&self,seed:u64,out:&mut [u64]);
fn sample(&self,seed:u64, population:usize, count:usize)->Vec<usize>;}}
mock! {pub RandomService {} impl RandomServiceInterface for RandomService{fn fill_uniform(&self,seed:u64,out:&mut [f32]);
fn fill_words(&self,seed:u64,out:&mut [u64]);
fn sample(&self,seed:u64, population:usize, count:usize)->Vec<usize>;}}

use crate::domain::interface::infrastructure::random_infrastructure_interface::RandomInfrastructureInterface;
use crate::infrastructure::random::rand::rand_infrastructure::RandInfrastructure;

#[test]
fn lab_inputs_are_repeatable_and_in_range() {
    let mut a = [0.0; 4096];
    let mut b = a;
    RandInfrastructure.fill_uniform(65, &mut a);
    RandInfrastructure.fill_uniform(65, &mut b);
    assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
    assert!(a.iter().all(|v| (-1.0..1.0).contains(v)));
    let mut data = [0; 512];
    RandInfrastructure.fill_words(65, &mut data);
    assert!(data.windows(2).any(|p| p[0] != p[1]));
    let mut group = RandInfrastructure.sample(59, 256, 8);
    assert_eq!(group, RandInfrastructure.sample(59, 256, 8));
    group.sort_unstable();
    group.dedup();
    assert_eq!(group.len(), 8);
    assert!(group.iter().all(|&e| e < 256));
}

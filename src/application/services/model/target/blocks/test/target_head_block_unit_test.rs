use std::ptr;

use crate::application::services::model::target::test::target_model_fixture;
use crate::application::services::model::target_file::test::target_file_manifest_mock::TargetFileManifestMock;
use crate::domain::decoding::decoding_constants::MAX_ROWS;
use crate::domain::decoding::decoding_types::Heads;

#[test]
fn the_views_read_the_rows_of_the_last_cycle_and_the_streams() {
    let file = TargetFileManifestMock::read();
    let (mut gpu, _calls, mut model) = target_model_fixture::target(&file, 2, 256);
    model.cycle(&mut gpu, &target_model_fixture::clock(), &[(0, 3), (1, 4), (1, 5)], false, Heads::Last).unwrap();
    for buffer in [&mut model.a.mixed, &mut model.a.logits, &mut model.a.taps] {
        for (i, value) in gpu.write::<f32>(buffer, &model.settled).iter_mut().enumerate() {
            *value = i as f32;
        }
    }
    for (i, value) in gpu.write::<u32>(&mut model.a.route, &model.settled).iter_mut().enumerate() {
        *value = i as u32;
    }
    let (e, v, used) = (model.config.embd(), model.config.vocab(), model.config.moe().used());
    let views = model.settled(&gpu);
    let ends = |row: &[f32]| (row.len(), row[0], row[row.len() - 1]);
    assert_eq!(ends(views.hidden(2)), (e, (2 * e) as f32, (3 * e - 1) as f32));
    assert_eq!(ends(views.logits(1)), (v, v as f32, (2 * v - 1) as f32));
    assert_eq!(ends(views.taps(2)), (e, (2 * e) as f32, (3 * e - 1) as f32), "one tap's width without taps, as V1");
    let at = ((3 * MAX_ROWS + 2) * used * 2) as u32;
    assert_eq!(views.routes(3, 2), (at..at + 2 * used as u32).collect::<Vec<_>>());
    assert_eq!((views.history(0), views.history(1)), (&[3][..], &[4, 5][..]));
    assert!(ptr::eq(views.captures(), &raw const model.a.captures));
    assert!(ptr::eq(views.proof(), &raw const model.settled));
}

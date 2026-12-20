use crate::application::services::decoding::decoder::test::decoder_scripted_mock::{Call, DecoderScriptedMock};
use crate::application::services::decoding::prompt_reading::prompt_reading_service::PromptReadingService;
use crate::application::services::decoding::speculation::speculation_service::SpeculationService;
use crate::domain::decoding::decoding_types::Heads;
use crate::domain::decoding::draft_types::Proposal;
use crate::domain::kernel::kernel_abi_types::D_BLOCK;

#[test]
fn accepted_tokens_precede_commit_and_ingest_even_at_a_zero_budget() {
    let mut p = [0.0; D_BLOCK - 1];
    p[0] = 1.0;
    p[1] = 0.8;
    let proposal = Proposal::new(&[8], &[0; D_BLOCK - 1], &p);
    let mut decoder = DecoderScriptedMock { proposals: vec![proposal, Proposal::default()], verdict: vec![8, 2, 4, 9], ..Default::default() };
    let mut speculation = SpeculationService::default();
    let requests = [(3, 1), (2, 5)];
    speculation.step(&mut decoder, &requests, 0.7, None).unwrap();
    assert_eq!(
        decoder.calls,
        [
            Call::Draft(requests.to_vec()),
            Call::Cycle(vec![(3, 1), (3, 8), (3, 8), (2, 5)], true, Heads::Every),
            Call::Accept(3, vec![8, 2]),
            Call::Accept(2, vec![9]),
            Call::Commit(vec![(3, 2), (2, 1)]),
            Call::Ingest(vec![(3, 0, 2), (2, 3, 1)])
        ]
    );
}

#[test]
fn prompt_reading_keeps_the_last_token_and_ingests_every_input() {
    let mut decoder = DecoderScriptedMock { verdict: vec![4], ..Default::default() };
    assert_eq!(PromptReadingService::default().read(&mut decoder, 2, &[1, 3], false).unwrap(), 4);
    assert_eq!(decoder.calls, [Call::Cycle(vec![(2, 1), (2, 3)], false, Heads::Last), Call::Ingest(vec![(2, 0, 2)])]);
}

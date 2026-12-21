use crate::application::services::serving::queue::queue_error_code::{QUEUE_CLOSED, QUEUE_DROPPED};
use crate::application::services::serving::queue::queue_service::EventStream;
use crate::application::services::serving::queue::queue_service::QueueService;
use crate::domain::clock::clock_types::Instant;
use crate::domain::serving::serving_types::Event;

#[test]
fn closing_the_inbox_stops_submissions() {
    let (jobs, inbox) = QueueService::open();
    drop(inbox);
    let Err(error) = jobs.submit(vec![7], 0, 1, Instant::new(0.0), None, None) else { panic!("a closed queue accepted a job") };
    assert_eq!(error.code(), QUEUE_CLOSED);
}

#[test]
fn dropping_a_job_ends_its_stream_after_pending_events() {
    let (jobs, inbox) = QueueService::open();
    assert!(inbox.next_ready().is_none());
    let mut stream = jobs.submit(vec![7], 0, 1, Instant::new(0.0), None, None).unwrap();
    let job = inbox.next_blocking().unwrap();
    assert!(job.send(Event::Text(String::from("a"))));
    drop(job);
    assert!(matches!(stream.next(), Some(Event::Text(text)) if text == "a"));
    assert!(stream.next().is_none());
    assert_eq!(EventStream::dropped().code(), QUEUE_DROPPED);
}

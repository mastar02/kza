//! Consumers of the sealed PR5-A cache. Keep policy comparisons in
//! separate tests here, outside the producer and its inventory.
use super::*;

#[tokio::test(flavor = "current_thread")]
async fn four_independent_consumers_drain_the_same_trace_through_the_final_frame() {
    let (input, motion) = super::super::tests::fixture();
    tokio::time::timeout(
        Duration::from_secs(5),
        consume(
            std::array::from_fn(|_| input.clone()),
            [&motion; 4],
            [3, 1, 2, 0],
        ),
    )
    .await
    .unwrap();
}

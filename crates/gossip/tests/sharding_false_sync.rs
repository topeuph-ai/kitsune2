//! Can two nodes that both lack some data each count it as held?
//!
//! kitsune2 grows a node's current storage arc after a gossip round in
//! which a sector "did not mismatch". The round compares the two nodes'
//! TARGET arcs, not what each actually holds. So two nodes still growing
//! towards the same sectors, both missing the same data, see identical
//! hashes, and each may claim those sectors.
//!
//! Setup: node C holds every op and claims the full ring, then goes to
//! sleep. A and B join targeting the full ring, hold nothing, and can only
//! gossip with each other. Do they claim the full ring without the data?
#![cfg(feature = "sharding")]

use kitsune2_api::{DhtArc, Timestamp};
use kitsune2_core::factories::{
    MemoryOp, OfflineKind, set_mem_transport_offline,
};
use kitsune2_gossip::K2GossipConfig;
use kitsune2_gossip::harness::{K2GossipFunctionalTestFactory, MemoryOpRecord};
use kitsune2_test_utils::random_bytes;
use kitsune2_test_utils::space::TEST_SPACE_ID;
use std::time::Duration;

#[tokio::test(flavor = "multi_thread")]
#[ignore = "diagnostic, run by hand"]
async fn both_missing_claim_synced() {
    let factory = K2GossipFunctionalTestFactory::create(
        TEST_SPACE_ID,
        false,
        Some(K2GossipConfig {
            initiate_interval_ms: 250,
            min_initiate_interval_ms: 250,
            initial_initiate_interval_ms: 100,
            initiate_jitter_ms: 50,
            ..Default::default()
        }),
    )
    .await;

    // C: holds 20 ops and the full ring.
    let c = factory.new_instance().await;
    let c_info = c.join_local_agent(DhtArc::FULL).await;
    let mut ops = Vec::new();
    for _ in 0..20 {
        let op = MemoryOp::new(Timestamp::now(), random_bytes(200));
        ops.push(MemoryOpRecord {
            op_id: op.compute_op_id(),
            op_data: op.op_data,
            created_at: op.created_at,
            stored_at: Timestamp::now(),
            processed: false,
        });
    }
    c.op_store
        .write()
        .await
        .op_list
        .extend(ops.iter().map(|op| (op.op_id.clone(), op.clone())));
    let c_info = c
        .force_storage_arc(c_info.agent.clone(), DhtArc::FULL)
        .await;
    set_mem_transport_offline(
        c_info.url.as_ref().expect("url"),
        Some(OfflineKind::Asleep),
    );

    // A and B: empty, targeting the full ring, knowing each other and C.
    let a = factory.new_instance().await;
    let a_info = a.join_local_agent(DhtArc::FULL).await;
    let b = factory.new_instance().await;
    let b_info = b.join_local_agent(DhtArc::FULL).await;
    a.space
        .peer_store()
        .insert(vec![b_info.clone(), c_info.clone()])
        .await
        .unwrap();
    b.space
        .peer_store()
        .insert(vec![a_info.clone(), c_info.clone()])
        .await
        .unwrap();

    let cur = |h: &kitsune2_gossip::harness::K2GossipFunctionalTestHarness| {
        let h = h.clone();
        async move {
            h.space.local_agent_store().get_all().await.unwrap()[0]
                .get_cur_storage_arc()
        }
    };
    let start = tokio::time::Instant::now();
    while start.elapsed() < Duration::from_secs(20) {
        if cur(&a).await != DhtArc::Empty && cur(&b).await != DhtArc::Empty {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let (a_arc, b_arc) = (cur(&a).await, cur(&b).await);
    let a_ops = a.op_store.read().await.op_list.len();
    let b_ops = b.op_store.read().await.op_list.len();
    println!(
        "FALSESYNC after {:.1}s: A claims {a_arc:?} holding {a_ops} of 20 ops; \
         B claims {b_arc:?} holding {b_ops} of 20 ops",
        start.elapsed().as_secs_f64()
    );
    set_mem_transport_offline(c_info.url.as_ref().expect("url"), None);
}

/// Why a false claim can last: new data only travels by the "new ops since
/// my bookmark" path, because the DHT hash compare leaves out roughly the
/// last 15-30 minutes. The bookmark is kept per peer, not per sector, and is
/// not reset when the arcs change (upstream TODO in respond.rs). So a node
/// that widens its arc never receives recent data its partner stored before
/// the bookmark, until that data ages into a DHT time slice.
///
/// Setup: T holds a fresh op X in the upper half and the full ring. A
/// targets the lower half and gossips with T until A's bookmark for T is
/// past X. Then A targets the full ring. Control: B joins fresh, targeting
/// the full ring, with no bookmark.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "diagnostic, run by hand"]
async fn widened_arc_misses_recent_data() {
    let factory = K2GossipFunctionalTestFactory::create(
        TEST_SPACE_ID,
        false,
        Some(K2GossipConfig {
            initiate_interval_ms: 250,
            min_initiate_interval_ms: 250,
            initial_initiate_interval_ms: 100,
            initiate_jitter_ms: 50,
            ..Default::default()
        }),
    )
    .await;

    let t = factory.new_instance().await;
    let t_info = t.join_local_agent(DhtArc::FULL).await;
    let t_info = t
        .force_storage_arc(t_info.agent.clone(), DhtArc::FULL)
        .await;
    let x = loop {
        let op = MemoryOp::new(Timestamp::now(), random_bytes(200));
        let id = op.compute_op_id();
        if id.loc() >= 0x8000_0000 {
            break MemoryOpRecord {
                op_id: id,
                op_data: op.op_data,
                created_at: op.created_at,
                stored_at: Timestamp::now(),
                processed: false,
            };
        }
    };
    t.op_store
        .write()
        .await
        .op_list
        .insert(x.op_id.clone(), x.clone());

    let a = factory.new_instance().await;
    let a_info = a.join_local_agent(DhtArc::Arc(0, 0x7fff_ffff)).await;
    a.space
        .peer_store()
        .insert(vec![t_info.clone()])
        .await
        .unwrap();
    t.space
        .peer_store()
        .insert(vec![a_info.clone()])
        .await
        .unwrap();
    let t_url = t_info.url.clone().expect("url");

    let start = tokio::time::Instant::now();
    loop {
        let bm = a
            .peer_meta_store
            .new_ops_bookmark(t_url.clone())
            .await
            .unwrap();
        if bm.is_some_and(|b| b > x.stored_at) {
            break;
        }
        assert!(
            start.elapsed() < Duration::from_secs(20),
            "A never gossiped with T"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    // Let A's current arc settle on the lower half.
    tokio::time::sleep(Duration::from_secs(2)).await;
    let has = |h: &kitsune2_gossip::harness::K2GossipFunctionalTestHarness| {
        let h = h.clone();
        let id = x.op_id.clone();
        async move { h.op_store.read().await.op_list.contains_key(&id) }
    };
    let cur = |h: &kitsune2_gossip::harness::K2GossipFunctionalTestHarness| {
        let h = h.clone();
        async move {
            h.space.local_agent_store().get_all().await.unwrap()[0]
                .get_cur_storage_arc()
        }
    };
    println!(
        "WIDEN before: A holds X {}, A claims {:?}",
        has(&a).await,
        cur(&a).await
    );

    // A widens its target to the full ring.
    let la = a.space.local_agent_store().get_all().await.unwrap()[0].clone();
    la.set_tgt_storage_arc_hint(DhtArc::FULL);
    la.invoke_cb();

    // Control: B, fresh, full ring, no bookmark.
    // WIDEN_CONTROL=0 leaves B out, so A can only learn X from T.
    let with_b = std::env::var("WIDEN_CONTROL").map_or(true, |v| v != "0");
    let wait_s: u64 = std::env::var("WIDEN_WAIT_S")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(60);
    let b = factory.new_instance().await;
    if with_b {
        let b_info = b.join_local_agent(DhtArc::FULL).await;
        b.space
            .peer_store()
            .insert(vec![t_info.clone()])
            .await
            .unwrap();
        t.space
            .peer_store()
            .insert(vec![b_info.clone()])
            .await
            .unwrap();
    }

    let widened = tokio::time::Instant::now();
    let mut b_got: Option<f64> = None;
    let mut a_got: Option<f64> = None;
    let mut a_claimed: Option<f64> = None;
    while widened.elapsed() < Duration::from_secs(wait_s) {
        let s = widened.elapsed().as_secs_f64();
        if with_b && b_got.is_none() && has(&b).await {
            b_got = Some(s);
        }
        if a_got.is_none() && has(&a).await {
            a_got = Some(s);
        }
        if a_claimed.is_none() && cur(&a).await == DhtArc::FULL {
            a_claimed = Some(s);
        }
        if a_got.is_some() && (b_got.is_some() || !with_b) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    let show = |v: Option<f64>| {
        v.map_or(format!("not within {wait_s} s"), |s| {
            format!("after {s:.1}s")
        })
    };
    println!(
        "WIDEN after widening: A claims the full ring {}; A holds X {}; \
         control B holds X {}; A knows {} peers",
        show(a_claimed),
        show(a_got),
        if with_b {
            show(b_got)
        } else {
            "(no B)".to_string()
        },
        a.space.peer_store().get_all().await.unwrap().len()
    );
}

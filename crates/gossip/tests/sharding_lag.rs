//! The counting lag: a node claims a sector without a recent op in it.
//!
//! In the churn, die-off and split tests, a sector is now and then counted
//! at R while one claimer lacks an op in it. Three forcing tests, each with
//! two nodes and the timing controlled:
//!
//! 1. `claim_without_recent_data`: kitsune2 grows a node's claimed arc
//!    after a round whose DHT hashes match, and those hashes leave out the
//!    last 15-30 minutes. Does a node that widens claim the new sectors
//!    while it still lacks a fresh op there (fetch blocked)?
//! 2. `dropped_fetch_not_retried`: a fetch request to a peer that cannot be
//!    reached is dropped, and the new-ops bookmark has already moved past
//!    the op. Once the peer is reachable again, does the node ever get it?
//! 3. `bookmark_race_on_widen`: the node widens while a round is in flight.
//!    The bookmark is recorded against the arc at the time the reply lands
//!    (the widened one), though the reply covered only the old arc. Is the
//!    op in the new sectors then missed?
//!
//! T (the holder) never initiates, so A's own rounds are the only path.
//! Each prints one line; run by hand with --ignored --nocapture.
#![cfg(feature = "sharding")]

use kitsune2_api::{DhtArc, Timestamp, Url};
use kitsune2_core::factories::{MemoryOp, set_fetch_send_fails};
use kitsune2_gossip::K2GossipConfig;
use kitsune2_gossip::harness::{
    K2GossipFunctionalTestFactory, K2GossipFunctionalTestHarness,
    MemoryOpRecord, set_gossip_accept_delay, set_sharding_paused,
};
use kitsune2_test_utils::random_bytes;
use kitsune2_test_utils::space::TEST_SPACE_ID;
use std::time::Duration;

const WAIT: Duration = Duration::from_secs(60);

/// A fresh op in the upper half of the ring.
fn upper_op() -> MemoryOpRecord {
    loop {
        let op = MemoryOp::new(Timestamp::now(), random_bytes(200));
        let id = op.compute_op_id();
        if id.loc() >= 0x8000_0000 {
            return MemoryOpRecord {
                op_id: id,
                op_data: op.op_data,
                created_at: op.created_at,
                stored_at: Timestamp::now(),
                processed: false,
            };
        }
    }
}

struct Pair {
    t: K2GossipFunctionalTestHarness,
    a: K2GossipFunctionalTestHarness,
    t_url: Url,
    x: MemoryOpRecord,
}

/// T: full ring, holds X, never initiates. A: targets `a_arc`, knows T.
async fn pair(a_arc: DhtArc) -> Pair {
    let cfg = |initiate_ms: u32| K2GossipConfig {
        initiate_interval_ms: initiate_ms,
        min_initiate_interval_ms: initiate_ms,
        initial_initiate_interval_ms: initiate_ms,
        initiate_jitter_ms: 50,
        ..Default::default()
    };
    let passive = K2GossipFunctionalTestFactory::create(
        TEST_SPACE_ID,
        false,
        Some(cfg(3_600_000)),
    )
    .await;
    let active = K2GossipFunctionalTestFactory::create(
        TEST_SPACE_ID,
        false,
        Some(cfg(250)),
    )
    .await;
    let t = passive.new_instance().await;
    let t_info = t.join_local_agent(DhtArc::FULL).await;
    let t_info = t
        .force_storage_arc(t_info.agent.clone(), DhtArc::FULL)
        .await;
    let x = upper_op();
    t.op_store
        .write()
        .await
        .op_list
        .insert(x.op_id.clone(), x.clone());
    let a = active.new_instance().await;
    let a_info = a.join_local_agent(a_arc).await;
    a.space
        .peer_store()
        .insert(vec![t_info.clone()])
        .await
        .unwrap();
    t.space.peer_store().insert(vec![a_info]).await.unwrap();
    let t_url = t_info.url.clone().expect("url");
    Pair { t, a, t_url, x }
}

async fn holds(h: &K2GossipFunctionalTestHarness, x: &MemoryOpRecord) -> bool {
    h.op_store.read().await.op_list.contains_key(&x.op_id)
}

async fn claimed(h: &K2GossipFunctionalTestHarness) -> DhtArc {
    h.space.local_agent_store().get_all().await.unwrap()[0]
        .get_cur_storage_arc()
}

async fn bookmark_past(p: &Pair) -> bool {
    p.a.peer_meta_store
        .new_ops_bookmark(p.t_url.clone())
        .await
        .unwrap()
        .is_some_and(|b| b > p.x.stored_at)
}

async fn wait_bookmark(p: &Pair) {
    let start = tokio::time::Instant::now();
    while !bookmark_past(p).await {
        assert!(
            start.elapsed() < Duration::from_secs(20),
            "A never gossiped with T"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

async fn widen(h: &K2GossipFunctionalTestHarness) {
    let la = h.space.local_agent_store().get_all().await.unwrap()[0].clone();
    la.set_tgt_storage_arc_hint(DhtArc::FULL);
    la.invoke_cb();
}

/// Poll until A holds X or WAIT passes; also note when A first claims the
/// full ring and whether it then held X.
async fn watch(p: &Pair) -> (Option<f64>, Option<f64>, bool) {
    let start = tokio::time::Instant::now();
    let (mut got, mut full, mut full_without) = (None, None, false);
    while start.elapsed() < WAIT {
        let s = start.elapsed().as_secs_f64();
        let has = holds(&p.a, &p.x).await;
        if got.is_none() && has {
            got = Some(s);
        }
        if full.is_none() && claimed(&p.a).await == DhtArc::FULL {
            full = Some(s);
            full_without = !has;
        }
        if got.is_some() && full.is_some() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    (got, full, full_without)
}

fn show(v: Option<f64>) -> String {
    v.map_or(format!("not within {} s", WAIT.as_secs()), |s| {
        format!("after {s:.1}s")
    })
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "forcing test, run by hand"]
async fn claim_without_recent_data() {
    let p = pair(DhtArc::Arc(0, 0x7fff_ffff)).await;
    wait_bookmark(&p).await;
    tokio::time::sleep(Duration::from_secs(2)).await;
    // Every fetch to T fails from here on: A can learn X's id, never X.
    set_fetch_send_fails(&p.t_url, true);
    widen(&p.a).await;
    let (got, full, without) = watch(&p).await;
    set_fetch_send_fails(&p.t_url, false);
    println!(
        "LAG1 claim without recent data: A claims the full ring {} ({}); A holds X {}",
        show(full),
        if full.is_none() {
            "never"
        } else if without {
            "WITHOUT X at that moment"
        } else {
            "with X"
        },
        show(got)
    );
    let _ = &p.t;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "forcing test, run by hand"]
async fn dropped_fetch_not_retried() {
    let control = std::env::var("LAG_CONTROL").is_ok_and(|v| v == "1");
    let p = pair(DhtArc::FULL).await;
    if !control {
        set_fetch_send_fails(&p.t_url, true);
    }
    // A's rounds with T report X's id; the fetch for it is dropped. (Not
    // waiting on the bookmark: with the fix, a dropped fetch forgets it.)
    tokio::time::sleep(Duration::from_secs(3)).await;
    let bm = bookmark_past(&p).await;
    let held_before = holds(&p.a, &p.x).await;
    set_fetch_send_fails(&p.t_url, false);
    let (got, full, without) = watch(&p).await;
    println!(
        "LAG2 dropped fetch{}: A held X when the block lifted {held_before}; \
         A holds X {} after it; A claims the full ring {}{}; bookmark past X \
         when lifted {bm}",
        if control { " (CONTROL, no block)" } else { "" },
        if held_before {
            "(already)".to_string()
        } else {
            show(got)
        },
        show(full),
        if without { " without X" } else { "" }
    );
    let _ = &p.t;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "forcing test, run by hand"]
async fn bookmark_race_on_widen() {
    let control = std::env::var("LAG_CONTROL").is_ok_and(|v| v == "1");
    let p = pair(DhtArc::Arc(0, 0x7fff_ffff)).await;
    wait_bookmark(&p).await;
    tokio::time::sleep(Duration::from_secs(2)).await;
    if !control {
        // Hold T's accepts back 1.5 s, let A's next round start, then
        // widen A while that round waits for its reply.
        set_gossip_accept_delay(Duration::from_millis(1_500));
        tokio::time::sleep(Duration::from_millis(400)).await;
    }
    widen(&p.a).await;
    if !control {
        tokio::time::sleep(Duration::from_secs(3)).await;
        set_gossip_accept_delay(Duration::ZERO);
    }
    let (got, full, without) = watch(&p).await;
    println!(
        "LAG3 bookmark race{}: A holds X {}; A claims the full ring {}{}",
        if control { " (CONTROL, no delay)" } else { "" },
        show(got),
        show(full),
        if without { " without X" } else { "" }
    );
    let _ = &p.t;
}

/// 4. `author_shrinks_with_only_copy`: in the churn test every hidden
/// sector was one recent op held only by its author, who had since shrunk
/// away from that sector while others claimed it (counted by claims, not
/// data). B claims the full ring and has already gossiped with T; T writes
/// X in the upper half and at once shrinks to the lower half. Gossip only
/// covers the arcs both claim, so does B ever get X? `LAG_CONTROL=1`: T
/// does not shrink.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "forcing test, run by hand"]
async fn author_shrinks_with_only_copy() {
    let control = std::env::var("LAG_CONTROL").is_ok_and(|v| v == "1");
    let cfg = K2GossipConfig {
        initiate_interval_ms: 250,
        min_initiate_interval_ms: 250,
        initial_initiate_interval_ms: 250,
        initiate_jitter_ms: 50,
        ..Default::default()
    };
    let f =
        K2GossipFunctionalTestFactory::create(TEST_SPACE_ID, false, Some(cfg))
            .await;
    let t = f.new_instance().await;
    let b = f.new_instance().await;
    let t_info = t.join_local_agent(DhtArc::FULL).await;
    // No sharding decisions: the arcs stay where the test puts them.
    set_sharding_paused(t_info.agent.clone(), true);
    let t_info = t
        .force_storage_arc(t_info.agent.clone(), DhtArc::FULL)
        .await;
    let b_info = b.join_local_agent(DhtArc::FULL).await;
    set_sharding_paused(b_info.agent.clone(), true);
    let b_info = b
        .force_storage_arc(b_info.agent.clone(), DhtArc::FULL)
        .await;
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
    let t_url = t_info.url.clone().expect("url");
    // Let them gossip first, so B's bookmark on T is current.
    let start = tokio::time::Instant::now();
    let now = Timestamp::now();
    while !b
        .peer_meta_store
        .new_ops_bookmark(t_url.clone())
        .await
        .unwrap()
        .is_some_and(|bm| bm > now)
    {
        assert!(start.elapsed() < Duration::from_secs(20), "no gossip");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let lower = DhtArc::Arc(0, 0x7fff_ffff);
    if !control {
        let la =
            t.space.local_agent_store().get_all().await.unwrap()[0].clone();
        la.set_tgt_storage_arc_hint(lower);
        let info = t.force_storage_arc(t_info.agent.clone(), lower).await;
        b.space.peer_store().insert(vec![info]).await.unwrap();
    }
    // X is written after the shrink, so no round can carry it first: the
    // state is the one the churn test ended in (T holds the only copy of a
    // recent op in a sector T no longer claims).
    let x = upper_op();
    t.op_store
        .write()
        .await
        .op_list
        .insert(x.op_id.clone(), x.clone());
    let start = tokio::time::Instant::now();
    let mut got = None;
    while start.elapsed() < WAIT {
        if holds(&b, &x).await {
            got = Some(start.elapsed().as_secs_f64());
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    println!(
        "LAG4 author shrinks with the only copy{}: B holds X {}; T still \
         holds X {}; T claims {:?}; B claims {:?}",
        if control { " (CONTROL, no shrink)" } else { "" },
        show(got),
        holds(&t, &x).await,
        claimed(&t).await,
        claimed(&b).await,
    );
}

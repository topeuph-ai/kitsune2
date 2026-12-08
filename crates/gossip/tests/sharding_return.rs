//! A peer that drops out briefly and comes back.
//!
//! When a send to a peer fails or its connection drops, kitsune2 marks the
//! peer's URL unresponsive. Until this branch nothing cleared that mark: it
//! stayed until the peer's agent info (as it stood when marked) expired,
//! 5-20 minutes later in Holochain. Meanwhile the marking node leaves the
//! peer out of its coverage count, and will not gossip with, fetch from or
//! publish to it, even though the peer is back and holds its data. The
//! simulator (polite-shrink sim/onoff_return.py) found this costly when
//! absences are short compared with that window.
//!
//! Two fixes are compared:
//!   clear     (kitsune2-side) lift the mark when the peer's preflight
//!             arrives on a new connection, i.e. when it is heard from again
//!   forgive   (sharding-side, `forgive_returned`) leave the mark alone but
//!             count the peer again in coverage once it has gossiped with
//!             this node since the mark, while it stays in contact
//!
//! The test: 12 nodes settle, then one node "blinks": every connection to
//! it is dropped and every other node marks it unresponsive with a 15-minute
//! expiry, as a real failed send would. The node itself carries on. We then
//! watch how many of those marks remain, and how much the other nodes store.
//!
//!   blink_cleared_on_contact      fix on: within 30 s no peer that shares
//!                                 data with the blinker still marks it.
//!                                 Peers that share none are only cleared
//!                                 if the blinker happens to contact them,
//!                                 which is timing-dependent, so they are
//!                                 reported, not asserted.
//!   blink_shunned_without_fix     fix off (old behaviour): marks remain
//!   blink_compare (ignored)       none / clear / forgive / both, RETURN_RUNS
//!                                 runs each: grows after the blink, storage.
//!                                 RETURN_CRITICAL=1 blinks a node whose
//!                                 absence leaves a sector below target, so
//!                                 the cost of treating it as gone shows.
#![cfg(feature = "sharding")]

mod common;

use common::*;
use kitsune2_api::{AgentInfoSigned, DhtArc, Timestamp, set_clear_on_contact};
use kitsune2_gossip::harness::{
    K2GossipFunctionalTestFactory, K2GossipFunctionalTestHarness,
};
use kitsune2_gossip::{K2GossipConfig, K2ShardingConfig};
use kitsune2_test_utils::space::TEST_SPACE_ID;
use std::sync::Arc;
use std::time::Duration;

const NODES: usize = 12;
const WATCH: Duration = Duration::from_secs(30);

struct Outcome {
    /// Seconds until no node still marked the blinker (None = never).
    cleared_after: Option<f64>,
    /// Marks still in place at the end of the watch, of NODES - 1.
    marks_left: usize,
    /// Of the marks left, how many sit on nodes whose arc overlaps the
    /// blinker's (the peers it gossips with first).
    marks_left_overlapping: usize,
    /// Grow events (any agent) after the blink.
    grows: usize,
    /// Ticks on which some node counted a marked peer as returned.
    forgiven: usize,
    /// Sectors stored by the other nodes just before the blink and at the end.
    stored_before: u64,
    stored_after: u64,
}

async fn stored(nodes: &[&K2GossipFunctionalTestHarness]) -> u64 {
    coverage(&agents(nodes).await)
        .iter()
        .map(|c| *c as u64)
        .sum()
}

async fn marks(
    others: &[K2GossipFunctionalTestHarness],
    url: &kitsune2_api::Url,
) -> usize {
    let mut n = 0;
    for o in others {
        if let Ok(Some(_)) = o
            .space
            .peer_meta_store()
            .get_unresponsive(url.clone())
            .await
        {
            n += 1;
        }
    }
    n
}

async fn blink(clear: bool, forgive: bool, critical: bool) -> Outcome {
    set_clear_on_contact(clear);
    let log = events();
    let factory = K2GossipFunctionalTestFactory::create(
        TEST_SPACE_ID,
        true,
        Some(K2GossipConfig {
            initiate_interval_ms: 250,
            min_initiate_interval_ms: 250,
            initial_initiate_interval_ms: 100,
            initiate_jitter_ms: 100,
            // These tests compare clear-on-contact and forgive_returned
            // alone, so the recheck of marked peers is off.
            recheck_marked_interval_ms: 0,
            ..Default::default()
        }),
    )
    .await
    .with_sharding_config(K2ShardingConfig {
        target_redundancy: 3,
        clamp_min_peers: 2,
        check_interval_ms: 100,
        intent_min_wait_ms: 1_000,
        lag_floor_ms: 250,
        lag_ceiling_ms: 2_000,
        forgive_returned: forgive,
        ..Default::default()
    });
    let mut nodes = Vec::new();
    let mut infos: Vec<Arc<AgentInfoSigned>> = Vec::new();
    for _ in 0..NODES {
        let n = factory.new_instance().await;
        seed_ops(&n).await;
        infos.push(n.join_local_agent(DhtArc::FULL).await);
        nodes.push(n);
    }
    for n in &nodes {
        n.space.peer_store().insert(infos.clone()).await.unwrap();
    }
    tokio::time::sleep(Duration::from_secs(30)).await;

    // Which node blinks. Critical: one whose absence leaves some sector it
    // holds below the target, so peers that count it as gone must grow.
    let mut pick = 0;
    if critical {
        let refs: Vec<_> = nodes.iter().collect();
        let cov = coverage(&agents(&refs).await);
        for (i, n) in nodes.iter().enumerate() {
            let tight = agents(&[n]).await.iter().any(|(_, _, r)| {
                r.is_some_and(|(s, e)| {
                    cov[s as usize..e as usize].iter().any(|c| *c <= 3)
                })
            });
            if tight {
                pick = i;
                break;
            }
        }
    }
    let blinker = nodes.remove(pick);
    let others = nodes;
    let url = infos[pick].url.clone().unwrap();
    let other_refs: Vec<_> = others.iter().collect();
    let stored_before = stored(&other_refs).await;

    // The blink: every connection to the node drops, and every peer marks
    // it unresponsive as a failed send would, with a long expiry.
    for (i, info) in infos.iter().enumerate() {
        if i == pick {
            continue;
        }
        blinker
            .transport
            .disconnect(info.url.clone().unwrap(), None)
            .await;
    }
    let expiry = Timestamp::now() + Duration::from_secs(15 * 60);
    for o in &others {
        o.space
            .peer_meta_store()
            .set_unresponsive(url.clone(), expiry, Timestamp::now())
            .await
            .unwrap();
    }

    log.lock().unwrap().clear();
    let t0 = tokio::time::Instant::now();
    let mut cleared_after = None;
    while t0.elapsed() < WATCH {
        if cleared_after.is_none() && marks(&others, &url).await == 0 {
            cleared_after = Some(t0.elapsed().as_secs_f64());
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    let span = |v: Vec<AgentView>| v.first().and_then(|a| a.2);
    let mine = span(agents(&[&blinker]).await);
    let mut marks_left_overlapping = 0;
    for o in &others {
        let marked = matches!(
            o.space
                .peer_meta_store()
                .get_unresponsive(url.clone())
                .await,
            Ok(Some(_))
        );
        let overlap = match (mine, span(agents(&[o]).await)) {
            (Some((a, b)), Some((c, d))) => a < d && c < b,
            _ => false,
        };
        if marked && overlap {
            marks_left_overlapping += 1;
        }
    }
    let (grows, forgiven) = {
        let l = log.lock().unwrap();
        (
            l.iter()
                .filter(|(_, m)| {
                    m.contains(GREW) || m.contains(CRITICAL_REPAIR)
                })
                .count(),
            l.iter()
                .filter(|(_, m)| m.contains("counting returned peers"))
                .count(),
        )
    };
    let out = Outcome {
        grows,
        forgiven,
        cleared_after,
        marks_left_overlapping,
        marks_left: marks(&others, &url).await,
        stored_before,
        stored_after: stored(&other_refs).await,
    };
    set_clear_on_contact(true);
    drop(blinker);
    out
}

#[tokio::test(flavor = "multi_thread")]
async fn blink_cleared_on_contact() {
    let _serial = SERIAL.lock().await;
    let o = blink(true, false, false).await;
    println!(
        "fix on: cleared after {:?} s, {} marks left ({} on overlapping peers)",
        o.cleared_after, o.marks_left, o.marks_left_overlapping
    );
    assert_eq!(
        o.marks_left_overlapping, 0,
        "a peer sharing data with the returned peer still marks it"
    );
    assert!(o.marks_left < NODES - 1, "no mark was cleared at all");
}

#[tokio::test(flavor = "multi_thread")]
async fn blink_shunned_without_fix() {
    let _serial = SERIAL.lock().await;
    let o = blink(false, false, false).await;
    println!("fix off: {} of {} marks left", o.marks_left, NODES - 1);
    assert_eq!(
        o.marks_left,
        NODES - 1,
        "without the fix nothing should lift the marks"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "slow comparison; RETURN_RUNS runs per arm"]
async fn blink_compare() {
    let _serial = SERIAL.lock().await;
    let critical = std::env::var("RETURN_CRITICAL").is_ok_and(|v| v == "1");
    let runs: usize = std::env::var("RETURN_RUNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    for (name, clear, forgive) in [
        ("none   ", false, false),
        ("clear  ", true, false),
        ("forgive", false, true),
        ("both   ", true, true),
    ] {
        for run in 0..runs {
            let o = blink(clear, forgive, critical).await;
            println!(
                "{name} run {run}: grows {}, forgiven ticks {}, marks left {}/{} ({} on overlapping peers), others store {} -> {} sectors",
                o.grows,
                o.forgiven,
                o.marks_left,
                NODES - 1,
                o.marks_left_overlapping,
                o.stored_before,
                o.stored_after
            );
        }
    }
}

//! Churn on real code: nodes leave and come back all the time, as in
//! deployed peer-to-peer networks, with one burst on top.
//!
//! Rates (agreed 2026-12-05, from published churn studies scaled to
//! kitsune2's own clocks, not to their hours): every second each online
//! node leaves with probability CHURN_P_PERMILLE/1000 (default 10). An
//! absence is short (2-10 s, 50%), medium (30-120 s, 48%) or permanent
//! (2%). That keeps roughly 25-30% of nodes offline at a time. At
//! CHURN_BURST_AT_S (default 300) a further CHURN_BURST_PCT (default 20)
//! of the online nodes leave together for 60-120 s, like an outage or a
//! network split. A returning node comes back as itself, with its data.
//!
//! CHURN_MODE: `asleep` (default; app closed or device suspended: the node
//! does nothing while away) or `netloss` (the node keeps running but can
//! reach no one, so it marks its peers unresponsive and decides alone).
//!
//! Measured every 500 ms during CHURN_S (default 600) seconds of churn:
//! - unavailable: sectors with no ONLINE holder (data that exists but
//!   cannot be reached right now), as sector-seconds and the worst moment;
//! - below R: sectors with fewer than R online holders, sector-seconds;
//! - copied: sectors added to any node's declared arc (each one is a
//!   sector's data copied in), the cost of repair;
//! - stored: mean total declared sectors, against the floor R x 512;
//! - lost: sectors with no holder left among nodes that will return.
//!
//! Then everyone due back returns and the network gets CHURN_TAIL_S
//! (default 90) seconds to recover. During that tail the test reports,
//! each minute and at the end, which nodes could still shrink and what
//! the controller saw when it did not ("shrink view").
//! It also counts every unresponsive mark online nodes hold on peers
//! that are online again ("MARKS"): both ways or not, on a peer sharing
//! data or not, set before or after the peer's last return.
//!
//! The network counts as settled before churn starts only when every
//! sector is at R, the layout has been stable for 15 s, and total storage
//! is within 1.5x the floor (so a network still at the full arc does not
//! pass).
//!
//! A node back from an absence re-handshakes with each peer it contacts,
//! as a real reconnect would, so clear-on-contact can lift the peer's
//! unresponsive mark. CHURN_CLEAR=0 turns clear-on-contact off.
//!
//! Each node also retries one peer it has marked every CHURN_RECHECK_MS
//! (default 2000; 0 = off, as in runs before 2026-12-07), and any gossip
//! message from a peer lifts its mark (`recheck_marked_interval_ms`).
//!
//! Network split (CHURN_SPLIT_AT_S > 0, default off): at that time a
//! random CHURN_SPLIT_PCT (default 30) of the nodes is cut off from the
//! rest for CHURN_SPLIT_FOR_S (default 120) seconds. Both sides keep
//! running and mark the other side unresponsive. Reported in a SPLIT
//! line: below R counted within each side, peak storage, copying, how
//! fast each side got back to R, and how fast storage came back down
//! after the heal. For a pure split, set CHURN_P_PERMILLE=0 and
//! CHURN_BURST_PCT=0.
//!
//! Rule as in sharding_scale: CHURN_RULE default|v7, CHURN_TARGET (5),
//! CHURN_REPAIR=1 for V4, CHURN_NODES (50), CHURN_SEED.
#![cfg(feature = "sharding")]

mod common;

use common::*;
use kitsune2_api::{AgentInfoSigned, DhtArc, Timestamp, Url};
use kitsune2_core::factories::{
    OfflineKind, set_mem_transport_offline, set_mem_transport_partition,
};
use kitsune2_dht::SECTOR_SIZE;
use kitsune2_gossip::harness::{
    K2GossipFunctionalTestFactory, K2GossipFunctionalTestHarness,
    set_sharding_paused,
};
use kitsune2_gossip::{K2GossipConfig, K2ShardingConfig};
use kitsune2_test_utils::space::TEST_SPACE_ID;
use std::sync::Arc;
use std::time::Duration;

fn env<T: std::str::FromStr>(key: &str, default: T) -> T {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn config(target: u32, v7: bool, repair: bool) -> K2ShardingConfig {
    K2ShardingConfig {
        target_redundancy: target,
        clamp_min_peers: 2,
        check_interval_ms: 100,
        grow_persistence: 1.0,
        shrink_persistence: 4.0,
        intent_wait: 2.5,
        intent_min_wait_ms: 1_000,
        lag_floor_ms: 250,
        lag_ceiling_ms: 2_000,
        agentinfo_encoding: false,
        patient_lowest: true,
        withdraw_on_stand_down: true,
        require_recent_contact: recent_contact(),
        forgive_returned: true,
        announce_alongside: true,
        coordinated_growth: v7,
        critical_repair: true,
        real_only_growth: real_only_growth(),
        expanding_repair: repair,
        repair_stagger: 2.0,
        share_floor: share_floor(),
        pinned: false,
        probe_sibling_holders: probe_holders(),
        probe_interval_ms: 1_000,
    }
}

/// Seeded xorshift, so the churn schedule repeats for a given seed.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// Uniform in [0, 1).
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn between(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }
}

/// One node's churn state.
struct Slot {
    url: Url,
    agent: kitsune2_api::AgentId,
    /// None: online. Some(None): gone for good. Some(Some(t)): back at t.
    away: Option<Option<tokio::time::Instant>>,
    /// When it last came back, if it has been away.
    returned: Option<Timestamp>,
    /// When it last left.
    left: Option<Timestamp>,
}

/// Print the ops behind sectors counted at R but truly below it: claimed
/// by at least `target` online nodes, held by fewer. At most 30 lines a
/// run.
#[allow(clippy::too_many_arguments)]
/// An op the author keeps publishing until R other nodes have held it.
struct HcPending {
    op_id: kitsune2_api::OpId,
    author: usize,
    last: tokio::time::Instant,
    receipts: Vec<usize>,
}

#[derive(Default)]
struct HcStats {
    sends: u32,
    resends: u32,
    done: u32,
}

/// The author publishes `op_id` to every online node whose current arc
/// covers it. Returns how many it was sent to.
async fn hc_send(
    all: &[&K2GossipFunctionalTestHarness],
    slots: &[Slot],
    author: usize,
    op_id: &kitsune2_api::OpId,
) -> u32 {
    let mut n = 0;
    for (j, h) in all.iter().enumerate() {
        if j == author || slots[j].away.is_some() {
            continue;
        }
        let arc = h.space.local_agent_store().get_all().await.unwrap()[0]
            .get_cur_storage_arc();
        if !arc.contains(op_id.loc()) {
            continue;
        }
        let _ = all[author]
            .space
            .publish()
            .publish_ops(
                vec![kitsune2_api::PublishOp {
                    op_id: op_id.clone(),
                    metadata: None,
                }],
                slots[j].url.clone(),
            )
            .await;
        n += 1;
    }
    n
}

/// Note receipts (online nodes other than the author now holding the op),
/// drop ops with R of them, and re-send the rest every 60 s while the
/// author is online.
async fn hc_tick(
    all: &[&K2GossipFunctionalTestHarness],
    slots: &[Slot],
    target: u32,
    pending: &mut Vec<HcPending>,
    hc: &mut HcStats,
) {
    let mut keep = Vec::with_capacity(pending.len());
    for mut p in pending.drain(..) {
        for (j, h) in all.iter().enumerate() {
            if j != p.author
                && slots[j].away.is_none()
                && !p.receipts.contains(&j)
                && h.op_store.read().await.op_list.contains_key(&p.op_id)
            {
                p.receipts.push(j);
            }
        }
        if p.receipts.len() >= target as usize {
            hc.done += 1;
            continue;
        }
        if slots[p.author].away.is_none()
            && p.last.elapsed() >= Duration::from_secs(60)
        {
            p.last = tokio::time::Instant::now();
            hc.resends += 1;
            hc.sends += hc_send(all, slots, p.author, &p.op_id).await;
        }
        keep.push(p);
    }
    *pending = keep;
}

async fn report_hidden(
    label: &str,
    all: &[&K2GossipFunctionalTestHarness],
    online: &[bool],
    target: u32,
    agents: &[String],
    t: f64,
    printed: &mut usize,
) {
    if *printed >= 30 {
        return;
    }
    let now = Timestamp::now();
    for m in missing_detail(all, online).await {
        let (h, l) = (m.having.len() as u32, m.lacking.len() as u32);
        if h >= target || h + l < target {
            continue;
        }
        let author = m
            .author
            .as_ref()
            .and_then(|a| agents.iter().position(|x| x == a));
        println!(
            "HIDDEN {label} t={t:.0}s: op in sector {} written {:.0}s ago by {}; \
             claimers without it {:?}; with it {:?}; holders not claiming it {:?}",
            m.op.loc() / SECTOR_SIZE,
            (now.as_micros() - m.created.as_micros()) as f64 / 1e6,
            author.map_or("start-up".to_string(), |i| format!(
                "node {i} ({})",
                if online[i] { "online" } else { "away" }
            )),
            m.lacking,
            m.having,
            m.unclaimed_holders,
        );
        *printed += 1;
        if *printed >= 30 {
            return;
        }
    }
}

fn width(r: Option<(u32, u32)>) -> u32 {
    r.map_or(0, |(s, e)| e - s)
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "churn test, run by hand"]
async fn churn() {
    let _serial = SERIAL.lock().await;
    ledger_clear();
    let n: usize = env("CHURN_NODES", 50);
    let target: u32 = env("CHURN_TARGET", 5);
    let rule = std::env::var("CHURN_RULE").unwrap_or("v7".into());
    let repair = std::env::var("CHURN_REPAIR").is_ok_and(|v| v == "1");
    let mode = std::env::var("CHURN_MODE").unwrap_or("asleep".into());
    // Lift a peer's unresponsive mark when it reconnects (kitsune2_api
    // clear-on-contact; the mem transport re-handshakes on return).
    let clear = env("CHURN_CLEAR", 1u8) == 1;
    // Recheck one marked peer this often (0 = off). Scaled like the
    // gossip intervals here: 2 s against kitsune2's default of 30 s.
    let recheck_ms: u32 = env("CHURN_RECHECK_MS", 2_000);
    kitsune2_api::set_clear_on_contact(clear);
    let kind = if mode == "netloss" {
        OfflineKind::NetworkLost
    } else {
        OfflineKind::Asleep
    };
    let churn_s: u64 = env("CHURN_S", 600);
    let tail_s: u64 = env("CHURN_TAIL_S", 90);
    let p_leave: f64 = env::<f64>("CHURN_P_PERMILLE", 10.0) / 1000.0;
    let burst_at: u64 = env("CHURN_BURST_AT_S", 300);
    let burst_pct: f64 = env("CHURN_BURST_PCT", 20.0);
    let split_at: u64 = env("CHURN_SPLIT_AT_S", 0);
    let split_pct: f64 = env("CHURN_SPLIT_PCT", 30.0);
    let split_for: u64 = env("CHURN_SPLIT_FOR_S", 120);
    let seed: u64 = env("CHURN_SEED", 0);
    let seed = if seed == 0 {
        u64::from_le_bytes(
            kitsune2_test_utils::random_bytes(8)[..8]
                .try_into()
                .unwrap(),
        ) | 1
    } else {
        seed
    };
    let mut rng = Rng(seed);
    let label = format!(
        "{rule}{}{}{} R={target} N={n} {mode} seed={seed}",
        if repair { "+V4" } else { "" },
        if clear { "" } else { " no-clear" },
        if recheck_ms > 0 { "" } else { " no-recheck" }
    );

    let factory = K2GossipFunctionalTestFactory::create(
        TEST_SPACE_ID,
        true,
        Some(K2GossipConfig {
            initiate_interval_ms: 250,
            min_initiate_interval_ms: 250,
            initial_initiate_interval_ms: 100,
            initiate_jitter_ms: 100,
            recheck_marked_interval_ms: recheck_ms,
            ..Default::default()
        }),
    )
    .await
    .with_sharding_config(config(target, rule == "v7", repair));
    let mut harnesses = Vec::new();
    let mut infos: Vec<Arc<AgentInfoSigned>> = Vec::new();
    for _ in 0..n {
        let node = factory.new_instance().await;
        seed_ops(&node).await;
        infos.push(node.join_local_agent(DhtArc::FULL).await);
        harnesses.push(node);
    }
    for node in &harnesses {
        node.space.peer_store().insert(infos.clone()).await.unwrap();
    }
    let all: Vec<_> = harnesses.iter().collect();

    // Settle: every sector at R and the layout unchanged for 15 s (at
    // most 400 s).
    let t0 = tokio::time::Instant::now();
    let mut last = Vec::new();
    let mut stable_since = t0;
    loop {
        let view = agents(&all).await;
        let ranges: Vec<_> = view.iter().map(|(_, _, r)| *r).collect();
        if ranges != last {
            last = ranges;
            stable_since = tokio::time::Instant::now();
        }
        let min = *coverage(&view).iter().min().unwrap();
        let stored: u32 = view.iter().map(|(_, _, r)| width(*r)).sum();
        // Settled means sharded: at R everywhere, unchanged for 15 s, and
        // storage near the floor. (Without the storage check, a network
        // that has not started shrinking yet, every node still at the full
        // arc, passes as settled.)
        let near_floor = stored <= target * 512 * 3 / 2;
        if (min >= target
            && near_floor
            && stable_since.elapsed() >= Duration::from_secs(15))
            || t0.elapsed() >= Duration::from_secs(400)
        {
            println!(
                "CHURN {label}: settled {} at {:.0}s, stored {stored} (floor {})",
                min >= target && near_floor,
                t0.elapsed().as_secs_f64(),
                target * 512
            );
            break;
        }
        tokio::time::sleep(Duration::from_secs(1)).await;
    }

    let mut slots: Vec<Slot> = infos
        .iter()
        .map(|i| Slot {
            url: i.url.clone().unwrap(),
            agent: i.agent.clone(),
            away: None,
            returned: None,
            left: None,
        })
        .collect();
    let go = |s: &mut Slot, back: Option<tokio::time::Instant>| {
        set_mem_transport_offline(&s.url, Some(kind));
        if kind == OfflineKind::Asleep {
            set_sharding_paused(s.agent.clone(), true);
        }
        s.away = Some(back);
        s.left = Some(Timestamp::now());
    };
    let come_back = |s: &mut Slot| {
        set_mem_transport_offline(&s.url, None);
        set_sharding_paused(s.agent.clone(), false);
        s.away = None;
        s.returned = Some(Timestamp::now());
    };

    let start = tokio::time::Instant::now();
    let (mut short, mut medium, mut permanent, mut burst_n) = (0, 0, 0, 0);
    let mut burst_done = false;
    let (mut unavail_ss, mut below_ss, mut offline_ss) =
        (0.0f64, 0.0f64, 0.0f64);
    let mut worst_unavail = 0usize;
    let mut any_unavail_s = 0.0f64;
    let mut copied: u64 = 0;
    let mut stored_sum = 0.0f64;
    let mut samples = 0u64;
    let mut worst_lost = 0usize;
    let mut prev_w: Vec<u32> = agents(&all)
        .await
        .iter()
        .map(|(_, _, r)| width(*r))
        .collect();
    let mut next_second = start;
    let mut next_report = start + Duration::from_secs(60);
    let mut data_next = tokio::time::Instant::now();
    let publish = env("CHURN_PUBLISH", 1u32) == 1;
    let mut data_pub = tokio::time::Instant::now();
    // Its own generator, so the churn schedule per seed is unchanged.
    let mut pub_rng = Rng(seed ^ 0x005e_ed0f_da7a);
    let mut published = 0u32;
    // Holochain-style publishing (CHURN_HC_PUBLISH=1): the author sends each
    // new op to every online node claiming its location, then re-sends every
    // 60 s while online until R nodes other than itself have held it (the
    // validation receipts Holochain waits for).
    let hc_publish = env("CHURN_HC_PUBLISH", 0u32) == 1;
    let mut hc_pending: Vec<HcPending> = Vec::new();
    let mut hc = HcStats::default();
    let (mut data_hidden_ss, mut data_true_below_ss, mut data_claimed_below_ss) =
        (0f64, 0f64, 0f64);
    let (mut data_worst, mut data_worst_pairs, mut data_worst_nodes) =
        (0usize, 0usize, 0usize);
    let mut data_last = DataCheck::default();
    let (mut lost_ops_worst, mut lost_secs_worst) = (0usize, 0usize);
    let dt = 0.5;
    // Split state: per node group (0 majority, 1 minority) while split.
    let mut split_rng = Rng(seed ^ 0x5911_7000_0000_0001);
    let mut split_groups: Option<Vec<u8>> = None;
    // Groups of the last split, kept for the end-of-run diagnostics.
    let mut last_groups: Vec<u8> = Vec::new();
    let agent_names: Vec<String> =
        slots.iter().map(|s| format!("{:?}", s.agent)).collect();
    let mut hidden_printed = 0usize;
    let mut split_done = false;
    let mut split_start: Option<tokio::time::Instant> = None;
    let mut heal_at: Option<tokio::time::Instant> = None;
    let (mut side_below_ss, mut split_copied) = (0f64, 0u64);
    let mut side_worst = [0usize; 2];
    let mut side_back: [Option<f64>; 2] = [None, None];
    let (mut stored_before_split, mut peak_split, mut peak_after_heal) =
        (0u32, 0u32, 0u32);
    let mut down_after_heal: Option<f64> = None;

    while start.elapsed() < Duration::from_secs(churn_s) {
        let now = tokio::time::Instant::now();
        if now >= next_second {
            next_second += Duration::from_secs(1);
            for s in slots.iter_mut() {
                match s.away {
                    Some(Some(t)) if now >= t => come_back(s),
                    None if rng.unit() < p_leave => {
                        let u = rng.unit();
                        if u < 0.50 {
                            short += 1;
                            let d = rng.between(2.0, 10.0);
                            go(s, Some(now + Duration::from_secs_f64(d)));
                        } else if u < 0.98 {
                            medium += 1;
                            let d = rng.between(30.0, 120.0);
                            go(s, Some(now + Duration::from_secs_f64(d)));
                        } else {
                            permanent += 1;
                            go(s, None);
                        }
                    }
                    _ => {}
                }
            }
            if !burst_done && start.elapsed() >= Duration::from_secs(burst_at) {
                burst_done = true;
                let online: Vec<usize> =
                    (0..n).filter(|&i| slots[i].away.is_none()).collect();
                let k =
                    (online.len() as f64 * burst_pct / 100.0).round() as usize;
                let mut pick = online;
                for i in 0..k {
                    let j = i + (rng.next() as usize) % (pick.len() - i);
                    pick.swap(i, j);
                }
                for &i in &pick[..k] {
                    let d = rng.between(60.0, 120.0);
                    go(&mut slots[i], Some(now + Duration::from_secs_f64(d)));
                }
                burst_n = k;
                println!(
                    "  burst at {:.0}s: {k} of {} online nodes leave for 60-120 s",
                    start.elapsed().as_secs_f64(),
                    pick.len()
                );
            }
        }

        // Network split and heal.
        if split_at > 0
            && !split_done
            && split_groups.is_none()
            && start.elapsed() >= Duration::from_secs(split_at)
        {
            let k = (n as f64 * split_pct / 100.0).round() as usize;
            let mut pick: Vec<usize> = (0..n).collect();
            for i in 0..k {
                let j = i + (split_rng.next() as usize) % (n - i);
                pick.swap(i, j);
            }
            let mut g = vec![0u8; n];
            for &i in &pick[..k] {
                g[i] = 1;
            }
            set_mem_transport_partition(Some(
                slots
                    .iter()
                    .zip(&g)
                    .map(|(s, &x)| (s.url.clone(), x))
                    .collect(),
            ));
            stored_before_split =
                agents(&all).await.iter().map(|(_, _, r)| width(*r)).sum();
            println!(
                "  split at {:.0}s: {k} of {n} nodes cut off from the rest for {split_for} s (stored {stored_before_split})",
                start.elapsed().as_secs_f64()
            );
            last_groups = g.clone();
            split_groups = Some(g);
            split_start = Some(tokio::time::Instant::now());
        }
        if let Some(t) = split_start
            && split_groups.is_some()
            && t.elapsed() >= Duration::from_secs(split_for)
        {
            set_mem_transport_partition(None);
            split_groups = None;
            split_done = true;
            heal_at = Some(tokio::time::Instant::now());
            println!("  heal at {:.0}s", start.elapsed().as_secs_f64());
        }

        // Measure.
        let view = agents(&all).await;
        let w: Vec<u32> = view.iter().map(|(_, _, r)| width(*r)).collect();
        for (a, b) in prev_w.iter().zip(&w) {
            if b > a {
                copied += (b - a) as u64;
                if split_groups.is_some() || heal_at.is_some() {
                    split_copied += (b - a) as u64;
                }
            }
        }
        prev_w = w.clone();
        let stored_now: u32 = w.iter().sum();
        if let Some(g) = &split_groups {
            peak_split = peak_split.max(stored_now);
            let el = split_start.unwrap().elapsed().as_secs_f64();
            for side in 0..2u8 {
                let sv: Vec<AgentView> = view
                    .iter()
                    .zip(&slots)
                    .zip(g)
                    .filter(|((_, s), x)| **x == side && s.away.is_none())
                    .map(|((v, _), _)| v.clone())
                    .collect();
                let b = coverage(&sv).iter().filter(|&&c| c < target).count();
                side_below_ss += b as f64 * dt;
                let i = side as usize;
                side_worst[i] = side_worst[i].max(b);
                if b == 0 && side_back[i].is_none() && el > 1.0 {
                    side_back[i] = Some(el);
                }
            }
        }
        if let Some(h) = heal_at {
            peak_after_heal = peak_after_heal.max(stored_now);
            if down_after_heal.is_none()
                && stored_now as f64 <= stored_before_split as f64 * 1.1
            {
                down_after_heal = Some(h.elapsed().as_secs_f64());
            }
        }
        stored_sum += w.iter().sum::<u32>() as f64;
        samples += 1;
        let online_view: Vec<AgentView> = view
            .iter()
            .zip(&slots)
            .filter(|(_, s)| s.away.is_none())
            .map(|(v, _)| v.clone())
            .collect();
        let cov_on = coverage(&online_view);
        let zero = cov_on.iter().filter(|&&c| c == 0).count();
        let below = cov_on.iter().filter(|&&c| c < target).count();
        unavail_ss += zero as f64 * dt;
        below_ss += below as f64 * dt;
        if zero > 0 {
            any_unavail_s += dt;
        }
        worst_unavail = worst_unavail.max(zero);
        offline_ss +=
            slots.iter().filter(|s| s.away.is_some()).count() as f64 * dt;
        // Lost: no holder among nodes that will come back.
        let keep_view: Vec<AgentView> = view
            .iter()
            .zip(&slots)
            .filter(|(_, s)| !matches!(s.away, Some(None)))
            .map(|(v, _)| v.clone())
            .collect();
        let lost = coverage(&keep_view).iter().filter(|&&c| c == 0).count();
        worst_lost = worst_lost.max(lost);

        // New data, as apps publish it (CHURN_PUBLISH=0 turns it off).
        if publish && data_pub.elapsed() >= Duration::from_secs(2) {
            data_pub = tokio::time::Instant::now();
            let on: Vec<usize> = (0..slots.len())
                .filter(|&i| slots[i].away.is_none())
                .collect();
            if !on.is_empty() {
                let i = on[(pub_rng.next() as usize) % on.len()];
                if let Some(op_id) = write_new_op(all[i]).await {
                    published += 1;
                    if hc_publish {
                        hc.sends += hc_send(&all, &slots, i, &op_id).await;
                        hc_pending.push(HcPending {
                            op_id,
                            author: i,
                            last: tokio::time::Instant::now(),
                            receipts: Vec::new(),
                        });
                    }
                }
            }
        }

        if hc_publish {
            hc_tick(&all, &slots, target, &mut hc_pending, &mut hc).await;
        }
        if data_next.elapsed() >= Duration::from_secs(5) {
            let dt5 = data_next.elapsed().as_secs_f64();
            data_next = tokio::time::Instant::now();
            let online: Vec<bool> =
                slots.iter().map(|s| s.away.is_none()).collect();
            let keep: Vec<bool> = slots
                .iter()
                .map(|s| !matches!(s.away, Some(None)))
                .collect();
            let dc = data_check(&all, &online, &keep, target).await;
            if dc.hidden > 0 && split_groups.is_none() {
                report_hidden(
                    &label,
                    &all,
                    &online,
                    target,
                    &agent_names,
                    start.elapsed().as_secs_f64(),
                    &mut hidden_printed,
                )
                .await;
            }
            data_hidden_ss += dc.hidden as f64 * dt5;
            data_true_below_ss += dc.true_below as f64 * dt5;
            data_claimed_below_ss += dc.claimed_below as f64 * dt5;
            data_worst = data_worst.max(dc.hidden);
            data_worst_pairs = data_worst_pairs.max(dc.false_pairs);
            data_worst_nodes = data_worst_nodes.max(dc.false_nodes);
            lost_ops_worst = lost_ops_worst.max(dc.lost_ops);
            lost_secs_worst = lost_secs_worst.max(dc.lost_sectors);
            data_last = dc;
        }

        if now >= next_report {
            next_report += Duration::from_secs(60);
            println!(
                "  t={:>4.0}s: offline {}, unavailable now {zero}, below R now {below}, copied so far {copied}, stored {}",
                start.elapsed().as_secs_f64(),
                slots.iter().filter(|s| s.away.is_some()).count(),
                w.iter().sum::<u32>()
            );
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }

    if split_at > 0 {
        if split_groups.is_some() {
            set_mem_transport_partition(None);
        }
        let f = |x: Option<f64>| {
            x.map_or("never".to_string(), |v| format!("{v:.0}s"))
        };
        println!(
            "SPLIT {label}: {split_pct:.0}% cut off for {split_for}s; below R within each side {side_below_ss:.0} sector-s (worst at once: majority {}, minority {}); each side back at R after: majority {}, minority {}; stored before {stored_before_split}, peak during split {peak_split} ({:.2}x), peak after heal {peak_after_heal}; copied during split and after {split_copied}; storage back within 10% of before {} after the heal",
            side_worst[0],
            side_worst[1],
            f(side_back[0]),
            f(side_back[1]),
            peak_split as f64 / stored_before_split.max(1) as f64,
            f(down_after_heal)
        );
    }

    // Tail: everyone due back returns; watch the recovery.
    for s in slots.iter_mut() {
        if matches!(s.away, Some(Some(_))) {
            come_back(s);
        }
    }
    // Record sharding events from here on only (the churn phase would
    // pile up millions of probe events).
    let ev = events();
    let tail = tokio::time::Instant::now();
    let mut next_tail_report = tail + Duration::from_secs(60);
    let mut back_at: Option<f64> = None;
    let (mut below_end, mut stored_end) = (0usize, 0u32);
    while tail.elapsed() < Duration::from_secs(tail_s) {
        let view = agents(&all).await;
        let online_view: Vec<AgentView> = view
            .iter()
            .zip(&slots)
            .filter(|(_, s)| s.away.is_none())
            .map(|(v, _)| v.clone())
            .collect();
        let w: Vec<u32> = view.iter().map(|(_, _, r)| width(*r)).collect();
        for (a, b) in prev_w.iter().zip(&w) {
            if b > a {
                copied += (b - a) as u64;
            }
        }
        prev_w = w;
        let cov = coverage(&online_view);
        below_end = cov.iter().filter(|&&c| c < target).count();
        stored_end = online_view.iter().map(|(_, _, r)| width(*r)).sum();
        if hc_publish {
            hc_tick(&all, &slots, target, &mut hc_pending, &mut hc).await;
        }
        if data_next.elapsed() >= Duration::from_secs(5) {
            let dt5 = data_next.elapsed().as_secs_f64();
            data_next = tokio::time::Instant::now();
            let online: Vec<bool> =
                slots.iter().map(|s| s.away.is_none()).collect();
            let keep: Vec<bool> = slots
                .iter()
                .map(|s| !matches!(s.away, Some(None)))
                .collect();
            let dc = data_check(&all, &online, &keep, target).await;
            if dc.hidden > 0 && split_groups.is_none() {
                report_hidden(
                    &label,
                    &all,
                    &online,
                    target,
                    &agent_names,
                    start.elapsed().as_secs_f64(),
                    &mut hidden_printed,
                )
                .await;
            }
            data_hidden_ss += dc.hidden as f64 * dt5;
            data_true_below_ss += dc.true_below as f64 * dt5;
            data_claimed_below_ss += dc.claimed_below as f64 * dt5;
            data_worst = data_worst.max(dc.hidden);
            data_worst_pairs = data_worst_pairs.max(dc.false_pairs);
            data_worst_nodes = data_worst_nodes.max(dc.false_nodes);
            lost_ops_worst = lost_ops_worst.max(dc.lost_ops);
            lost_secs_worst = lost_secs_worst.max(dc.lost_sectors);
            data_last = dc;
        }
        if below_end == 0 && back_at.is_none() {
            back_at = Some(tail.elapsed().as_secs_f64());
        }
        if tokio::time::Instant::now() >= next_tail_report {
            next_tail_report += Duration::from_secs(60);
            let (mid, _) = mid_grow(&all).await;
            println!(
                "  tail t={:.0}s: stored {stored_end}, could shrink {}, mid-grow {}, events {}",
                tail.elapsed().as_secs_f64(),
                could_shrink(&online_view, target).len(),
                mid.len(),
                tally(&ev.lock().unwrap(), None),
            );
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    // Why storage stays up: for every online node whose vacate half could
    // safely go, is it mid-grow (the controller decides nothing until its
    // arc catches up) and what did it do during the tail?
    {
        let view = agents(&all).await;
        let online_view: Vec<AgentView> = view
            .iter()
            .zip(&slots)
            .filter(|(_, s)| s.away.is_none())
            .map(|(v, _)| v.clone())
            .collect();
        let could = could_shrink(&online_view, target);
        let (mid, arcs) = mid_grow(&all).await;
        let evs = ev.lock().unwrap().clone();
        let n_mid = could.iter().filter(|id| mid.contains(*id)).count();
        println!(
            "  TAILEND could shrink {} (of {} online), of which mid-grow {n_mid}; all tail events: {}",
            could.len(),
            online_view.len(),
            tally(&evs, None)
        );
        // The last shrink view of every online node at the full arc.
        let glog = grow_log().lock().unwrap().clone();
        let field = |r: &Vec<(String, String)>, k: &str| {
            r.iter()
                .find(|(f, _)| f == k)
                .map_or("?".to_string(), |(_, v)| v.clone())
        };
        let mut hist: std::collections::BTreeMap<String, usize> =
            Default::default();
        for id in &could {
            if let Some((_, _, r)) = glog
                .iter()
                .rev()
                .find(|(a, m, _)| a == id && m.contains("shrink view"))
            {
                *hist
                    .entry(format!(
                        "shrink_min {} grow_min {} marked {} visible {}",
                        field(r, "shrink_min"),
                        field(r, "grow_min"),
                        field(r, "marked"),
                        field(r, "visible")
                    ))
                    .or_default() += 1;
            }
        }
        for (k, c) in &hist {
            println!("  SHRINKVIEW x{c}: {k}");
        }
        for id in could.iter().take(5) {
            if let Some((_, _, r)) = glog
                .iter()
                .rev()
                .find(|(a, m, _)| a == id && m.contains("shrink view"))
            {
                println!("  VIEW {} {:?}", &id[..id.len().min(14)], r);
            }
        }
        for id in could.iter().take(12) {
            println!(
                "  TAILNODE {} arcs {} events: {}",
                &id[..id.len().min(14)],
                arcs.iter()
                    .find(|(a, _)| a == id)
                    .map_or("?".into(), |(_, x)| x.clone()),
                tally(&evs, Some(id))
            );
        }
    }
    // Stale marks: every online node's unresponsive marks on peers that
    // are online now. A mark set before the peer's last return should have
    // been lifted by contact; one set after it is a fresh failure.
    {
        let view = agents(&all).await;
        let mut m: Vec<Vec<Option<Timestamp>>> = vec![vec![None; n]; n];
        for i in 0..n {
            if slots[i].away.is_some() {
                continue;
            }
            for j in 0..n {
                if j != i {
                    m[i][j] = harnesses[i]
                        .space
                        .peer_meta_store()
                        .get_unresponsive(slots[j].url.clone())
                        .await
                        .ok()
                        .flatten();
                }
            }
        }
        let overlaps =
            |a: Option<(u32, u32)>, b: Option<(u32, u32)>| match (a, b) {
                (Some((s1, e1)), Some((s2, e2))) => s1 < e2 && s2 < e1,
                _ => false,
            };
        let (mut total, mut mutual, mut overlap, mut before, mut after) =
            (0, 0, 0, 0, 0);
        let (mut never_away, mut on_gone, mut markers, mut max_per) =
            (0, 0, 0, 0);
        for i in 0..n {
            if slots[i].away.is_some() {
                continue;
            }
            let mut mine = 0;
            for j in 0..n {
                let Some(when) = m[i][j] else { continue };
                if matches!(slots[j].away, Some(None)) {
                    on_gone += 1;
                    continue;
                }
                if slots[j].away.is_some() {
                    continue;
                }
                total += 1;
                mine += 1;
                if m[j][i].is_some() {
                    mutual += 1;
                }
                if overlaps(view[i].2, view[j].2) {
                    overlap += 1;
                }
                match slots[j].returned {
                    None => never_away += 1,
                    Some(r) if when < r => before += 1,
                    Some(_) => after += 1,
                }
            }
            if mine > 0 {
                markers += 1;
                max_per = max_per.max(mine);
            }
        }
        println!(
            "  MARKS on online peers {total} (held by {markers} nodes, at most {max_per} each):              mutual {mutual}, arcs overlap {overlap}, set before the peer's last return {before},              after it {after}, peer never away {never_away}; on peers gone for good {on_gone}"
        );
    }
    // Lost-op diagnostic, before the permanently gone come back: who
    // wrote each lost op, whether that node left for good, and how far
    // the op spread first. Times in seconds; "after write" is from the
    // op's creation.
    {
        let keep: Vec<bool> = slots
            .iter()
            .map(|s| !matches!(s.away, Some(None)))
            .collect();
        let secs = |a: Timestamp, b: Timestamp| {
            (b.as_micros() - a.as_micros()) as f64 / 1e6
        };
        let now = Timestamp::now();
        let side_of = |i: usize| last_groups.get(i).copied().unwrap_or(0);
        let lost = lost_detail(&all, &keep).await;
        for l in lost.iter().take(10) {
            let author = l.author.as_ref().and_then(|a| {
                slots.iter().position(|s| format!("{:?}", s.agent) == *a)
            });
            let who = match author {
                None => "start-up data (no single author)".to_string(),
                Some(i) => {
                    let s = &slots[i];
                    let fate = match s.away {
                        Some(None) => "left for good",
                        Some(Some(_)) => "away, due back",
                        None => "online",
                    };
                    format!(
                        "author node {i} ({fate}; last left {})",
                        s.left.map_or("never".to_string(), |t| format!(
                            "{:.1}s after write",
                            secs(l.created, t)
                        ))
                    )
                }
            };
            println!(
                "LOST {label}: op in sector {}: {who}; most holders at once {}; \
                 two or more holders {}; last held {}",
                l.op.loc() / SECTOR_SIZE,
                l.max_holders,
                l.first_two.map_or("never".to_string(), |t| format!(
                    "{:.1}s after write",
                    secs(l.created, t)
                )),
                l.last_held.map_or("never seen".to_string(), |t| format!(
                    "{:.1}s after write ({:.0}s ago)",
                    secs(l.created, t),
                    secs(t, now)
                ))
            );
        }
        if lost.is_empty() {
            println!("LOST {label}: none");
        }
        if hc_publish {
            println!(
                "HCPUB {label}: ops sent to {} claimers in all; {} re-sends; \
                 {} ops reached R holders; {} still short at the end",
                hc.sends,
                hc.resends,
                hc.done,
                hc_pending.len()
            );
        }
        // Why a sector is counted at R but truly below it: which op the
        // claimers lack, and who holds it.
        let online: Vec<bool> =
            slots.iter().map(|s| s.away.is_none()).collect();
        let missing = missing_detail(&all, &online).await;
        for m in missing.iter().take(10) {
            let author = m.author.as_ref().and_then(|a| {
                slots.iter().position(|s| format!("{:?}", s.agent) == *a)
            });
            println!(
                "MISSING {label}: op in sector {} written {:.0}s ago by {}; \
                 claimers without it {:?}; claimers with it {:?}; \
                 holders not claiming the sector {:?}; split side of each \
                 (without/with/unclaimed): {:?} / {:?} / {:?}",
                m.op.loc() / SECTOR_SIZE,
                secs(m.created, now),
                author.map_or("start-up".to_string(), |i| format!("node {i}")),
                m.lacking,
                m.having,
                m.unclaimed_holders,
                m.lacking.iter().map(|&i| side_of(i)).collect::<Vec<_>>(),
                m.having.iter().map(|&i| side_of(i)).collect::<Vec<_>>(),
                m.unclaimed_holders
                    .iter()
                    .map(|&i| side_of(i))
                    .collect::<Vec<_>>(),
            );
        }
        println!(
            "MISSING {label}: {} ops claimed without the data",
            missing.len()
        );
    }
    for s in slots.iter_mut() {
        if s.away.is_some() {
            come_back(s);
        }
    }

    println!(
        "DATA {label}: sectors counted at R but truly below it: worst {data_worst} at once,          {data_hidden_ss:.0} sector-s; truly below R {data_true_below_ss:.0} sector-s          against {data_claimed_below_ss:.0} counted (checked every 5 s); claims without the          data: worst {data_worst_pairs} (node, sector) pairs on {data_worst_nodes} nodes;          at the end: truly below R {}, hidden {}, false pairs {} on {} nodes;          new ops published during churn {published}; \
         written data gone from every node still to return: worst {lost_ops_worst} ops \
         in {lost_secs_worst} sectors, at the end {} ops in {} sectors",
        data_last.true_below,
        data_last.hidden,
        data_last.false_pairs,
        data_last.false_nodes,
        data_last.lost_ops,
        data_last.lost_sectors
    );
    let secs = churn_s as f64;
    let departures = short + medium + permanent;
    println!(
        "CHURN {label}: {secs:.0}s churn; offline on average {:.0}%; departures {departures} \
         (short {short}, medium {medium}, permanent {permanent}), burst {burst_n}; \
         unavailable {:.0} sector-s (some sector unreachable {:.0}% of the time, worst {worst_unavail} at once); \
         below R {:.0} sector-s; copied {copied} sectors ({:.1} per departure); \
         mean stored {:.0} (floor {}); lost {worst_lost}; \
         after all return: back at R {}, below R {below_end}, stored {stored_end}",
        100.0 * offline_ss / (secs * n as f64),
        unavail_ss,
        100.0 * any_unavail_s / secs,
        below_ss,
        copied as f64 / departures.max(1) as f64,
        stored_sum / samples.max(1) as f64,
        target * 512,
        back_at.map_or(format!("no, after {tail_s}s"), |t| format!("{t:.0}s")),
    );
}

/// Agents whose current arc has not reached its target, and every
/// agent's "cur -> tgt" sector ranges.
async fn mid_grow(
    nodes: &[&kitsune2_gossip::harness::K2GossipFunctionalTestHarness],
) -> (Vec<String>, Vec<(String, String)>) {
    let mut mid = Vec::new();
    let mut arcs = Vec::new();
    for node in nodes {
        for a in node.space.local_agent_store().get_all().await.unwrap() {
            let id = format!("{:?}", a.agent());
            let cur = sectors(a.get_cur_storage_arc());
            let tgt = sectors(a.get_tgt_storage_arc());
            if cur != tgt {
                mid.push(id.clone());
            }
            arcs.push((id, format!("{cur:?}->{tgt:?}")));
        }
    }
    (mid, arcs)
}

/// Count shrink- and grow-related events, for one agent or all.
fn tally(evs: &[(String, String)], agent: Option<&String>) -> String {
    const KINDS: [(&str, &str); 11] = [
        ("announcing shrink", "shrink-announce"),
        ("executed polite shrink", "shrink-done"),
        ("shrink intent cancelled", "shrink-cancel"),
        ("peer loss detected", "brake"),
        ("lowest racer waiting", "racer-wait"),
        ("growing target arc", "grow"),
        ("announcing grow", "grow-announce"),
        ("stood down", "grow-standdown"),
        ("expanding repair", "repair"),
        ("critical repair", "critical"),
        ("counting returned peers", "returned"),
    ];
    let mut out = Vec::new();
    for (pat, name) in KINDS {
        let c = evs
            .iter()
            .filter(|(a, m)| m.contains(pat) && agent.is_none_or(|x| a == x))
            .count();
        if c > 0 {
            out.push(format!("{name} {c}"));
        }
    }
    if out.is_empty() {
        "none".into()
    } else {
        out.join(", ")
    }
}

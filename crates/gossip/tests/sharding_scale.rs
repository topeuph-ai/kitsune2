//! Scale test: many nodes shard down from full arcs over real gossip on the
//! in-memory transport. The other functional tests use at most 16 nodes.
//!
//! Two questions, from the polite-shrink simulator:
//! - does the rule still settle, and stay at or above the target once it
//!   gets there, with 50+ nodes?
//! - does the kitsune2 default (V6 + `announce_alongside`) end up with a
//!   few agents holding most of the ring and most holding almost nothing?
//!   The simulator says the busiest 10% hold about 90% at 200 nodes. V7
//!   (`coordinated_growth`) should spread it out more.
//!
//! Ignored: run by hand.
//!   SCALE_NODES (default 50), SCALE_RULE = default | v7 (default "default"),
//!   SCALE_TARGET (default 3), SCALE_DEADLINE_S (default 900),
//!   SCALE_KILL_PCT (default 0: no die-off). With SCALE_KILL_PCT > 0, after
//!   settling: estimate over 10,000 random draws how often killing that
//!   share of nodes leaves a sector with no live holder (the simulator's
//!   loss measure), then kill one random set for real and watch recovery
//!   for SCALE_RECOVER_S (default 300) seconds. SCALE_KILL2_PCT (default
//!   0) adds a second wave: that share of the original nodes, killed from
//!   the survivors SCALE_KILL2_AFTER_S (default 30) seconds after the first.
//!   SCALE_KILL2_MODE=cluster kills around one region; SCALE_KILL2_PENDING
//!   fires wave 2 once that many shrinks are pending; SCALE_KILL2_UNDETECTED=1
//!   hides wave 2's deaths, for SCALE_KILL2_HIDE_S seconds (0 = to the end).
//!   SCALE_JOIN_BATCH (default 0: all at once) joins the nodes in batches of
//!   that size, SCALE_JOIN_GAP_S (default 30) seconds apart.
//!
//! Prints progress every 30 s and a summary line. Asserts nothing about
//! speed; fails only if a sector drops below the target after every sector
//! first reached it, with no peer deaths.
#![cfg(feature = "sharding")]

mod common;

use common::*;
use kitsune2_api::{AgentInfoSigned, DhtArc};
use kitsune2_dht::SECTOR_SIZE;
use kitsune2_gossip::harness::{
    K2GossipFunctionalTestFactory, set_sharding_ignore_unresponsive,
};
use kitsune2_gossip::{K2GossipConfig, K2ShardingConfig};
use kitsune2_test_utils::space::TEST_SPACE_ID;
use std::sync::Arc;
use std::time::Duration;

const SETTLE: Duration = Duration::from_secs(15);

fn env<T: std::str::FromStr>(key: &str, default: T) -> T {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn config(target: u32, v7: bool) -> K2ShardingConfig {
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
        expanding_repair: std::env::var("SCALE_REPAIR").is_ok_and(|v| v == "1"),
        repair_stagger: 2.0,
        share_floor: share_floor(),
        pinned: false,
        probe_sibling_holders: probe_holders(),
        probe_interval_ms: 1_000,
    }
}

/// How the ring is shared out: (share held by the busiest 10% of agents,
/// median sectors per agent, most sectors held by one agent).
fn concentration(agents: &[AgentView]) -> (f64, u32, u32) {
    let mut w: Vec<u32> = agents
        .iter()
        .map(|(_, _, r)| r.map_or(0, |(s, e)| e - s))
        .collect();
    w.sort_unstable_by(|a, b| b.cmp(a));
    let total: u32 = w.iter().sum();
    let top = w.len().div_ceil(10);
    let top_sum: u32 = w[..top].iter().sum();
    let median = w[w.len() / 2];
    (top_sum as f64 / total.max(1) as f64, median, w[0])
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "scale test, run by hand"]
async fn scale() {
    let _serial = SERIAL.lock().await;
    ledger_clear();
    let n: usize = env("SCALE_NODES", 50);
    let target: u32 = env("SCALE_TARGET", 3);
    let deadline_s: u64 = env("SCALE_DEADLINE_S", 900);
    // Settle anyway after this many SETTLE periods with no change, even if
    // some agent could still shrink (a share floor can hold agents there).
    let settle_mult: u32 = env("SCALE_SETTLE_MULT", 4u32);
    let rule = std::env::var("SCALE_RULE").unwrap_or("default".into());
    let v7 = rule == "v7";
    let events = events();
    events.lock().unwrap().clear();

    let t_setup = std::time::Instant::now();
    let factory = K2GossipFunctionalTestFactory::create(
        TEST_SPACE_ID,
        true,
        Some(K2GossipConfig {
            initiate_interval_ms: 250,
            min_initiate_interval_ms: 250,
            initial_initiate_interval_ms: 100,
            initiate_jitter_ms: 100,
            ..Default::default()
        }),
    )
    .await
    .with_sharding_config(config(target, v7));
    let mut harnesses = Vec::new();
    let mut infos: Vec<Arc<AgentInfoSigned>> = Vec::new();
    // SCALE_JOIN_BATCH > 0: nodes join in batches of that size,
    // SCALE_JOIN_GAP_S seconds apart, each joining a network that has
    // already started to shrink (0 = everyone joins at once, as before).
    let join_batch: usize = env("SCALE_JOIN_BATCH", 0usize);
    let join_gap: u64 = env("SCALE_JOIN_GAP_S", 30u64);
    let batch = if join_batch == 0 { n } else { join_batch };
    while harnesses.len() < n {
        if !harnesses.is_empty() {
            tokio::time::sleep(Duration::from_secs(join_gap)).await;
        }
        let first_new = harnesses.len();
        for _ in 0..batch.min(n - harnesses.len()) {
            let node = factory.new_instance().await;
            seed_ops(&node).await;
            infos.push(node.join_local_agent(DhtArc::FULL).await);
            harnesses.push(node);
        }
        // Everyone learns the newcomers; newcomers learn everyone's
        // current infos (arcs may have shrunk since they were signed).
        let mut known = infos.clone();
        if first_new > 0 {
            known.extend(
                harnesses[0].space.peer_store().get_all().await.unwrap(),
            );
        }
        for node in &harnesses {
            node.space.peer_store().insert(known.clone()).await.unwrap();
        }
        if join_batch > 0 {
            println!(
                "  join: {} of {n} nodes up at {:.0}s",
                harnesses.len(),
                t_setup.elapsed().as_secs_f64()
            );
        }
    }
    let nodes: Vec<_> = harnesses.iter().collect();
    println!(
        "{rule} N={n} R={target}: {n} nodes up in {:.1}s",
        t_setup.elapsed().as_secs_f64()
    );

    let start = tokio::time::Instant::now();
    let deadline = start + Duration::from_secs(deadline_s);
    let mut armed_at: Option<f64> = None;
    let mut dips = 0usize;
    let mut worst = u32::MAX;
    let mut last = Vec::new();
    let mut stable_since = start;
    let mut next_report = start + Duration::from_secs(30);
    // Each node's own lag estimate (as controller.rs lag_estimate computes
    // it), summed over one-second samples until the run settles.
    let mut lag_sum = vec![0.0f64; nodes.len()];
    let mut lag_n = 0usize;
    let mut next_lag = start;
    // Each node's arc width over time: (seconds, sectors) at every change.
    let mut track: Vec<Vec<(f64, u32)>> = vec![Vec::new(); nodes.len()];
    // Every grow decision: what the node saw, and true coverage of the
    // same range (without the grower) then and 5 s later.
    let glog = grow_log();
    glog.lock().unwrap().clear();
    let mut gi = 0usize;
    let mut grows_seen: Vec<GrowCheck> = Vec::new();
    let count = |what: &str| {
        events
            .lock()
            .unwrap()
            .iter()
            .filter(|(_, m)| m == what)
            .count()
    };
    let (settled, final_view) = loop {
        let now = agents(&nodes).await;
        let cov = coverage(&now);
        let min = *cov.iter().min().unwrap();
        {
            let secs = start.elapsed().as_secs_f64();
            let new: Vec<_> = glog.lock().unwrap()[gi..].to_vec();
            gi += new.len();
            for (agent, msg, f) in new {
                if !msg.starts_with("sharding: grow cause") {
                    continue;
                }
                let get = |k: &str| {
                    f.iter()
                        .find(|(n, _)| n == k)
                        .and_then(|(_, v)| v.parse::<u32>().ok())
                        .unwrap_or(0)
                };
                let (ws, we) = (get("ws"), get("we"));
                grows_seen.push(GrowCheck {
                    at: secs,
                    agent: agent.clone(),
                    anticipatory: msg.contains("announced vacates"),
                    range: (ws, we),
                    seen: get("seen"),
                    after_vacates: get("after_vacates"),
                    vacates: get("vacates"),
                    true_now: true_min(&now, &agent, (ws, we)),
                    true_later: None,
                });
            }
            for g in grows_seen.iter_mut() {
                if g.true_later.is_none() && secs - g.at >= 5.0 {
                    g.true_later = Some(true_min(&now, &g.agent, g.range));
                }
            }
        }
        match armed_at {
            Some(_) => {
                if min < target {
                    dips += 1;
                    worst = worst.min(min);
                }
            }
            None if min >= target => {
                armed_at = Some(start.elapsed().as_secs_f64())
            }
            None => {}
        }
        let t = tokio::time::Instant::now();
        if t >= next_lag {
            let secs = start.elapsed().as_secs_f64();
            for (i, node) in nodes.iter().enumerate() {
                lag_sum[i] += node_lag(node).await;
                for agent in
                    node.space.local_agent_store().get_all().await.unwrap()
                {
                    let w = sectors(agent.get_cur_storage_arc())
                        .map_or(0, |(s, e)| e - s);
                    if track[i].last().map(|x| x.1) != Some(w) {
                        track[i].push((secs, w));
                    }
                }
            }
            lag_n += 1;
            next_lag += Duration::from_secs(1);
        }
        if cov != last {
            last = cov.clone();
            stable_since = t;
        } else if count(EXECUTED) > 0
            && stable_since.elapsed() >= SETTLE
            // A pause between shrinks is not settling: at 100 nodes the
            // first few shrinks can be over 15 s apart. Settle once no node
            // could still shrink, or after a long quiet spell regardless.
            && (could_shrink(&now, target).is_empty()
                || stable_since.elapsed() >= SETTLE * settle_mult)
        {
            break (true, now);
        }
        if t >= next_report {
            let (top, med, max) = concentration(&now);
            println!(
                "  t={:>4.0}s min cov {min}, copies {}, executed {}, grows {}, \
                 top10% {:.0}%, median {med}, max {max}",
                start.elapsed().as_secs_f64(),
                cov.iter().sum::<u32>(),
                count(EXECUTED),
                count(GREW) + count(GROW_EXECUTED) + count(CRITICAL_REPAIR),
                100.0 * top
            );
            next_report += Duration::from_secs(30);
        }
        if t >= deadline {
            break (false, now);
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    };

    let cov = coverage(&final_view);
    let (top, med, max) = concentration(&final_view);
    let below = cov.iter().filter(|&&c| c < target).count();
    let at = cov.iter().filter(|&&c| c == target).count();
    let stuck = could_shrink(&final_view, target).len();
    println!(
        "RESULT {rule} N={n} R={target}: settled {settled} at {:.0}s \
         (all sectors reached R at {}), copies {} (floor {}), sectors at R \
         {at}/{}, below R {below}, dips after reaching R {dips} (worst {}), \
         still able to shrink {stuck}, top10% hold {:.0}%, median agent {med} \
         sectors, busiest {max}; announced {}, executed {}, stood down {}, \
         grows {}",
        (stable_since - start).as_secs_f64(),
        armed_at.map_or("never".into(), |a| format!("{a:.0}s")),
        cov.iter().sum::<u32>(),
        NUM_SECTORS * target,
        cov.len(),
        if dips > 0 {
            worst.to_string()
        } else {
            "-".into()
        },
        100.0 * top,
        count(ANNOUNCED),
        count(EXECUTED),
        count(STOOD_DOWN),
        count(GREW) + count(GROW_EXECUTED) + count(CRITICAL_REPAIR),
    );
    let lag: Vec<f64> =
        lag_sum.iter().map(|s| s / lag_n.max(1) as f64).collect();
    id_effect(&nodes, &rule, &lag).await;
    report_tracks(&rule, &track);
    report_nodes(&rule, batch, &lag, &track, &final_view, &events);
    report_grows(&rule, target, &grows_seen);
    assert_eq!(dips, 0, "coverage fell below the target with no deaths");
    drop(nodes);

    let kill_pct: u32 = env("SCALE_KILL_PCT", 0);
    if kill_pct > 0 {
        dieoff(&rule, target, kill_pct, &final_view, harnesses).await;
    }
}

/// Small deterministic-enough RNG from fresh random bytes (xorshift).
struct Rng(u64);
impl Rng {
    fn new() -> Self {
        let b = kitsune2_test_utils::random_bytes(8);
        Rng(u64::from_le_bytes(b[..8].try_into().unwrap()) | 1)
    }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// k distinct indices out of 0..n.
    fn pick(&mut self, n: usize, k: usize) -> Vec<usize> {
        let mut idx: Vec<usize> = (0..n).collect();
        for i in 0..k {
            let j = i + (self.next() as usize) % (n - i);
            idx.swap(i, j);
        }
        idx.truncate(k);
        idx
    }
}

/// Why is a sector still below R? For the first and the worst such
/// sector: true copies, and how each survivor sees it (copies counted from
/// its peer store, dead agents among them, dead agents it has marked
/// unresponsive). Plus every sharding event since the kill.
async fn stuck_report(
    live: &[&kitsune2_gossip::harness::K2GossipFunctionalTestHarness],
    dead_ids: &[String],
    cov: &[u32],
    target: u32,
    ev0: usize,
    gl0: usize,
) {
    let first = cov.iter().position(|&c| c < target).unwrap();
    let worst = (0..cov.len()).min_by_key(|&i| cov[i]).unwrap();
    for s in [first, worst] {
        let mut seen = Vec::new();
        let (mut dead_counted, mut dead_marked, mut dead_known) = (0, 0, 0);
        for node in live {
            let mut n = 0;
            for p in node.space.peer_store().get_all().await.unwrap() {
                if p.is_tombstone {
                    continue;
                }
                let covers = sectors(p.storage_arc)
                    .is_some_and(|(a, b)| a <= s as u32 && (s as u32) < b);
                let is_dead = dead_ids.contains(&format!("{:?}", p.agent));
                if is_dead {
                    dead_known += 1;
                    if let Some(url) = p.url.clone()
                        && let Ok(Some(_)) =
                            node.peer_meta_store.get_unresponsive(url).await
                    {
                        dead_marked += 1;
                    }
                }
                if covers {
                    n += 1;
                    if is_dead {
                        dead_counted += 1;
                    }
                }
            }
            seen.push(n);
        }
        // Who could grow into sector s (their sibling half contains it),
        // and does anyone mark the dead holders of s?
        let mut growers = 0;
        let mut growers_marked = 0;
        let mut dead_holders: Vec<(String, kitsune2_api::Url)> = Vec::new();
        for node in live {
            for p in node.space.peer_store().get_all().await.unwrap() {
                let id = format!("{:?}", p.agent);
                if dead_ids.contains(&id)
                    && sectors(p.storage_arc)
                        .is_some_and(|(a, b)| a <= s as u32 && (s as u32) < b)
                    && !dead_holders.iter().any(|(d, _)| *d == id)
                    && let Some(u) = p.url.clone()
                {
                    dead_holders.push((id, u));
                }
            }
        }
        let mut marked_by = vec![0usize; dead_holders.len()];
        for node in live {
            let mut sib = None;
            for a in node.space.local_agent_store().get_all().await.unwrap() {
                if let Some((a0, b0)) = sectors(a.get_cur_storage_arc()) {
                    let w = b0 - a0;
                    if w < NUM_SECTORS {
                        let s0 = a0 ^ w;
                        sib = Some((s0, s0 + w));
                    }
                }
            }
            let could_grow =
                sib.is_some_and(|(a, b)| a <= s as u32 && (s as u32) < b);
            if could_grow {
                growers += 1;
            }
            let mut all = true;
            for (j, (_, u)) in dead_holders.iter().enumerate() {
                let m = matches!(
                    node.peer_meta_store.get_unresponsive(u.clone()).await,
                    Ok(Some(_))
                );
                if m {
                    marked_by[j] += 1;
                } else {
                    all = false;
                }
            }
            if could_grow && all {
                growers_marked += 1;
            }
        }
        println!(
            "  STUCK sector {s}: survivors whose sibling half contains it {growers}              (of which marked every dead holder {growers_marked}); dead holders {},              each marked by how many of {} survivors: {marked_by:?}",
            dead_holders.len(),
            live.len()
        );
        let k = live.len() as f64;
        println!(
            "  STUCK sector {s}: true copies {}; survivors see {:.1} on average              (min {}, max {}), of which dead {:.1}; dead peers still in a              survivor's store {:.1}, marked unresponsive {:.1}",
            cov[s],
            seen.iter().sum::<u32>() as f64 / k,
            seen.iter().min().unwrap(),
            seen.iter().max().unwrap(),
            dead_counted as f64 / k,
            dead_known as f64 / k,
            dead_marked as f64 / k
        );
    }
    // Per node: anyone who could grow into the first short sector, or is
    // partway through a grow (current arc not yet at its target), with its
    // grow-related events since the kill.
    let s = first as u32;
    let glog = grow_log().lock().unwrap().clone();
    let kill_at = gl0.min(glog.len());
    for node in live {
        for a in node.space.local_agent_store().get_all().await.unwrap() {
            let id = format!("{:?}", a.agent());
            let cur = sectors(a.get_cur_storage_arc());
            let tgt = sectors(a.get_tgt_storage_arc());
            let sib = cur.and_then(|(a0, b0)| {
                let w = b0 - a0;
                (w < NUM_SECTORS).then(|| (a0 ^ w, (a0 ^ w) + w))
            });
            let could = sib.is_some_and(|(x, y)| x <= s && s < y);
            let mid = cur != tgt;
            if !could && !mid {
                continue;
            }
            let mine: Vec<_> = glog[kill_at..]
                .iter()
                .filter(|(ag, _, _)| *ag == id)
                .collect();
            println!(
                "  NODE {}: cur {cur:?} tgt {tgt:?} sibling {sib:?} could-grow-into-{s} {could} mid-grow {mid}; {} grow events since kill",
                &id[..id.len().min(14)],
                mine.len()
            );
            let (sync, rest): (Vec<_>, Vec<_>) = mine
                .iter()
                .copied()
                .partition(|(_, m, _)| m.starts_with("sharding: sync"));
            for (_, m, f) in rest.iter().rev().take(3).rev() {
                println!("      {m} {f:?}");
            }
            if mid {
                // Copy-freeze summary: rounds this node started, how far
                // they got, how many partners, and its last arc update.
                let field = |f: &Vec<(String, String)>, k: &str| {
                    f.iter()
                        .find(|(n, _)| n == k)
                        .map(|(_, v)| v.clone())
                        .unwrap_or_default()
                };
                let mut hist: std::collections::BTreeMap<String, usize> =
                    Default::default();
                let mut partners = std::collections::HashSet::new();
                for (_, m, f) in &sync {
                    let key = match m.as_str() {
                        "sharding: sync initiate" => {
                            partners.insert(field(f, "peer"));
                            format!(
                                "initiate {}",
                                if field(f, "started").starts_with("Ok(true") {
                                    "ok"
                                } else {
                                    "not started"
                                }
                            )
                        }
                        "sharding: sync round step" => format!(
                            "step {}",
                            field(f, "step").trim_matches('"')
                        ),
                        other => other
                            .trim_start_matches("sharding: sync ")
                            .to_string(),
                    };
                    *hist.entry(key).or_default() += 1;
                }
                println!(
                    "      SYNC since kill: {hist:?}; distinct partners {}",
                    partners.len()
                );
                if let Some((_, _, f)) = sync
                    .iter()
                    .rev()
                    .find(|(_, m, _)| m == "sharding: sync arc update attempt")
                {
                    println!("      SYNC last arc update: {f:?}");
                }
            }
        }
    }
    let ev = events().lock().unwrap()[ev0..].to_vec();
    let mut hist: std::collections::BTreeMap<String, usize> =
        Default::default();
    for (_, m) in ev {
        *hist.entry(m).or_default() += 1;
    }
    println!("  STUCK events since kill: {hist:?}");
}

/// Sectors left with no holder when the agents at `dead` are gone.
fn orphaned(view: &[AgentView], dead: &[usize]) -> usize {
    let mut cov = vec![0u32; NUM_SECTORS as usize];
    for (i, (_, _, r)) in view.iter().enumerate() {
        if dead.contains(&i) {
            continue;
        }
        if let Some((s, e)) = r {
            for c in &mut cov[*s as usize..*e as usize] {
                *c += 1;
            }
        }
    }
    cov.iter().filter(|&&c| c == 0).count()
}

/// SCALE_KILL_MODE=cluster: the burst the simulator's exploiter league
/// found (polite-shrink `results/league.md`). Pick a random sector; kill
/// the nodes whose arcs cover it first, then those whose arcs lie nearest
/// it, but never a node whose death would leave some sector with no holder
/// (the league's shield). May kill fewer than `k` if the shield refuses.
fn pick_cluster(view: &[AgentView], k: usize, rng: &mut Rng) -> Vec<usize> {
    let ns = NUM_SECTORS;
    let x = (rng.next() % ns as u64) as u32;
    let dist = |r: &Option<(u32, u32)>| -> u32 {
        match r {
            None => u32::MAX,
            Some((s, e)) if *s <= x && x < *e => 0,
            Some((s, e)) => ((x + ns - (e - 1)) % ns).min((s + ns - x) % ns),
        }
    };
    let mut order: Vec<usize> = (0..view.len()).collect();
    order.sort_by_key(|&i| dist(&view[i].2));
    let mut cov = vec![0u32; ns as usize];
    for (_, _, r) in view {
        if let Some((s, e)) = r {
            for c in &mut cov[*s as usize..*e as usize] {
                *c += 1;
            }
        }
    }
    let mut dead = Vec::new();
    let mut refused = 0;
    for i in order {
        if dead.len() >= k {
            break;
        }
        if let Some((s, e)) = view[i].2 {
            let span = &mut cov[s as usize..e as usize];
            if span.iter().any(|&c| c <= 1) {
                refused += 1;
                continue;
            }
            for c in span {
                *c -= 1;
            }
        }
        dead.push(i);
    }
    let holders = view
        .iter()
        .filter(|(_, _, r)| r.is_some_and(|(s, e)| s <= x && x < e))
        .count();
    println!(
        "CLUSTER: centre sector {x} ({holders} holders); killing {} of {k} \
         asked, {refused} refused by the shield",
        dead.len()
    );
    dead
}

/// Ops held by any node just before the kill, by sector: (start-up data,
/// data published after the network settled).
type DiskRef = (Vec<Vec<kitsune2_api::OpId>>, Vec<Vec<kitsune2_api::OpId>>);

async fn disk_reference(
    nodes: &[kitsune2_gossip::harness::K2GossipFunctionalTestHarness],
    t_pub: kitsune2_api::Timestamp,
) -> DiskRef {
    use std::collections::HashSet;
    let mut old = vec![HashSet::new(); NUM_SECTORS as usize];
    let mut new = vec![HashSet::new(); NUM_SECTORS as usize];
    for node in nodes {
        let store = node.op_store.read().await;
        for r in store.op_list.values() {
            let sec = (r.op_id.loc() / SECTOR_SIZE) as usize;
            if r.created_at >= t_pub {
                new[sec].insert(r.op_id.clone());
            } else {
                old[sec].insert(r.op_id.clone());
            }
        }
    }
    let f = |v: Vec<HashSet<kitsune2_api::OpId>>| {
        v.into_iter().map(|h| h.into_iter().collect()).collect()
    };
    (f(old), f(new))
}

/// Claimed copies against copies on disk. A disk copy of a sector is a
/// survivor whose store holds every reference op in that sector, whether
/// or not it still claims the sector. Kitsune2 and Holochain never erase
/// on shrink, so a sector nobody claims may still be on someone's disk:
/// recoverable, but invisible to gossip.
async fn disk_report(
    rule: &str,
    n: usize,
    target: u32,
    when: &str,
    live: &[&kitsune2_gossip::harness::K2GossipFunctionalTestHarness],
    disk_ref: &DiskRef,
    cov: &[u32],
) {
    use std::collections::HashSet;
    let mut held: Vec<HashSet<kitsune2_api::OpId>> = Vec::new();
    for node in live {
        let store = node.op_store.read().await;
        held.push(store.op_list.keys().cloned().collect());
    }
    for (label, by_sector) in [("start-up", &disk_ref.0), ("new", &disk_ref.1)]
    {
        let (mut with_data, mut unclaimed, mut recoverable, mut gone) =
            (0usize, 0usize, 0usize, 0usize);
        let (mut below_claim, mut below_disk) = (0usize, 0usize);
        // Sectors with no survivor holding their data, claimed or not: a
        // sector re-claimed after the kill can still have lost its data.
        let mut no_disk = 0usize;
        let (mut sum_claim, mut sum_disk, mut min_disk) =
            (0u64, 0u64, u32::MAX);
        for (sec, ops) in by_sector.iter().enumerate() {
            if ops.is_empty() {
                continue;
            }
            with_data += 1;
            let disk = held
                .iter()
                .filter(|h| ops.iter().all(|op| h.contains(op)))
                .count() as u32;
            let claim = cov[sec];
            sum_claim += claim as u64;
            sum_disk += disk as u64;
            min_disk = min_disk.min(disk);
            below_claim += (claim < target) as usize;
            below_disk += (disk < target) as usize;
            no_disk += (disk == 0) as usize;
            if claim == 0 {
                unclaimed += 1;
                if disk > 0 {
                    recoverable += 1;
                } else {
                    gone += 1;
                }
            }
        }
        let d = with_data.max(1) as f64;
        println!(
            "DISK {rule} N={n} R={target} {when}, {label} data: {with_data} sectors \
             hold some; mean copies claimed {:.1}, on disk {:.1} (fewest on disk \
             {}); below R claimed {below_claim}, on disk {below_disk}; nobody \
             claims {unclaimed}, of which on a survivor's disk {recoverable}, \
             on no disk {gone}; on no survivor's disk at all (claimed or \
             not) {no_disk}",
            sum_claim as f64 / d,
            sum_disk as f64 / d,
            if with_data == 0 { 0 } else { min_disk }
        );
    }
}

async fn dieoff(
    rule: &str,
    target: u32,
    kill_pct: u32,
    settled: &[AgentView],
    harnesses: Vec<kitsune2_gossip::harness::K2GossipFunctionalTestHarness>,
) {
    let n = harnesses.len();
    let k = (n * kill_pct as usize).div_ceil(100);
    let mut rng = Rng::new();
    // (1) The simulator's measure, on the settled layout. `settled` is in
    // node order (one agent per node), as `agents()` builds it.
    let draws = 10_000;
    let mut lossy = 0;
    let mut orphan_sum = 0;
    for _ in 0..draws {
        let o = orphaned(settled, &rng.pick(n, k));
        if o > 0 {
            lossy += 1;
            orphan_sum += o;
        }
    }
    let stored: u32 = settled
        .iter()
        .map(|(_, _, r)| r.map_or(0, |(s, e)| e - s))
        .sum();
    println!(
        "DIEOFF {rule} N={n} R={target}: killing {k} of {n} at random leaves \
         a sector with no holder in {:.1}% of {draws} draws (mean {:.1} \
         sectors when it does); stored {stored}",
        100.0 * lossy as f64 / draws as f64,
        if lossy > 0 {
            orphan_sum as f64 / lossy as f64
        } else {
            0.0
        }
    );

    // New data first, as apps would publish it: one op at each node, in
    // its own arc, then time to spread to the other holders before the
    // kill (SCALE_PUBLISH=0 turns it off).
    let t_pub = kitsune2_api::Timestamp::now();
    if env("SCALE_PUBLISH", 1u32) == 1 {
        let mut published = 0;
        for h in &harnesses {
            published += publish_new_op(h).await as u32;
        }
        tokio::time::sleep(DATA_GRACE + Duration::from_secs(5)).await;
        println!(
            "DATA {rule} N={n} R={target}: published {published} new ops, waited {}s before the kill",
            DATA_GRACE.as_secs() + 5
        );
    }

    // Reference data for the disk count: every op any node holds now.
    let disk_ref = disk_reference(&harnesses, t_pub).await;

    // (2) One real die-off: drop k random nodes, watch the survivors.
    let dead = if std::env::var("SCALE_KILL_MODE").is_ok_and(|v| v == "cluster")
    {
        pick_cluster(settled, k, &mut rng)
    } else {
        rng.pick(n, k)
    };
    let lost_now = orphaned(settled, &dead);
    let mut survivors: Vec<_> = harnesses
        .into_iter()
        .enumerate()
        .filter_map(|(i, h)| (!dead.contains(&i)).then_some(h))
        .collect();
    let mut dead_ids: Vec<String> =
        dead.iter().map(|&i| settled[i].0.clone()).collect();
    {
        let live: Vec<_> = survivors.iter().collect();
        let cov = coverage(&agents(&live).await);
        disk_report(rule, n, target, "at the kill", &live, &disk_ref, &cov)
            .await;
    }
    let ev0 = events().lock().unwrap().len();
    let gl0 = grow_log().lock().unwrap().len();
    let start = tokio::time::Instant::now();
    let recover_s: u64 = env("SCALE_RECOVER_S", 300);
    // Optional second wave: SCALE_KILL2_PCT of the ORIGINAL node count,
    // SCALE_KILL2_AFTER_S seconds after the first (default 30).
    let kill2_pct: u32 = env("SCALE_KILL2_PCT", 0);
    let kill2_after: u64 = env("SCALE_KILL2_AFTER_S", 30);
    let k2 = (n * kill2_pct as usize).div_ceil(100);
    // The attack the simulator's exploiters found: wave 2 clustered in one
    // region (SCALE_KILL2_MODE=cluster), never detected
    // (SCALE_KILL2_UNDETECTED=1, only require_recent_contact stops shrinks
    // counting the dead), and fired as soon as at least
    // SCALE_KILL2_PENDING shrinks are part-way through their wait (0 = fire
    // at SCALE_KILL2_AFTER_S as before; that time is also the fallback).
    let kill2_cluster =
        std::env::var("SCALE_KILL2_MODE").is_ok_and(|v| v == "cluster");
    let kill2_undetected = env("SCALE_KILL2_UNDETECTED", 0u32) == 1;
    let kill2_pending: usize = env("SCALE_KILL2_PENDING", 0usize);
    // How long wave 2's deaths stay hidden (0 = until the end of the run).
    let kill2_hide_s: u64 = env("SCALE_KILL2_HIDE_S", 0u64);
    let mut hidden_now = false;
    let mut pending: std::collections::HashSet<String> = Default::default();
    let mut ev_cursor = ev0;
    let mut worst_pending = 0usize;
    let mut worst_zero2 = 0usize;
    let mut wave2_at: Option<tokio::time::Instant> = None;
    let mut wave2_line = String::new();
    let mut back_at: Option<f64> = None;
    let mut back2_at: Option<f64> = None;
    let mut worst_zero = 0usize;
    // Storage after the kill: the most copies at once, and when.
    let mut peak_copies = 0u32;
    let mut peak_at = 0f64;
    let mut last_report = start;
    let (mut data_hidden_ss, mut data_true_below_ss, mut data_claimed_below_ss) =
        (0f64, 0f64, 0f64);
    let (mut lost_ops_worst, mut lost_secs_worst) = (0usize, 0usize);
    let (mut data_worst, mut data_worst_pairs, mut data_worst_nodes) =
        (0usize, 0usize, 0usize);
    loop {
        {
            let ev = events();
            let log = ev.lock().unwrap();
            for (agent, m) in log.iter().skip(ev_cursor) {
                match m.as_str() {
                    ANNOUNCED => {
                        pending.insert(agent.clone());
                    }
                    EXECUTED | STOOD_DOWN => {
                        pending.remove(agent);
                    }
                    _ => {}
                }
            }
            ev_cursor = log.len();
        }
        worst_pending = worst_pending.max(pending.len());
        if k2 > 0
            && wave2_at.is_none()
            && ((kill2_pending > 0 && pending.len() >= kill2_pending)
                || start.elapsed() >= Duration::from_secs(kill2_after))
        {
            let pending_at_wave2 = pending.len();
            // The second wave, on the layout the first wave's repair has
            // reached by now: the loss chance over 10,000 random draws of
            // k2 survivors, then one real kill of k2 survivors.
            let live: Vec<_> = survivors.iter().collect();
            let view = agents(&live).await;
            let cov = coverage(&view);
            let below = cov.iter().filter(|&&c| c < target).count();
            let m = survivors.len();
            let (mut lossy, mut orphan_sum) = (0usize, 0usize);
            for _ in 0..draws {
                let o = orphaned(&view, &rng.pick(m, k2));
                if o > 0 {
                    lossy += 1;
                    orphan_sum += o;
                }
            }
            let dead2 = if kill2_cluster {
                pick_cluster(&view, k2, &mut rng)
            } else {
                rng.pick(m, k2)
            };
            if kill2_undetected {
                set_sharding_ignore_unresponsive(true);
                hidden_now = true;
            }
            let lost2 = orphaned(&view, &dead2);
            dead_ids.extend(dead2.iter().map(|&i| view[i].0.clone()));
            survivors = survivors
                .into_iter()
                .enumerate()
                .filter_map(|(i, h)| (!dead2.contains(&i)).then_some(h))
                .collect();
            wave2_line = format!(
                "wave 2 at {w2t:.0}s ({w2n} of {k2} killed, {w2mode}{w2und}, {pending_at_wave2} shrinks pending): below R {below} before it; killing {k2} of {m}                  survivors leaves a sector with no holder in {:.1}% of {draws} draws                  (mean {:.1} when it does); real kill: no holder {lost2}",
                100.0 * lossy as f64 / draws as f64,
                if lossy > 0 {
                    orphan_sum as f64 / lossy as f64
                } else {
                    0.0
                },
                w2t = start.elapsed().as_secs_f64(),
                w2n = dead2.len(),
                w2mode = if kill2_cluster { "clustered" } else { "random" },
                w2und = if kill2_undetected { ", undetected" } else { "" }
            );
            println!("DIEOFF {rule} N={n} R={target}: {wave2_line}");
            wave2_at = Some(tokio::time::Instant::now());
        }
        let live: Vec<_> = survivors.iter().collect();
        let view = agents(&live).await;
        let cov = coverage(&view);
        let zero = cov.iter().filter(|&&c| c == 0).count();
        let below = cov.iter().filter(|&&c| c < target).count();
        worst_zero = worst_zero.max(zero);
        if wave2_at.is_some() {
            worst_zero2 = worst_zero2.max(zero);
        }
        let copies_now: u32 = cov.iter().sum();
        if copies_now > peak_copies {
            peak_copies = copies_now;
            peak_at = start.elapsed().as_secs_f64();
        }
        // Claimed copies against copies that hold the data.
        let flags = vec![true; live.len()];
        let dc = data_check(&live, &flags, &flags, target).await;
        data_hidden_ss += dc.hidden as f64 * 0.5;
        data_true_below_ss += dc.true_below as f64 * 0.5;
        data_claimed_below_ss += dc.claimed_below as f64 * 0.5;
        data_worst = data_worst.max(dc.hidden);
        data_worst_pairs = data_worst_pairs.max(dc.false_pairs);
        data_worst_nodes = data_worst_nodes.max(dc.false_nodes);
        lost_ops_worst = lost_ops_worst.max(dc.lost_ops);
        lost_secs_worst = lost_secs_worst.max(dc.lost_sectors);
        if hidden_now
            && kill2_hide_s > 0
            && wave2_at.is_some_and(|w| w.elapsed().as_secs() >= kill2_hide_s)
        {
            set_sharding_ignore_unresponsive(false);
            hidden_now = false;
            println!(
                "  deaths revealed {kill2_hide_s}s after wave 2: below R {below}, no holder {zero}"
            );
        }
        if below == 0 {
            match wave2_at {
                None if back_at.is_none() => {
                    back_at = Some(start.elapsed().as_secs_f64())
                }
                Some(w) if back2_at.is_none() => {
                    back2_at = Some(w.elapsed().as_secs_f64())
                }
                _ => {}
            }
        }
        if last_report.elapsed() >= Duration::from_secs(30) {
            println!(
                "  after kill t={:>4.0}s: below R {below}, no holder {zero}, copies {}",
                start.elapsed().as_secs_f64(),
                cov.iter().sum::<u32>()
            );
            if below > 0 {
                stuck_report(&live, &dead_ids, &cov, target, ev0, gl0).await;
            }
            last_report = tokio::time::Instant::now();
        }
        let wave2_pending = k2 > 0 && wave2_at.is_none();
        let healed = if k2 > 0 {
            back2_at.is_some()
        } else {
            back_at.is_some()
        };
        if (!wave2_pending && healed)
            || start.elapsed() >= Duration::from_secs(recover_s)
        {
            // Optional: keep watching storage for SCALE_WATCH_S (default
            // 0) s after the heal, so a growth stampede that peaks after
            // the count first reaches R is still seen.
            let watch_s: u64 = env("SCALE_WATCH_S", 0);
            let watch = tokio::time::Instant::now();
            let mut copies_end: u32 = cov.iter().sum();
            while watch.elapsed() < Duration::from_secs(watch_s) {
                tokio::time::sleep(Duration::from_millis(500)).await;
                let v = agents(&live).await;
                copies_end = coverage(&v).iter().sum();
                if copies_end > peak_copies {
                    peak_copies = copies_end;
                    peak_at = start.elapsed().as_secs_f64();
                }
            }
            {
                let v = agents(&live).await;
                disk_report(
                    rule,
                    n,
                    target,
                    "at the end",
                    &live,
                    &disk_ref,
                    &coverage(&v),
                )
                .await;
            }
            println!(
                "PEAK {rule} N={n} R={target}: after the kill, most copies at once {peak_copies} at {peak_at:.0}s;                  copies {watch_s}s after the heal {copies_end}"
            );
            // The check above, then SCALE_FOLLOW_S (default 30) s more:
            // does real holding catch up with what is claimed?
            let follow_s: u64 = env("SCALE_FOLLOW_S", 30);
            let flags = vec![true; live.len()];
            let at_end = data_check(&live, &flags, &flags, target).await;
            let follow = tokio::time::Instant::now();
            let mut true_back: Option<f64> =
                (at_end.true_below == 0).then_some(0.0);
            let mut follow_report = follow;
            while true_back.is_none()
                && follow.elapsed() < Duration::from_secs(follow_s)
            {
                tokio::time::sleep(Duration::from_millis(500)).await;
                let dc = data_check(&live, &flags, &flags, target).await;
                if dc.true_below == 0 {
                    true_back = Some(follow.elapsed().as_secs_f64());
                } else if follow_report.elapsed() >= Duration::from_secs(30) {
                    println!(
                        "FOLLOW {rule} +{:.0}s: truly below R {}, hidden {}, false pairs {} on {} nodes",
                        follow.elapsed().as_secs_f64(),
                        dc.true_below,
                        dc.hidden,
                        dc.false_pairs,
                        dc.false_nodes
                    );
                    follow_report = tokio::time::Instant::now();
                }
            }
            println!(
                "DATA {rule} N={n} R={target}: after the kill, sectors counted at R but truly below it: worst {data_worst} at once, {data_hidden_ss:.0} sector-s;                  truly below R {data_true_below_ss:.0} sector-s against {data_claimed_below_ss:.0} counted;                  claims without the data: worst {data_worst_pairs} (node, sector) pairs on {data_worst_nodes} nodes;                  when counted healed: truly below R {}, hidden {}, false pairs {} on {} nodes; truly at R {};                  written data gone from every survivor: worst {lost_ops_worst} ops in {lost_secs_worst} sectors, at the end {} ops in {} sectors",
                at_end.true_below,
                at_end.hidden,
                at_end.false_pairs,
                at_end.false_nodes,
                true_back.map_or(
                    format!("not within {follow_s} s more"),
                    |t| {
                        format!(
                            "{t:.1}s later ({:.0}s after the kill)",
                            start.elapsed().as_secs_f64()
                                - follow.elapsed().as_secs_f64()
                                + t
                        )
                    }
                ),
                at_end.lost_ops,
                at_end.lost_sectors
            );
            let (top, med, max) = concentration(&view);
            println!(
                "DIEOFF {rule} N={n} R={target}: real kill of {k}: sectors with no                  holder at the kill {lost_now}, worst afterwards {worst_zero};                  back at R everywhere: {}; copies {}, below R {below}, top10% {:.0}%,                  median {med}, busiest {max}",
                back_at.map_or(
                    if wave2_at.is_some() {
                        "not before wave 2".to_string()
                    } else {
                        format!("no, after {recover_s}s")
                    },
                    |t| format!("{t:.0}s")
                ),
                cov.iter().sum::<u32>(),
                100.0 * top
            );
            if k2 > 0 {
                set_sharding_ignore_unresponsive(false);
                println!(
                    "ATTACK {rule} N={n} R={target}: most shrinks pending at once {worst_pending};                      after wave 2, worst sectors with no live holder {worst_zero2};                      written data gone from every survivor at the end: {} ops in {} sectors",
                    at_end.lost_ops, at_end.lost_sectors
                );
                println!(
                    "DIEOFF2 {rule} N={n} R={target}: {wave2_line}; back at R after wave 2: {}",
                    back2_at.map_or(
                        format!("no, by {recover_s}s after wave 1"),
                        |t| format!("{t:.0}s")
                    )
                );
            }
            break;
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
}

#[derive(Clone)]
struct GrowCheck {
    at: f64,
    agent: String,
    anticipatory: bool,
    range: (u32, u32),
    seen: u32,
    after_vacates: u32,
    vacates: u32,
    true_now: u32,
    true_later: Option<u32>,
}

/// Fewest copies over `range` among every agent except `skip`.
fn true_min(view: &[AgentView], skip: &str, range: (u32, u32)) -> u32 {
    let mut cov = vec![0u32; NUM_SECTORS as usize];
    for (id, _, r) in view {
        if id == skip {
            continue;
        }
        if let Some((s, e)) = r {
            for c in &mut cov[*s as usize..*e as usize] {
                *c += 1;
            }
        }
    }
    cov[range.0 as usize..range.1 as usize]
        .iter()
        .copied()
        .min()
        .unwrap_or(0)
}

/// Were the grows needed? For each grow cause: how many, and how many
/// found the range truly short (below R without the grower) at the time
/// and 5 s later.
fn report_grows(rule: &str, r: u32, g: &[GrowCheck]) {
    for (label, ant) in [
        ("declared short", false),
        ("short only after announced vacates", true),
    ] {
        let c: Vec<_> = g.iter().filter(|x| x.anticipatory == ant).collect();
        if c.is_empty() {
            println!("GROWS {rule}: {label}: 0");
            continue;
        }
        let n = c.len() as f64;
        let mean = |f: &dyn Fn(&GrowCheck) -> u32| {
            c.iter().map(|x| f(x) as f64).sum::<f64>() / n
        };
        println!(
            "GROWS {rule}: {label}: {} grows; truly short then {}, 5 s later {}              (of {} checked); mean copies seen {:.1}, after vacates {:.1},              vacates {:.1}, true then {:.1}",
            c.len(),
            c.iter().filter(|x| x.true_now < r).count(),
            c.iter()
                .filter(|x| x.true_later.is_some_and(|t| t < r))
                .count(),
            c.iter().filter(|x| x.true_later.is_some()).count(),
            mean(&|x| x.seen),
            mean(&|x| x.after_vacates),
            mean(&|x| x.vacates),
            mean(&|x| x.true_now),
        );
    }
    for x in g.iter().take(12) {
        println!(
            "GROWS {rule}: t={:.0}s range {:?} ({} sectors) seen {} after vacates {}              ({} vacates) true then {} later {:?}",
            x.at,
            x.range,
            x.range.1 - x.range.0,
            x.seen,
            x.after_vacates,
            x.vacates,
            x.true_now,
            x.true_later
        );
    }
}

/// Did the biggest nodes never shrink, or shrink and grow back? Prints
/// every node that ends at 256+ sectors with its full width history, and
/// counts, over all nodes, how many ever grew after shrinking.
fn report_tracks(rule: &str, track: &[Vec<(f64, u32)>]) {
    // A grow is a widening from a non-empty arc (joining, 0 -> full, is not).
    let regrew = |t: &Vec<(f64, u32)>| {
        t.windows(2).any(|w| w[0].1 > 0 && w[1].1 > w[0].1)
    };
    let full = NUM_SECTORS;
    let never_left = track
        .iter()
        .filter(|t| !t.is_empty() && t.iter().all(|x| x.1 == full))
        .count();
    println!(
        "TRACK {rule}: nodes that never left the full ring {never_left};          nodes that grew at some point {}",
        track.iter().filter(|t| regrew(t)).count()
    );
    for (i, t) in track.iter().enumerate() {
        if t.last().is_some_and(|x| x.1 >= full / 2) {
            println!(
                "TRACK {rule}: node {i} ends at {}; history {:?}",
                t.last().unwrap().1,
                t.iter()
                    .map(|(s, w)| format!("{s:.0}s:{w}"))
                    .collect::<Vec<_>>()
            );
        }
    }
}

/// One line per node, to see which nodes end up holding the most: its
/// join batch, mean lag estimate, how often and when it shrank, its final
/// width, and how many shrink intents it announced and saw cancelled.
fn report_nodes(
    rule: &str,
    batch: usize,
    lag: &[f64],
    track: &[Vec<(f64, u32)>],
    view: &[AgentView],
    events: &Events,
) {
    let ev = events.lock().unwrap();
    let n_ev = |id: &str, what: &str| {
        ev.iter().filter(|(a, m)| a == id && m == what).count()
    };
    let mut rows: Vec<_> = (0..track.len()).collect();
    rows.sort_by_key(|&i| {
        std::cmp::Reverse(track[i].last().map_or(0, |x| x.1))
    });
    for i in rows {
        let t = &track[i];
        let shrinks: Vec<&(f64, u32)> = t
            .windows(2)
            .filter(|w| w[1].1 < w[0].1)
            .map(|w| &w[1])
            .collect();
        let id = view.get(i).map_or("", |v| v.0.as_str());
        println!(
            "NODE {rule}: node {i:3} batch {:2} lag {:.2}s final {:3} \
             shrinks {:2} first {} last {} announced {:2} stood down {:2}",
            i / batch.max(1),
            lag.get(i).copied().unwrap_or(0.0),
            t.last().map_or(0, |x| x.1),
            shrinks.len(),
            shrinks
                .first()
                .map_or("-".into(), |x| format!("{:.0}s", x.0)),
            shrinks
                .last()
                .map_or("-".into(), |x| format!("{:.0}s", x.0)),
            n_ev(id, ANNOUNCED),
            n_ev(id, STOOD_DOWN),
        );
    }
}

/// One node's lag estimate in seconds, as controller.rs `lag_estimate`
/// computes it: the 90th percentile of time since the last completed
/// gossip round with each peer, clamped to the test's 0.25-2 s.
async fn node_lag(
    node: &kitsune2_gossip::harness::K2GossipFunctionalTestHarness,
) -> f64 {
    let now = kitsune2_api::Timestamp::now();
    let mut st = Vec::new();
    for peer in node.space.peer_store().get_all().await.unwrap() {
        if peer.is_tombstone {
            continue;
        }
        let Some(url) = peer.url.clone() else {
            continue;
        };
        if let Ok(Some(ts)) =
            node.peer_meta_store.last_gossip_timestamp(url).await
        {
            st.push((now.as_micros() - ts.as_micros()) as f64 / 1e6);
        }
    }
    if st.is_empty() {
        return 2.0;
    }
    st.sort_by(|a, b| a.partial_cmp(b).unwrap());
    st[((st.len() * 9) / 10).min(st.len() - 1)].clamp(0.25, 2.0)
}

/// Ranks 0..n with ties averaged (for Spearman).
fn ranks(v: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[a].partial_cmp(&v[b]).unwrap());
    let mut r = vec![0.0; v.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && v[idx[j + 1]] == v[idx[i]] {
            j += 1;
        }
        for k in i..=j {
            r[idx[k]] = (i + j) as f64 / 2.0;
        }
        i = j + 1;
    }
    r
}

fn spearman(x: &[f64], y: &[f64]) -> f64 {
    let (rx, ry) = (ranks(x), ranks(y));
    let n = rx.len() as f64;
    let (mx, my) = (rx.iter().sum::<f64>() / n, ry.iter().sum::<f64>() / n);
    let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
    for (a, b) in rx.iter().zip(&ry) {
        sxy += (a - mx) * (b - my);
        sxx += (a - mx) * (a - mx);
        syy += (b - my) * (b - my);
    }
    if sxx == 0.0 || syy == 0.0 {
        0.0
    } else {
        sxy / (sxx * syy).sqrt()
    }
}

/// Does final arc size follow the agent id? Shrink races are broken by
/// id (controller.rs `lower_racer`: the lower id goes first), and the
/// polite-shrink simulator found that this leaves the HIGH ids big
/// (results/pileup_log.md). Prints the rank correlation of final sectors
/// with the id's place in that order, and each agent's size in id order.
async fn id_effect(
    nodes: &[&kitsune2_gossip::harness::K2GossipFunctionalTestHarness],
    rule: &str,
    lag: &[f64],
) {
    let mut v = Vec::new();
    for node in nodes {
        for agent in node.space.local_agent_store().get_all().await.unwrap() {
            let w =
                sectors(agent.get_cur_storage_arc()).map_or(0, |(s, e)| e - s);
            v.push((agent.agent().clone(), agent.agent().loc(), w));
        }
    }
    let w: Vec<f64> = v.iter().map(|x| x.2 as f64).collect();
    let (lo, hi) = lag
        .iter()
        .fold((f64::MAX, 0.0f64), |(a, b), &x| (a.min(x), b.max(x)));
    let mut by: Vec<(f64, u32)> =
        lag.iter().copied().zip(v.iter().map(|x| x.2)).collect();
    by.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    println!(
        "LAG {rule}: final sectors vs the node's mean lag estimate rho {:+.2}          (lag {lo:.2}-{hi:.2} s); (lag s, sectors) slowest last: {:?}",
        spearman(lag, &w),
        by.iter()
            .map(|(l, s)| (format!("{l:.2}"), *s))
            .collect::<Vec<_>>()
    );
    v.sort_by(|a, b| a.0.cmp(&b.0));
    let order: Vec<f64> = (0..v.len()).map(|i| i as f64).collect();
    let loc: Vec<f64> = v.iter().map(|x| x.1 as f64).collect();
    let size: Vec<f64> = v.iter().map(|x| x.2 as f64).collect();
    println!(
        "IDS {rule}: final sectors vs place in the id order (lowest first)          rho {:+.2}; vs ring location rho {:+.2}; sizes in id order: {:?}",
        spearman(&order, &size),
        spearman(&loc, &size),
        v.iter().map(|x| x.2).collect::<Vec<_>>()
    );
}

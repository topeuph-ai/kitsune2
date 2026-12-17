//! Helpers shared by the sharding functional tests.
#![allow(dead_code)]

use kitsune2_api::{DhtArc, Timestamp};
use kitsune2_core::factories::MemoryOp;
use kitsune2_dht::SECTOR_SIZE;
use kitsune2_gossip::harness::{K2GossipFunctionalTestHarness, MemoryOpRecord};
use kitsune2_test_utils::random_bytes;
use std::sync::{Arc, Mutex, OnceLock};
use tracing_subscriber::Layer;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

pub const NUM_SECTORS: u32 = u32::MAX / SECTOR_SIZE + 1;

pub const ANNOUNCED: &str = "sharding: announcing shrink intent";
pub const WAITED: &str = "sharding: lowest racer waiting at re-check";
pub const EXECUTED: &str = "sharding: executed polite shrink";
pub const STOOD_DOWN: &str = "sharding: shrink intent cancelled at re-check";
pub const GREW: &str = "sharding: growing target arc";
pub const GREW_SHORT: &str = "sharding: grow cause: sibling half short";
pub const GREW_INTENTS: &str = "sharding: grow cause: announced vacates only";
pub const WITHDRAWAL_APPLIED: &str =
    "sharding: applied a withdrawal from its sender";
pub const SENDER_MISMATCH: &str =
    "sharding: intents not from their agent's declared URL";

/// Whether the functional tests run with `require_recent_contact`: on
/// unless `SHARDING_RECENT_CONTACT=0`, so the whole suite can be compared
/// with and without it.
pub fn recent_contact() -> bool {
    std::env::var("SHARDING_RECENT_CONTACT").map_or(true, |v| v != "0")
}

/// Whether the functional tests run with V7's coordinated growth: off
/// unless `SHARDING_COORDINATED_GROWTH=1`, so the whole suite can be run
/// both ways.
pub fn coordinated_growth() -> bool {
    std::env::var("SHARDING_COORDINATED_GROWTH").is_ok_and(|v| v == "1")
}

/// Whether the functional tests run with real-only growth (announced
/// vacates not counted as gone when growing): off unless
/// `SHARDING_REAL_ONLY=1`, so the whole suite can be run both ways.
pub fn real_only_growth() -> bool {
    std::env::var("SHARDING_REAL_ONLY").is_ok_and(|v| v == "1")
}

/// The fair-share floor for the functional tests: off unless
/// `SHARDING_SHARE_FLOOR` gives a fraction (e.g. 1.0).
pub fn share_floor() -> f64 {
    std::env::var("SHARDING_SHARE_FLOOR")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.0)
}

pub const GROW_ANNOUNCED: &str = "sharding: announcing grow intent";
pub const GROW_EXECUTED: &str = "sharding: executed coordinated grow";
pub const GROW_STOOD_DOWN: &str =
    "sharding: grow intent stood down, already covered";
pub const GROW_WITHDRAWAL_APPLIED: &str =
    "sharding: applied a grow withdrawal from its sender";
pub const GROW_WAITED: &str = "sharding: lowest grower waiting at re-check";
pub const CRITICAL_WHILE_PENDING: &str =
    "sharding: critical repair while a grow was pending";
pub const CRITICAL_REPAIR: &str = "sharding: critical repair, growing at once";

/// Whether the functional tests probe sibling-half holders: on unless
/// `SHARDING_PROBE=0`.
pub fn probe_holders() -> bool {
    std::env::var("SHARDING_PROBE").map_or(true, |v| v != "0")
}

/// Sharding-module log events, `(agent, message)`, in arrival order.
pub type Events = Arc<Mutex<Vec<(String, String)>>>;

/// Install (once per test binary) a subscriber that records the
/// sharding module's events, and return the shared record.
pub fn events() -> Events {
    static EVENTS: OnceLock<Events> = OnceLock::new();
    EVENTS
        .get_or_init(|| {
            let events: Events = Arc::default();
            let layer = Recorder(events.clone()).with_filter(
                tracing_subscriber::filter::filter_fn(|m| {
                    m.target().starts_with("kitsune2_gossip::sharding")
                }),
            );
            tracing_subscriber::registry().with(layer).init();
            events
        })
        .clone()
}

/// Grow-cause events with their fields, for sharding_scale.rs:
/// (agent, message, [(field, value)]), in arrival order.
pub type GrowLog = Arc<Mutex<Vec<(String, String, Vec<(String, String)>)>>>;

pub fn grow_log() -> GrowLog {
    static LOG: OnceLock<GrowLog> = OnceLock::new();
    LOG.get_or_init(GrowLog::default).clone()
}

pub struct Recorder(Events);

impl<S: tracing::Subscriber> Layer<S> for Recorder {
    fn on_event(
        &self,
        event: &tracing::Event<'_>,
        _ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        #[derive(Default)]
        struct Fields {
            agent: String,
            message: String,
            rest: Vec<(String, String)>,
        }
        impl tracing::field::Visit for Fields {
            fn record_debug(
                &mut self,
                field: &tracing::field::Field,
                value: &dyn std::fmt::Debug,
            ) {
                match field.name() {
                    "agent" => self.agent = format!("{value:?}"),
                    "message" => self.message = format!("{value:?}"),
                    other => {
                        self.rest.push((other.into(), format!("{value:?}")))
                    }
                }
            }
        }
        let mut f = Fields::default();
        event.record(&mut f);
        if f.message.contains("grow")
            || f.message.contains("repair")
            || f.message.contains("sync")
            || f.message.contains("shrink view")
        {
            grow_log().lock().unwrap().push((
                f.agent.clone(),
                f.message.clone(),
                f.rest,
            ));
        }
        self.0.lock().unwrap().push((f.agent, f.message));
    }
}

/// Tests in this binary share the global event record; run one at a time.
pub static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// One agent's declared arc as a half-open sector range.
pub fn sectors(arc: DhtArc) -> Option<(u32, u32)> {
    match arc {
        DhtArc::Empty => None,
        DhtArc::Arc(s, e) if s <= e => {
            Some((s / SECTOR_SIZE, e / SECTOR_SIZE + 1))
        }
        // Quantised blocks never wrap; the full ring is FULL.
        DhtArc::Arc(..) => Some((0, NUM_SECTORS)),
    }
}

/// One local agent: (id, home sector, declared sector range).
pub type AgentView = (String, u32, Option<(u32, u32)>);

/// Every local agent's view.
pub async fn agents(
    nodes: &[&K2GossipFunctionalTestHarness],
) -> Vec<AgentView> {
    let mut out = Vec::new();
    for node in nodes {
        for agent in node.space.local_agent_store().get_all().await.unwrap() {
            out.push((
                format!("{:?}", agent.agent()),
                agent.agent().loc() / SECTOR_SIZE,
                sectors(agent.get_cur_storage_arc()),
            ));
        }
    }
    out
}

pub fn coverage(agents: &[AgentView]) -> Vec<u32> {
    let mut cov = vec![0u32; NUM_SECTORS as usize];
    for (_, _, range) in agents {
        if let Some((s, e)) = range {
            for c in &mut cov[*s as usize..*e as usize] {
                *c += 1;
            }
        }
    }
    cov
}

/// The agents that could still take a safe shrink: the half of their
/// block not containing home keeps more than the target without them —
/// exactly the controller's shrink condition.
pub fn could_shrink(agents: &[AgentView], target: u32) -> Vec<String> {
    let cov = coverage(agents);
    let mut out = Vec::new();
    for (id, home, range) in agents {
        let Some((s, e)) = *range else { continue };
        if e - s < 2 {
            continue;
        }
        let mid = s + (e - s) / 2;
        let (vs, ve) = if *home < mid { (mid, e) } else { (s, mid) };
        let without_me = cov[vs as usize..ve as usize]
            .iter()
            .map(|c| c - 1)
            .min()
            .unwrap();
        if without_me > target {
            out.push(id.clone());
        }
    }
    out
}

/// Seed some ops so gossip rounds have something to verify.
pub async fn seed_ops(node: &K2GossipFunctionalTestHarness) {
    let mut op_store = node.op_store.write().await;
    for _ in 0..16 {
        let op = MemoryOp::new(Timestamp::now(), random_bytes(512));
        ledger().lock().unwrap().push((
            op.compute_op_id(),
            op.created_at,
            None,
        ));
        op_store.op_list.insert(
            op.compute_op_id(),
            MemoryOpRecord {
                op_id: op.compute_op_id(),
                op_data: op.op_data,
                created_at: op.created_at,
                stored_at: Timestamp::now(),
                processed: false,
            },
        );
    }
}

/// Claimed copies against real ones: a node "claims" a sector when its
/// current arc covers it, and "truly holds" it only if it also has every
/// op in that sector that any node in `keep` has (the data that exists).
#[derive(Debug, Default, Clone, Copy)]
pub struct DataCheck {
    /// Sectors with fewer than R online claimants.
    pub claimed_below: usize,
    /// Sectors with fewer than R online true holders.
    pub true_below: usize,
    /// Sectors counted at or above R that truly are below it.
    pub hidden: usize,
    /// (node, sector) pairs claimed without the data.
    pub false_pairs: usize,
    /// Online nodes with at least one such pair.
    pub false_nodes: usize,
    /// Ops the test wrote (older than [`DATA_GRACE`]) that no node in
    /// `keep` holds any more: gone for good.
    pub lost_ops: usize,
    /// Sectors holding at least one such op.
    pub lost_sectors: usize,
}

/// Check every node in `online` against the data held by the nodes in
/// `keep` (online or due back). Both are indices into `nodes`.
pub async fn data_check(
    nodes: &[&K2GossipFunctionalTestHarness],
    online: &[bool],
    keep: &[bool],
    target: u32,
) -> DataCheck {
    use std::collections::HashSet;
    // Ops created in the last DATA_GRACE are left out, so the normal delay
    // while new data spreads is not counted as a false claim.
    let cutoff = (Timestamp::now() - DATA_GRACE).expect("cutoff");
    let mut held: Vec<HashSet<kitsune2_api::OpId>> = Vec::new();
    let mut old: Vec<Vec<kitsune2_api::OpId>> = Vec::new();
    let mut ranges = Vec::new();
    for node in nodes {
        let store = node.op_store.read().await;
        held.push(store.op_list.keys().cloned().collect());
        old.push(
            store
                .op_list
                .values()
                .filter(|r| r.created_at < cutoff)
                .map(|r| r.op_id.clone())
                .collect(),
        );
        drop(store);
        let agents = node.space.local_agent_store().get_all().await.unwrap();
        ranges.push(
            agents
                .first()
                .and_then(|a| sectors(a.get_cur_storage_arc())),
        );
    }
    let mut by_sector: Vec<HashSet<kitsune2_api::OpId>> =
        vec![HashSet::new(); NUM_SECTORS as usize];
    // The test's own record of what was written, so data that has left
    // every node still counts against the sectors it belonged to.
    let recorded: Vec<kitsune2_api::OpId> = ledger()
        .lock()
        .unwrap()
        .iter()
        .filter(|(_, t, _)| *t < cutoff)
        .map(|(op, _, _)| op.clone())
        .collect();
    {
        let now = Timestamp::now();
        let mut hist = hold_history().lock().unwrap();
        for (op, _, _) in ledger().lock().unwrap().iter() {
            let n = held.iter().filter(|h| h.contains(op)).count();
            let e = hist.entry(op.clone()).or_insert((0, None, None));
            e.0 = e.0.max(n);
            if n > 0 {
                e.1 = Some(now);
            }
            if n >= 2 && e.2.is_none() {
                e.2 = Some(now);
            }
        }
    }
    let mut lost_secs = HashSet::new();
    let mut lost_ops = 0usize;
    for op in &recorded {
        let sec = (op.loc() / SECTOR_SIZE) as usize;
        by_sector[sec].insert(op.clone());
        if !held.iter().zip(keep).any(|(h, &k)| k && h.contains(op)) {
            lost_ops += 1;
            lost_secs.insert(sec);
        }
    }
    for (i, h) in old.iter().enumerate() {
        if keep[i] {
            for op in h {
                by_sector[(op.loc() / SECTOR_SIZE) as usize].insert(op.clone());
            }
        }
    }
    let mut claimed = vec![0u32; NUM_SECTORS as usize];
    let mut truly = vec![0u32; NUM_SECTORS as usize];
    let mut out = DataCheck {
        lost_ops,
        lost_sectors: lost_secs.len(),
        ..Default::default()
    };
    for (i, r) in ranges.iter().enumerate() {
        let (true, Some((s, e))) = (online[i], r) else {
            continue;
        };
        let mut bad = false;
        for sec in *s..*e {
            claimed[sec as usize] += 1;
            if by_sector[sec as usize]
                .iter()
                .all(|op| held[i].contains(op))
            {
                truly[sec as usize] += 1;
            } else {
                out.false_pairs += 1;
                bad = true;
            }
        }
        if bad {
            out.false_nodes += 1;
        }
    }
    for s in 0..NUM_SECTORS as usize {
        let (c, t) = (claimed[s] < target, truly[s] < target);
        out.claimed_below += c as usize;
        out.true_below += t as usize;
        out.hidden += (!c && t) as usize;
    }
    out
}

/// Every op the test itself wrote (start-up data and published data),
/// with its creation time. [`data_check`] measures against this record,
/// not against what nodes still hold, so data gone from every node is
/// counted as lost instead of silently dropping out of the check.
pub type Ledger = Mutex<Vec<(kitsune2_api::OpId, Timestamp, Option<String>)>>;

/// For each recorded op: (most nodes seen holding it at once, last time
/// any node held it, first time two or more held it). Updated by every
/// [`data_check`].
pub type HoldHistory = Mutex<
    std::collections::HashMap<
        kitsune2_api::OpId,
        (usize, Option<Timestamp>, Option<Timestamp>),
    >,
>;

pub fn hold_history() -> &'static HoldHistory {
    static H: OnceLock<HoldHistory> = OnceLock::new();
    H.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

/// One lost op, for the diagnostic: who wrote it, when, and how far it
/// spread before it was gone.
#[derive(Debug, Clone)]
pub struct LostOp {
    pub op: kitsune2_api::OpId,
    pub author: Option<String>,
    pub created: Timestamp,
    pub max_holders: usize,
    pub last_held: Option<Timestamp>,
    pub first_two: Option<Timestamp>,
}

/// A recorded op that some online node claims (its sector is in the
/// node's arc) without holding it: the cause of "counted at R but truly
/// below it".
#[derive(Debug, Clone)]
pub struct MissingOp {
    pub op: kitsune2_api::OpId,
    pub author: Option<String>,
    pub created: Timestamp,
    /// Online nodes claiming the op's sector without the op.
    pub lacking: Vec<usize>,
    /// Online nodes claiming the op's sector with the op.
    pub having: Vec<usize>,
    /// Nodes holding the op without claiming its sector (any state).
    pub unclaimed_holders: Vec<usize>,
}

/// Recorded ops older than [`DATA_GRACE`] that an online node claims but
/// does not hold.
pub async fn missing_detail(
    nodes: &[&K2GossipFunctionalTestHarness],
    online: &[bool],
) -> Vec<MissingOp> {
    use std::collections::HashSet;
    let cutoff = (Timestamp::now() - DATA_GRACE).expect("cutoff");
    let mut held: Vec<HashSet<kitsune2_api::OpId>> = Vec::new();
    let mut ranges = Vec::new();
    for node in nodes {
        held.push(node.op_store.read().await.op_list.keys().cloned().collect());
        let agents = node.space.local_agent_store().get_all().await.unwrap();
        ranges.push(
            agents
                .first()
                .and_then(|a| sectors(a.get_cur_storage_arc())),
        );
    }
    let claims = |i: usize, sec: u32| {
        ranges[i].is_some_and(|(s, e): (u32, u32)| sec >= s && sec < e)
    };
    let mut out = Vec::new();
    for (op, t, a) in ledger().lock().unwrap().iter() {
        if *t >= cutoff {
            continue;
        }
        let sec = op.loc() / SECTOR_SIZE;
        let mut m = MissingOp {
            op: op.clone(),
            author: a.clone(),
            created: *t,
            lacking: vec![],
            having: vec![],
            unclaimed_holders: vec![],
        };
        for i in 0..nodes.len() {
            let has = held[i].contains(op);
            if claims(i, sec) {
                if online[i] {
                    if has {
                        m.having.push(i);
                    } else {
                        m.lacking.push(i);
                    }
                }
            } else if has {
                m.unclaimed_holders.push(i);
            }
        }
        if !m.lacking.is_empty() {
            out.push(m);
        }
    }
    out
}

/// Recorded ops older than [`DATA_GRACE`] held by no node in `keep`.
pub async fn lost_detail(
    nodes: &[&K2GossipFunctionalTestHarness],
    keep: &[bool],
) -> Vec<LostOp> {
    use std::collections::HashSet;
    let cutoff = (Timestamp::now() - DATA_GRACE).expect("cutoff");
    let mut held: Vec<HashSet<kitsune2_api::OpId>> = Vec::new();
    for node in nodes {
        held.push(node.op_store.read().await.op_list.keys().cloned().collect());
    }
    let hist = hold_history().lock().unwrap();
    ledger()
        .lock()
        .unwrap()
        .iter()
        .filter(|(op, t, _)| {
            *t < cutoff
                && !held.iter().zip(keep).any(|(h, &k)| k && h.contains(op))
        })
        .map(|(op, t, a)| {
            let (max_holders, last_held, first_two) =
                hist.get(op).cloned().unwrap_or((0, None, None));
            LostOp {
                op: op.clone(),
                author: a.clone(),
                created: *t,
                max_holders,
                last_held,
                first_two,
            }
        })
        .collect()
}

pub fn ledger() -> &'static Ledger {
    static LEDGER: OnceLock<Ledger> = OnceLock::new();
    LEDGER.get_or_init(|| Mutex::new(Vec::new()))
}

/// Start a fresh record; call at the start of each test that checks data.
pub fn ledger_clear() {
    ledger().lock().unwrap().clear();
    hold_history().lock().unwrap().clear();
}

/// How old data must be before [`data_check`] expects it everywhere.
pub const DATA_GRACE: std::time::Duration = std::time::Duration::from_secs(30);

/// New data, as an app publishing would create it: one new op whose
/// location lies in `node`'s current arc, written to `node` alone. Gossip
/// must carry it to the other holders. Returns false if the node holds
/// nothing.
pub async fn publish_new_op(node: &K2GossipFunctionalTestHarness) -> bool {
    write_new_op(node).await.is_some()
}

/// As [`publish_new_op`], returning the new op's id.
pub async fn write_new_op(
    node: &K2GossipFunctionalTestHarness,
) -> Option<kitsune2_api::OpId> {
    let agents = node.space.local_agent_store().get_all().await.unwrap();
    let (s, e) = agents
        .first()
        .and_then(|a| sectors(a.get_cur_storage_arc()))?;
    for _ in 0..10_000 {
        let op = MemoryOp::new(Timestamp::now(), random_bytes(256));
        let id = op.compute_op_id();
        let sec = id.loc() / SECTOR_SIZE;
        if sec < s || sec >= e {
            continue;
        }
        let author = agents.first().map(|a| format!("{:?}", a.agent()));
        ledger()
            .lock()
            .unwrap()
            .push((id.clone(), op.created_at, author));
        node.op_store.write().await.op_list.insert(
            id.clone(),
            MemoryOpRecord {
                op_id: id.clone(),
                op_data: op.op_data,
                created_at: op.created_at,
                stored_at: Timestamp::now(),
                processed: false,
            },
        );
        return Some(id);
    }
    None
}

# kitsune2

> **This branch, `feat/real-only-growth`, is `feat/sharding-v6` (dynamic sharding, polite shrink, for research) plus the `real_only_growth` option. To test it, see [SHARDING_V6.md](SHARDING_V6.md).**
>
> **There are three candidates: V6+V4, V7+V4 and V6r+V4.** All three shrink by V6's rule, where a leaver re-checks before dropping anything and counts every announced drop as already gone. All three add V4, a repair that lets nodes further away fill a gap no nearby node may fill. They differ only in how nodes grow. Under V6+V4 every node that sees a gap grows on its own, and counts copies that others have only announced they will drop as already gone. Under V7+V4 nodes take turns. V6r+V4 is V6+V4 except that it grows only for copies that are really missing. No candidate is best on every measure, so a network can pick the one that fits its priorities.
>
> | | V6+V4 | V7+V4 | V6r+V4 |
> |---|---|---|---|
> | **Strengths** | About a seventh of V7+V4's time below target under churn; in a sudden die-off, fewer runs lose anything (1% vs 3% in simulation, at equal storage) | Under a fifth of the data transfer in simulation; copies about 40% as much under churn; storage spread more evenly; lowest peaks during trouble | Fastest back to target after a die-off: about half of V7+V4's time below target, and back at target in 42–138 simulation ticks against 95–191; almost never below target under steady churn in simulation; on this code's churn test it copied the least of the three (about a third of V6+V4), stored about the same as V7+V4, and spent well under V7+V4's time below target; in a 40% die-off on this code it healed fastest, with a storage peak close to V7+V4's; no pile-up in calm periods |
> | **Weaknesses** | Its safety comes from storing more than the target (7–8 copies at R = 5 in simulation), piled up on a few nodes, so when a die-off does lose data it loses far more (157 vs 13 sectors per loss in simulation); copies about 2.5× as much under churn; the only candidate to lose data when dead nodes stayed visible for a while (4 of 96 simulated runs, against 0 for the others) | Needs one spare copy set on purpose (R one above the minimum), which brings its storage to about V6+V4's; about 7× the time below target under churn; once (before the recheck fix) slower to shrink back after churn | Every node that sees a real gap grows at once, so storage briefly about doubles during trouble (in simulation, peaks of about 8,000 against 4,150 after a die-off, and 17,600 against 8,300 during a network split), and during network splits in simulation it copies 3–4× as much as V7+V4; needs spare disk for those peaks; stores as leanly as V7+V4, so like V7+V4 it needs R one above the minimum (in heavy die-offs on this code at R = 5, a random 60% kill would leave a sector with no holder in about 50% of draws, against 52% for V7+V4 and 13% for V6+V4; at 70%, 81% against 85% and 46%); with that spare copy (R = 6 against V6+V4 at R = 5) it is about as sturdy as V6+V4 in a heavy die-off (a random 60% kill leaves a sector with no holder in about 28% of draws, against about 27% for V6+V4) and as fast back to target (5–10 s), stores about 15% more than V6+V4 when calm, and under churn still copies about 0.4× as much (11.6k vs 29.5k) and stores about a fifth less (7.1k vs 9.1k), with no data lost; safe only with V6's re-check (on the older V3 rule it lost the last copy); under churn on this code it spends more time below target than V6+V4 (about 1.3× over 20 runs, about 2–3× in the two latest batches of 5 seeds; batches vary a lot); the simulated storage spike did not appear on this code in a 40% die-off or a 50/50 network split at 50 nodes (split peak 2.44× against V7+V4's 2.21× and V6+V4's 2.48×), but larger networks are untested |
> | **How to run it** | default, plus `expanding_repair` | `coordinated_growth` plus `expanding_repair` | `real_only_growth` plus `expanding_repair` |
>
> V6r+V4 on this code: the sharding test suite passes with it on (`SHARDING_REAL_ONLY=1`), and a one-hour chaos test (four 15-minute runs, about 190 random kills and joins) saw no copy dip below target after a death and no data lost. `real_only_growth` together with `coordinated_growth` (V7r+V4) also passes the suite, but in simulation it behaves almost exactly like V7+V4 (about 4% less storage, slightly more time below target), so it is not offered as a separate candidate. Simulation figures for V6r+V4 come from polite-shrink's four-scenario comparison (`results/three_rules.md`, `results/three_rules_v7r.md`: 48 worlds per scenario, R = 7 for V7+V4 and V6r+V4, R = 5 for V6+V4 to match storage).
>
> **Also on this branch, outside sharding:** `recheck_marked_interval_ms` (gossip config, default 30 s). Without it, nodes that lose their network and come back can end up all marking each other unresponsive, and gossip stops until the marks expire (up to 20 minutes). With it, each node retries one marked peer per interval, and any message from a peer clears its mark. In the lost-network churn test, storage at the end went from 9.2k to 3.0k sectors (V6+V4) and from 6.9k to 3.1k (V7+V4), against a normal 2.9k. In normal (asleep) churn it changes little.
>
> **Second fix outside sharding:** the new-ops bookmark is per peer, not per sector, so a node that widened its arc was never sent recent ops its partner had stored in the new sectors before the bookmark (an upstream to-do in `respond.rs`), and it claimed those sectors anyway. Now a node that has widened since its last exchange with a peer asks again from 30 minutes back. In the die-off test (50 nodes, R = 5, 40% killed), sectors counted at R but truly below it when the count said healed went from 6 of 8 V6+V4 runs and 1 of 10 V7+V4 runs to 0 of 10. Test: `widened_arc_misses_recent_data` in [`sharding_false_sync.rs`](crates/gossip/tests/sharding_false_sync.rs).
>
> **A targeted attack.** The simulator's strongest attack, replayed here (50 nodes; 20% killed at random, then 30% clustered around one region the moment 5 or more shrinks are in progress, the deaths hidden from sharding for 90 s; `SCALE_KILL2_MODE`, `SCALE_KILL2_UNDETECTED`, `SCALE_KILL2_PENDING`, `SCALE_KILL2_HIDE_S` in `sharding_scale.rs`): with `require_recent_contact` on, no sector was left without a live holder and no data was lost, 3 runs each for V6+V4, V7+V4 and V6r+V4; back at target 3–16 s after the reveal (V7+V4 slowest). With `require_recent_contact` off (V6r+V4), 217 sectors lost every live holder. Details: [polite-shrink README](https://github.com/ValiChord/polite-shrink#the-three-candidates-v6v4-v7v4-and-v6rv4).
>
> **Fair-share floor (`share_floor`, off by default; use 0.7).** At 100 nodes every rule piled the load onto a few nodes (busiest 10% holding 60–97%, a typical node one sector), because nodes that won their first shrink races kept halving down to one sector while nodes whose intents kept being cancelled were left wide (per-node report in `sharding_scale.rs`). With the floor an agent does not announce a shrink that would leave it below `share_floor × ring × R / visible agents`; it only ever stops a shrink. On this code (100 nodes, all starting full; `SHARDING_SHARE_FLOOR=0.7`), V6r+V4 at R = 6: busiest 10% 27–34%, a typical node 32 sectors, no grows, and in four 60% die-offs nothing lost and back at target in 6 s. Use 0.7 rather than 1: with power-of-two arcs, 1 can hold every node one size up and nearly double storage. Even load makes a mass die-off more likely to empty some sector but empty far fewer, and does not raise the expected loss (the copyset effect); details, and the option of a few `pinned` nodes, in [polite-shrink](https://github.com/ValiChord/polite-shrink).
>
> **The counting lag, explained.** Sectors sometimes counted at R while one claimer lacked a recent op. Four causes, each with a forcing test in [`sharding_lag.rs`](crates/gossip/tests/sharding_lag.rs) (two nodes, timing controlled): (1) a bookmark race, where a node that grew while a gossip request was in flight recorded the wider arc; fixed (`asked_arcs`: the bookmark records the arc held when the request was sent); (2) a dropped fetch, where a node that hears of an op from a peer that then goes quiet drops the request and asks no one else, leaving the op to the 30-minute background check; fixed (a dropped fetch clears that peer's new-ops bookmark, so the next exchange offers recent ops again: the op arrives in 0.2–0.3 s instead of not within 60 s); (3) a node claims a sector once DHT hashes match, and those hashes leave out the last 15–30 minutes; left as it is, a design question; (4) an author that shrinks away from a sector while it holds the only copy of a new op: gossip covers only arcs both sides claim, so the op is stranded on the author (not delivered within 60 s, 3 of 3 runs; 0.3 s if the author does not shrink). Plain kitsune2 has no retry for (4), but Holochain does: it publishes each new op to the nodes responsible for it and re-publishes every 1–5 minutes until 5 have confirmed receipt (`publish_dht_ops_workflow`, Holochain 0.7.2). (4) was the main cause of the lag in the churn test, which wrote new ops straight into the author's store without publishing them. With Holochain-style publishing on in the test (`CHURN_HC_PUBLISH=1`), 10 churn runs (V6+V4 and V6r+V4, seeds 1111–5555) showed one 5-second spell of one hidden sector in all, against 3 of 10 runs (up to 436 sector-seconds) without it; every new op reached 5 holders on the first send; nothing was lost.
>
> Churn figures are averages of 5 runs on this code (50 nodes, R = 5). The two-rule ratios in the table (a seventh, 2.5×, 7×) are from runs with the recheck fix but before the bookmark fix; with both fixes the gap between V6+V4 and V7+V4 narrows to about 3× on time below target and 2× on copying. The three-way comparison (same 5 seeds, both fixes on; 20 runs each for V6+V4 and V6r+V4, 10 for V7+V4) averaged: time below target 1,540 / 6,340 / 1,950 sector-seconds, copied 29.0k / 13.0k / 10.0k sectors, mean stored 8.6k / 6.2k / 6.0k (V6+V4 / V7+V4 / V6r+V4). Runs are not exactly repeatable, so differences under about a third are noise; in the latest 10 pairings V6+V4 and V6r+V4 were level on time below target. With publishing on, V6+V4 averaged 775 sector-seconds below target against V6r+V4's 2,358 (the batch before, 1,025 against 1,968), so V6+V4 is probably faster to recover under churn; V6r+V4 copied 9.5k against 30.9k sectors and stored 6.0k against 9.2k, the same steady gap as every batch. Since the churn and die-off tests began checking against a record of everything written, one V6+V4 churn run lost one item in 16 (cause not yet known; 21 later runs with a diagnostic lost nothing). A test-only network split (`set_mem_transport_partition` in the mem transport, `CHURN_SPLIT_*` in `sharding_churn.rs`) cut 50 nodes in half for 120 s: averaged over 3 seeds, time below target within each half 4,530 / 10,386 / 4,037 sector-seconds, peak storage 2.48× / 2.21× / 2.44×, copied 4.7k / 3.5k / 4.0k, no data lost. Figures, caveats and what is still open: [polite-shrink README](https://github.com/ValiChord/polite-shrink#the-three-candidates-v6v4-v7v4-and-v6rv4).

p2p / dht communication framework

## Testing the bootstrap server metrics exporter

Create a new file called `otel-config.yml`:

```yaml
receivers:
  otlp:
    protocols:
      http:
        endpoint: 0.0.0.0:4318

exporters:
  debug:
    verbosity: detailed

service:
  pipelines:
    metrics:
      receivers: [otlp]
      exporters: [debug]
```

Then start the metrics service with:

```shell
docker run --rm -p 4318:4318  -v "$PWD/otel-config.yaml:/etc/otelcol/config.yaml" otel/opentelemetry-collector:latest
```

The bootstrap server can then be configured to report metrics to the OTLP endpoint:

```shell
cargo run -- --listen 0.0.0.0:9000 --otlp-endpoint http://localhost:4318/v1/metrics
```

You will see metrics in the Docker log as they are reported.

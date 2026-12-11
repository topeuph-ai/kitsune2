# kitsune2

> **This branch, `feat/real-only-growth`, is `feat/sharding-v6` (dynamic sharding, polite shrink, for research) plus the `real_only_growth` option. To test it, see [SHARDING_V6.md](SHARDING_V6.md).**
>
> **There are three candidates: V6+V4, V7+V4 and V6r+V4.** All three shrink by V6's rule, where a leaver re-checks before dropping anything and counts every announced drop as already gone. All three add V4, a repair that lets nodes further away fill a gap no nearby node may fill. They differ only in how nodes grow. Under V6+V4 every node that sees a gap grows on its own, and counts copies that others have only announced they will drop as already gone. Under V7+V4 nodes take turns. V6r+V4 is V6+V4 except that it grows only for copies that are really missing. No candidate is best on every measure, so a network can pick the one that fits its priorities.
>
> | | V6+V4 | V7+V4 | V6r+V4 |
> |---|---|---|---|
> | **Strengths** | About a seventh of V7+V4's time below target under churn; in a sudden die-off, fewer runs lose anything (1% vs 3% in simulation, at equal storage) | Under a fifth of the data transfer in simulation; copies about 40% as much under churn; storage spread more evenly; lowest peaks during trouble | Fastest back to target after a die-off: about half of V7+V4's time below target, and back at target in 42–138 simulation ticks against 95–191; almost never below target under steady churn in simulation; on this code's churn test it copied the least of the three (about a third of V6+V4), stored about the same as V7+V4, and spent well under V7+V4's time below target; in a 40% die-off on this code it healed fastest, with a storage peak close to V7+V4's; no pile-up in calm periods |
> | **Weaknesses** | Its safety comes from storing more than the target (7–8 copies at R = 5 in simulation), piled up on a few nodes, so when a die-off does lose data it loses far more (157 vs 13 sectors per loss in simulation); copies about 2.5× as much under churn; the only candidate to lose data when dead nodes stayed visible for a while (4 of 96 simulated runs, against 0 for the others) | Needs one spare copy set on purpose (R one above the minimum), which brings its storage to about V6+V4's; about 7× the time below target under churn; once (before the recheck fix) slower to shrink back after churn | Every node that sees a real gap grows at once, so storage briefly about doubles during trouble (in simulation, peaks of about 8,000 against 4,150 after a die-off, and 17,600 against 8,300 during a network split), and during network splits in simulation it copies 3–4× as much as V7+V4; needs spare disk for those peaks; safe only with V6's re-check (on the older V3 rule it lost the last copy); under churn on this code it spends about 1.5× V6+V4's time below target; the simulated storage spike did not appear in a 40% die-off at 50 nodes, but larger networks are untested |
> | **How to run it** | default, plus `expanding_repair` | `coordinated_growth` plus `expanding_repair` | `real_only_growth` plus `expanding_repair` |
>
> V6r+V4 on this code: the sharding test suite passes with it on (`SHARDING_REAL_ONLY=1`), and a one-hour chaos test (four 15-minute runs, about 190 random kills and joins) saw no copy dip below target after a death and no data lost. `real_only_growth` together with `coordinated_growth` (V7r+V4) also passes the suite, but in simulation it behaves almost exactly like V7+V4 (about 4% less storage, slightly more time below target), so it is not offered as a separate candidate. Simulation figures for V6r+V4 come from polite-shrink's four-scenario comparison (`results/three_rules.md`, `results/three_rules_v7r.md`: 48 worlds per scenario, R = 7 for V7+V4 and V6r+V4, R = 5 for V6+V4 to match storage).
>
> **Also on this branch, outside sharding:** `recheck_marked_interval_ms` (gossip config, default 30 s). Without it, nodes that lose their network and come back can end up all marking each other unresponsive, and gossip stops until the marks expire (up to 20 minutes). With it, each node retries one marked peer per interval, and any message from a peer clears its mark. In the lost-network churn test, storage at the end went from 9.2k to 3.0k sectors (V6+V4) and from 6.9k to 3.1k (V7+V4), against a normal 2.9k. In normal (asleep) churn it changes little.
>
> **Second fix outside sharding:** the new-ops bookmark is per peer, not per sector, so a node that widened its arc was never sent recent ops its partner had stored in the new sectors before the bookmark (an upstream to-do in `respond.rs`), and it claimed those sectors anyway. Now a node that has widened since its last exchange with a peer asks again from 30 minutes back. In the die-off test (50 nodes, R = 5, 40% killed), sectors counted at R but truly below it when the count said healed went from 6 of 8 V6+V4 runs and 1 of 10 V7+V4 runs to 0 of 10. Test: `widened_arc_misses_recent_data` in [`sharding_false_sync.rs`](crates/gossip/tests/sharding_false_sync.rs).
>
> Churn figures are averages of 5 runs on this code (50 nodes, R = 5). The two-rule ratios in the table (a seventh, 2.5×, 7×) are from runs with the recheck fix but before the bookmark fix; with both fixes the gap between V6+V4 and V7+V4 narrows to about 3× on time below target and 2× on copying. The three-way comparison (same 5 seeds run twice, both fixes on) averaged: time below target 1,480 / 6,340 / 2,310 sector-seconds, copied 28.2k / 13.0k / 9.9k sectors, mean stored 8.4k / 6.2k / 6.0k (V6+V4 / V7+V4 / V6r+V4). Runs are not exactly repeatable, so differences under about a third are noise. Since the churn and die-off tests began checking against a record of everything written, one V6+V4 churn run lost one item (cause not yet known; a rerun lost nothing). Figures, caveats and what is still open: [polite-shrink README](https://github.com/ValiChord/polite-shrink#the-three-candidates-v6v4-v7v4-and-v6rv4).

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

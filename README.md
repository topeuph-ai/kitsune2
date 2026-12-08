# kitsune2

> **This branch, `feat/sharding-v6`, adds dynamic sharding (polite shrink) for research. To test it, see [SHARDING_V6.md](SHARDING_V6.md).**
>
> **The two leading candidates are V6+V4 and V7+V4.** Both shrink by V6's rule and add V4, a repair that lets nodes further away fill a gap no nearby node may fill. They differ in growth: under V6+V4 every node that sees a gap grows on its own; under V7+V4 nodes take turns.
>
> | | V6+V4 | V7+V4 |
> |---|---|---|
> | **Strengths** | Safer in a sudden die-off; about a seventh of the time below target under churn | Under a fifth of the data transfer in simulation; copies about 40% as much under churn; storage spread more evenly |
> | **Weaknesses** | Its safety comes from storing more than the target (7–8 copies at R = 5 in simulation), piled up on a few nodes; copies about 2.5× as much under churn | Needs one spare copy set on purpose (R one above the minimum), which brings its storage to about V6+V4's; about 7× the time below target under churn; once (before the recheck fix) slower to shrink back after churn |
> | **How to run it** | default, plus `expanding_repair` | `coordinated_growth` plus `expanding_repair` |
>
> **Also on this branch, outside sharding:** `recheck_marked_interval_ms` (gossip config, default 30 s). Without it, nodes that lose their network and come back can end up all marking each other unresponsive, and gossip stops until the marks expire (up to 20 minutes). With it, each node retries one marked peer per interval, and any message from a peer clears its mark. In the lost-network churn test, storage at the end went from 9.2k to 3.0k sectors (V6+V4) and from 6.9k to 3.1k (V7+V4), against a normal 2.9k. In normal (asleep) churn it changes little.
>
> **Second fix outside sharding:** the new-ops bookmark is per peer, not per sector, so a node that widened its arc was never sent recent ops its partner had stored in the new sectors before the bookmark (an upstream to-do in `respond.rs`), and it claimed those sectors anyway. Now a node that has widened since its last exchange with a peer asks again from 30 minutes back. In the die-off test (50 nodes, R = 5, 40% killed), sectors counted at R but truly below it when the count said healed went from 6 of 8 V6+V4 runs and 1 of 10 V7+V4 runs to 0 of 10. Test: `widened_arc_misses_recent_data` in [`sharding_false_sync.rs`](crates/gossip/tests/sharding_false_sync.rs).
>
> Churn figures are averages of 5 runs on this code with the recheck on, before the bookmark fix (50 nodes, R = 5); two seeds rerun with it give the same picture. Figures, caveats and what is still open: [polite-shrink README](https://github.com/ValiChord/polite-shrink#the-two-leading-candidates-v6v4-and-v7v4).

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

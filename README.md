# kitsune2

> **This branch, `feat/sharding-v6`, adds dynamic sharding (polite shrink) for research. To test it, see [SHARDING_V6.md](SHARDING_V6.md).**
>
> **The two leading candidates are V6+V4 and V7+V4.** Both shrink by V6's rule and add V4, a repair that lets nodes further away fill a gap no nearby node may fill. They differ in growth: under V6+V4 every node that sees a gap grows on its own; under V7+V4 nodes take turns.
>
> | | V6+V4 | V7+V4 |
> |---|---|---|
> | **Strengths** | Safer in a sudden die-off; about a seventh of the time below target under churn | Under half the storage, a fifth of the data transfer (in simulation); copies about 40% as much under churn |
> | **Weaknesses** | Its safety comes from storing far more than the target; copies about 2.5× as much under churn | Needs one spare copy set on purpose (R one above the minimum); about 7× the time below target under churn; once (before the recheck fix) slower to shrink back after churn |
> | **How to run it** | default, plus `expanding_repair` | `coordinated_growth` plus `expanding_repair` |
>
> **Also on this branch, outside sharding:** `recheck_marked_interval_ms` (gossip config, default 30 s). Without it, nodes that lose their network and come back can end up all marking each other unresponsive, and gossip stops until the marks expire (up to 20 minutes). With it, each node retries one marked peer per interval, and any message from a peer clears its mark. In the lost-network churn test, storage at the end went from 9.2k to 3.0k sectors (V6+V4) and from 6.9k to 3.1k (V7+V4), against a normal 2.9k. In normal (asleep) churn it changes little.
>
> Churn figures are averages of 5 runs on this code with the recheck on (50 nodes, R = 5). Figures, caveats and what is still open: [polite-shrink README](https://github.com/ValiChord/polite-shrink#the-two-leading-candidates-v6v4-and-v7v4).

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

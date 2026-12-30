# Axon Encoder

[![Crates.io](https://img.shields.io/crates/v/axon-encoder.svg)](https://crates.io/crates/axon-encoder)
[![Documentation](https://docs.rs/axon-encoder/badge.svg)](https://docs.rs/axon-encoder)
[![License](https://img.shields.io/crates/l/axon-encoder.svg)](https://github.com/Limen-Neural/axon-encoder#license)
[![CI](https://github.com/Limen-Neural/axon-encoder/actions/workflows/ci.yml/badge.svg)](https://github.com/Limen-Neural/axon-encoder/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/Limen-Neural/axon-encoder/branch/main/graph/badge.svg)](https://codecov.io/gh/Limen-Neural/axon-encoder)
[![Codacy code quality](https://img.shields.io/badge/code%20quality-Codacy-222f29?logo=codacy)](https://app.codacy.com/gh/Limen-Neural/axon-encoder/dashboard)
[![Maintainability](https://qlty.sh/gh/Limen-Neural/projects/axon-encoder/maintainability.svg)](https://qlty.sh/gh/Limen-Neural/projects/axon-encoder)
[![CodeFactor grade](https://www.codefactor.io/repository/github/limen-neural/axon-encoder/badge)](https://www.codefactor.io/repository/github/limen-neural/axon-encoder)

**A flexible sensory encoding library for spiking neural networks (SNNs).**

`axon-encoder` turns continuous data—sensor readings, telemetry, control
signals—into **spikes**, the event-based signals SNNs process. Use it as the
front-end of a neuromorphic pipeline without pulling in a full SNN simulator.

## Installation

**0.7.x is experimental (pre-1.0).** Cargo treats `axon-encoder = "0.7"` as
`^0.7` (that is `>= 0.7.0, < 0.8.0`): compatible **patch** updates only.
The 0.7 release is a breaking line from 0.6; pin `"=0.7.0"` if you need an
exact crate version.

```toml
[dependencies]
axon-encoder = "0.7"
```

Optional features:

| Feature | Purpose |
| --- | --- |
| `serde` | Serialize configs, gain types, and live encoder state. Deterministic `encode_step` paths resume exactly from a JSON-serializable checkpoint; stochastic paths that draw a thread-local RNG are not replay-stable. |
| `ndarray` | Encode from `ndarray` views (`ArrayView1` / `ArrayView2`) |
| `nir` | Export encoder parameters as a [NIR](https://github.com/neuromorphs/NIR) graph through `nir-rs`. Pure Rust: no HDF5 dependency, and nothing is enabled by default. Available from 0.7.0. Requires Rust 1.98.1+ via `nir-rs` 0.4.5's own `rust-version`; the crate MSRV (1.88.0) covers every other feature. |
| `wasm-js` | Enable JavaScript-host entropy for `wasm32-unknown-unknown` through `getrandom`'s `wasm_js` backend. Intended for browsers, Web Workers, and supported Node.js hosts. |

```toml
[dependencies]
axon-encoder = { version = "0.7", features = ["ndarray"] }
ndarray = "0.16" # declare yourself so you can build ArrayView values
```

Requires **Rust 1.88.0+** (edition 2024). See `rust-version` in `Cargo.toml`.

### Serde checkpoints

With `features = ["serde"]`, encoder structs serialize **configuration plus
live mutable state** where applicable (history, membrane, phase, rate
accumulators, pending spike backlog). Other types, such as encoder configs and
gain controls, serialize their own data only. The crate does not depend on a
format library: `serde_json` is a dev-dependency and JSON is the format tested
for checkpoint continuation and historical compatibility. RON is used only
to exercise rejection of non-finite state and is not tested for replay.

Restore a checkpoint and keep calling `encode_step` with the same remaining
inputs: deterministic encoders emit the same spikes and finish in the same
state when the format preserves the stored numeric values. See the
[checkpoint continuation tests](https://github.com/Limen-Neural/axon-encoder/blob/main/tests/checkpoint_continuation.rs)
for the covered stateful paths.

Deterministic step paths include Delta, Derivative, Temporal, Predictive,
Phase, `BaselineHoldTernaryEncoder`, `EmbeddingRateEncoder`, and
`RateEncoder::encode_step`. Live floats are
always finite: stateful encoders (Delta, Derivative, Temporal, Predictive,
`BaselineHoldTernaryEncoder`, `EmbeddingRateEncoder`) **skip** a `NaN`/`±inf`
sample at encode time (nothing stored, no spike, no adaptive state advanced),
so the next finite sample behaves as if the non-finite step never happened;
Temporal and Predictive also accumulate their window means in `f64` so huge
finite samples cannot overflow state to `inf`. JSON cannot represent NaN/Inf
(`serde_json` writes `null`), and deserialize rejects non-finite state in every
checkpoint, hand-built or otherwise.

It does **not** cover stochastic paths: `RateEncoder::encode` (batch), and
both batch and streaming `PopulationEncoder` / `DirectionalPopulationEncoder` /
`PoissonEncoder`. Those unseeded methods build a thread-local generator
internally and do not accept caller-owned RNG state. The seeded `*_with_rng` forms replay only when the caller checkpoints
that generator separately; serde does not capture it.

For seeded replay, use the separate `*_with_rng` methods and preserve the RNG
state outside the encoder checkpoint. Replay assumes the same input-call
sequence and fixed crate and RNG versions on the same platform. Bit-for-bit
output is not guaranteed across version or platform changes.
`PopulationEncoder` saves only its tuning configuration; `PoissonEncoder`
saves only `num_steps` and ignores extra JSON fields such as `seed`.

`EncodingGains` defaults missing fields to `1.0` and silently clamps finite
values to `[0, 10_000]` on deserialize; non-finite numbers supplied by a format
that supports them become `1.0`. `NeuroModulators` requires all four fields.
With built-in encoders, `EncodedOutput.embeddings` stays `None` (`null` in
JSON), and the old `metadata` field is no longer written. Spikes are in
channel-major order, so sort by timestamp if your consumer needs chronology.

**Interchange limits.** Encoder checkpoints are Rust type state, not a stable
cross-version or cross-language format. The optional `nir` export represents
static parameters, not a live checkpoint. On the 0.7 line, save `TimeCursor`
separately to restore the caller's clock; saved spike timestamps still contain
call-relative offsets. The old generic `EncoderConfig` was removed; configure
each concrete encoder directly.

**JSON checkpoint versioning.** `axon_encoder::CHECKPOINT_SCHEMA_VERSION`
is a best-effort marker for applications to record alongside their payloads.
It is not an automatic envelope or a compatibility guarantee; each type
evolves independently. Readers accept older unwrapped payloads according to
each type's compatibility rules. They ignore unknown JSON object fields and
drop them on reserialization. Omitted optional fields such as
`EncodedOutput.embeddings` and the four `ModulatorGainCurves` fields deserialize
as `None`; fields without a default remain required. JSON is the supported
checkpoint format; binary formats such as bincode are not supported for portable
interchange. Keep any caller-owned RNG state separate when replaying stochastic
paths.

### Non-finite samples

Built-in encoders do not store NaN or infinity as live state. History and
integration encoders skip affected channels without advancing their history.
`PhaseEncoder` still advances its shared phase, and `RateEncoder` can emit
spikes queued before the invalid sample. `PopulationEncoder` is silent on the
affected input; `LatencyEncoder` keeps one spike and maps NaN and negative
infinity to the latest tick and positive infinity to the earliest.
`PoissonEncoder` saturates positive infinity to probability one and is silent
for NaN or negative infinity. Its physical-rate API is silent for any
non-finite rate or step duration.

## Quick start

```rust
use axon_encoder::prelude::*;

fn main() {
    // Prefer try_new: typed validation instead of panics on bad config.
    // Range is (min, max); values are clamped to that span. Endpoints map to
    // base_rate / max_rate (here 5–100 Hz at a 10 ms sampling interval).
    let mut encoder = RateEncoder::try_new(5.0, 100.0, (0.0, 1.0), 0.010)
        .expect("valid RateEncoder configuration");

    // Inclusive endpoints 0.0 ..= 1.0 (matches the range above).
    let input: Vec<f32> = (0..64).map(|i| i as f32 / 63.0).collect();
    let output = encoder.encode(&input);

    println!(
        "Input of {} values produced {} spikes.",
        input.len(),
        output.spikes.len()
    );
}
```

Full API docs: [docs.rs/axon-encoder](https://docs.rs/axon-encoder).

## Guides and runnable examples

- [Encoder guide](https://github.com/Limen-Neural/axon-encoder/blob/main/docs/ENCODER_GUIDE.md) — choose an encoder, run it in a
  streaming loop, interpret call-relative time, and manage state.
- [Benchmark guide](https://github.com/Limen-Neural/axon-encoder/blob/main/docs/BENCHMARKS.md) — run the included Criterion and
  allocation benches and compare results responsibly.
- `cargo run --example streaming_sensor` — a sensor loop with `TimeCursor` and
  a reusable spike buffer.
- `cargo run --example neuromodulated_encoding` — deterministic streaming rate
  encoding controlled by public neuromodulator gain curves.

## Reusing storage: `encode_into` and `SpikeSink`

`encode` / `encode_step` create a fresh output vector per call; producing
spikes generally allocates storage. For a runtime stepping thousands of
channels, a reusable buffer can avoid those allocations. `encode_into` / `encode_step_into` write into
any `SpikeSink` you own instead:

```rust
use axon_encoder::prelude::*;

fn main() {
    let mut encoder = DeltaEncoder::try_new(0.1, 3).expect("valid DeltaEncoder");
    let mut buffer: Vec<SpikeEvent> = Vec::new();

    for step in [[0.5, 0.0, 0.0], [0.5, 0.9, 0.0]] {
        buffer.clear(); // keeps the capacity, drops last step's spikes
        encoder.encode_step_into(&step, &mut buffer);
        println!("{} spikes", buffer.len());
    }
}
```

The returning path (`encode`), step path (`encode_step`), and reusable path
(`encode_into` / `encode_step_into`) preserve the corresponding spikes, order,
and state advancement. Warm reusable path zero-allocation claims apply only to
rows reporting zero in `cargo bench --bench allocations`, for the measured
fixture and scale. See [measured coverage and local regression procedure](https://github.com/Limen-Neural/axon-encoder/blob/main/REVIEW.md#measured-encoder-coverage)
for the matrix, warm-up details, and separate timing/allocation comparisons.
The historical Rust 1.98.1 allocation report, before the cold-call rows were
added, recorded zero
allocations and zero bytes for all 36 reusable rows, including the Delta
modulated smoke rows; no reusable path exception was observed. The current
harness emits 103 rows, including 42 reusable rows, with fresh Temporal and
Predictive first-step measurements included. Unexpected
allocations should be documented here and in REVIEW.md with a separate issue.

`Vec<SpikeEvent>` and
`EncodedOutput` implement `SpikeSink` out of the box; a downstream event
buffer, ring queue, or hardware adapter implements the one-method trait itself,
so no `Vec<SpikeEvent>` is ever built — it keeps spikes in whatever form it
already wants:

```rust
use axon_encoder::prelude::*;

struct EventQueue {
    events: Vec<(u16, u64)>,
}

impl SpikeSink for EventQueue {
    fn push(&mut self, event: SpikeEvent) {
        self.events.push((event.channel, event.timestamp.ticks()));
    }

    fn reserve(&mut self, additional: usize) {
        self.events.reserve(additional);
    }
}
```

`SpikeSink` has a third, optional method — `extend_from_slice` — which defaults
to `push` in a loop. Override it when your sink can take a slice more cheaply
than repeated pushes; encoders deliver spikes through it in fixed-size runs, so
writing through a trait object costs one virtual call per run rather than per
spike.

Encoders **append** to a sink and never clear it, so the caller decides where
step boundaries are. The trait is object-safe, so `&mut dyn Encoder` and
`&mut dyn ModulatedEncoder` still work; `ModulatedEncoder` has the matching
`encode_with_gains_into` / `encode_with_modulators_into`. `PoissonEncoder` is
a documented exception — it does not implement `Encoder`. See
`cargo run --example encode_into_sink`.

## Output and configuration ownership

`EncodedOutput` is deliberately small and framework-agnostic: it carries the
emitted `spikes` and, for embedding-producing encoders, an optional dense
`embeddings` vector. Source identifiers, biological state, tracing data, and
other domain-specific telemetry belong in downstream adapters rather than the
core encoding result.

Each concrete encoder owns its configuration through its constructor
parameters (and, where applicable, a focused encoder-specific config such as
`EmbeddingEncoderConfig`). There is no shared `EncoderConfig`; this avoids
forcing unrelated algorithms into one oversized configuration object.

## Spike time semantics

Every encoder here shares **one time model**, so a consumer can integrate any of
them — or a `&mut dyn Encoder` — without special cases:

> A `SpikeEvent::timestamp` is a `TickOffset`: a count of encoder **ticks**
> measured from the start of the `encode` / `encode_step` call that emitted it.

Timestamps are **call-relative**. They are never absolute and never wall-clock,
because this crate owns no clock and no scheduler. The caller keeps absolute
time in a `TimeCursor` and advances it once per call:

```rust
use axon_encoder::prelude::*;

fn main() -> Result<(), EncoderError> {
    let mut encoder = LatencyEncoder::try_new(9, (0.0, 1.0))?;
    let mut cursor = TimeCursor::new(encoder.time_model());

    for _ in 0..3 {
        let output = encoder.encode_step(&[0.9, 0.1]);
        for spike in &output.spikes {
            // Absolute tick on your timeline; absolute_nanos(..) when a
            // Timebase is available.
            let _tick = cursor.absolute(spike.timestamp);
        }
        cursor.advance(); // by time_model().step_ticks()
    }
    Ok(())
}
```

`Encoder::time_model()` reports the three things a consumer needs:

| | Meaning |
| --- | --- |
| `step_ticks()` | How far your origin advances per call |
| `span_ticks()` | Exclusive bound on offsets a single call can emit |
| `timebase()` | Physical duration of one tick, when the encoder knows it |

Per encoder:

| Encoder | `step_ticks` | `span_ticks` | `timebase` |
| --- | --- | --- | --- |
| `RateEncoder` | 1 | 1 | `dt_seconds` |
| `LatencyEncoder` | `max_latency + 1` | `max_latency + 1` | none |
| `PhaseEncoder` | 1 | `cycle_steps` | none |
| `PopulationEncoder`, `DirectionalPopulationEncoder`, `DeltaEncoder`, `DerivativeEncoder`, `BaselineHoldTernaryEncoder`, `TemporalEncoder`, `PredictiveEncoder`, `EmbeddingRateEncoder` | 1 | 1 | none |

**Batch versus streaming.** Both modes follow the same rule, once per call —
`encode` is not a longer window than `encode_step`. `PhaseEncoder` advances its
oscillation by one tick in either mode; the stateful encoders update history in
either mode; `LatencyEncoder` is stateless, so the two are identical.

**Ordering.** Within one `spikes` slice: channel IDs are non-decreasing, offsets
are non-decreasing within a channel, and repeated spikes from one channel at one
offset (a `RateEncoder` burst) are contiguous and mutually unordered — the run
length is a spike *count*, not a sequence. Note this is channel-major, not
globally time-sorted: sort by `timestamp` if you need a chronological stream.

`PhaseEncoder` is the one encoder whose calls overlap (`span_ticks >
step_ticks`), since a call can place a spike anywhere in the ongoing cycle.

Run `cargo run --example spike_timebase` for a worked integration: two encoders,
two cursors, one merged nanosecond-timed stream.

### Decoder contract

The crate ships **no decoder**; the contract a downstream decoder must honour
is locked by [`tests/decode_consistency.rs`](tests/decode_consistency.rs),
with the per-encoder inverse formulas and their collision points in
[`tests/reference_decoders/`](tests/reference_decoders/). In short:

- `LatencyEncoder`: `x̂ = min + (1 - t/L)·span` with `L = max_latency > 0`
  (the span is `L + 1` ticks, the denominator is `L`) — strong input is
  **early**. `max_latency = 0` is valid but non-invertible: every value lands
  on tick 0. Emission is channel-major, so sort by `timestamp` before any
  "first spike wins" logic.
- `PhaseEncoder`: `x̂ = min + ((b + 0.5)/C)·span` — strong input is **late**;
  the polarity is opposite to Latency, so one decoder does not fit both.
  Offsets are call-relative inside an overlapping window: convert through a
  `TimeCursor` before comparing times across calls, and expect the absolute
  chronology to differ from emission order.
- `RateEncoder::encode_step`: `λ̂ = count / elapsed`, within one spike over the
  window while `λΔt ≤ 1024` and no backlog is draining; above the per-step cap
  the emitted count lags the true rate. (Batch `encode` is Bernoulli; see
  "Rate encoder time semantics".)
- `PopulationEncoder`: center of mass over pooled counts. Endpoints are biased
  inward when neighbouring neurons still respond (tuning width wide enough that
  their contribution survives the sum); for narrow widths the neighbours'
  contribution is lost to rounding against the endpoint's `1.0` or underflows
  outright, and the CoM collapses onto the endpoint exactly (see
  `tests/reference_decoders/population.rs`).
- `DirectionalPopulationEncoder`: population-vector decode over pooled counts.
  Sum the unit vectors at each neuron's exported preferred angle, weighting by
  spike count. Decode the resultant angle with `atan2` only when its magnitude
  is well above zero: with no spikes, or with cancelling counts, the heading is
  undefined rather than evidence for any particular direction. The circular mean
  wraps across 0/2π instead of averaging angles linearly (see
  `tests/reference_decoders/directional_population.rs`).

`DirectionalPopulationEncoder` inputs and exported preferred angles are radians
in `[0, 2π)`: zero points east and positive angles rotate counterclockwise.
The angles are evenly spaced, and `preferred_angles_radians()` returns them in
neuron-index order. When several input channels fan out, the same angle sequence
repeats for each channel, so exporters index it by `spike_channel % num_neurons`.

## Buffered streaming

`encode` and `encode_step` hand every call's spikes straight to the caller.
`StreamingEncoder` inverts that: it wraps a borrowed encoder (`&mut dyn Encoder`
works), buffers each call's output in a bounded queue, and delivers whole
batches to a `BatchSink` under an explicit `FlushPolicy` you choose —
`Manual`, `OnCapacity`, or `OnCapacityOrAge`. The queue is hard-bounded: it
holds at most `capacity` spikes plus the one call in flight, and the wrapper
owns neither the encoder nor the delivery target.

Oversized calls may temporarily need more memory than `capacity`; their
staging or held allocation is released after delivery or reset. Call
`flush_into` before dropping the wrapper if pending batches matter: dropping
it cannot deliver them without a sink. After sequence `u64::MAX`, new inputs
return `StreamingError::SequenceExhausted` before reaching the encoder.

Each delivered `SpikeBatch` corresponds to one accepted call and carries that
call's monotonically increasing sequence number and its `origin`, the absolute
tick the call started at. Spike timestamps inside a batch stay the unchanged
call-relative offsets the encoder emitted — they are never rebased onto the
absolute timeline. Absolute time is reconstructed the same way as everywhere
else in the crate, from the batch origin and the untouched offset:

```rust
use axon_encoder::prelude::*;

fn main() -> Result<(), EncoderError> {
    let mut encoder = RateEncoder::try_new(5.0, 100.0, (0.0, 1.0), 0.010)?;
    let mut streaming = StreamingEncoder::try_new(&mut encoder, 32, FlushPolicy::OnCapacity)?;

    let mut absolute_ticks: Vec<u64> = Vec::new();
    let mut sink = |batch: SpikeBatch<'_>| {
        for spike in batch.spikes() {
            // origin is absolute; the offset is left exactly as emitted.
            absolute_ticks.push(batch.origin() + spike.timestamp.ticks());
        }
    };

    for _ in 0..8 {
        streaming.encode_step(&[0.9], &mut sink)?;
    }
    streaming.flush_into(&mut sink); // deliver whatever is still queued
    Ok(())
}
```

The wrapper reads no clock: `OnCapacityOrAge` measures age in encoder ticks, so
a real-time deadline stays in caller code (check `pending_age_ticks()` or your
own timer, then call `flush_into` when you decide). `StreamingEncoder` does not
implement `Encoder`, because deferred, policy-driven delivery cannot honor the
trait's per-call output contract. See
`cargo run --example streaming_encoder`.

## Migrating from 0.4

The 0.5 line removes public placeholders that had no authoritative consumer:

- **`EncoderConfig` was removed.** Configure each encoder through its own
  constructor parameters or focused config type. The former 256-channel
  defaults did not control the concrete encoders.
- **`EncodingMetadata` and `EncodedOutput::metadata` were removed.** The type
  was empty, so it provided no stable semantics. Keep application or
  framework-specific telemetry in a downstream adapter. Common timebase
  semantics are handled by the explicit time types introduced in
  [issue #62](https://github.com/Limen-Neural/axon-encoder/issues/62), rather
  than a catch-all metadata bag.
- **`EncodedOutput::embeddings` remains.** It is an optional dense-vector slot
  for custom encoders and downstream adapters. `EmbeddingRateEncoder` no
  longer normalizes its input or populates this field; its standardized output
  contains spikes and leaves `embeddings` as `None`.

Additional breaking changes in the 0.5 line:

1. **`SpikeEvent::timestamp` is now `TickOffset`, not `u64`.** The type converts
   both ways and compares against `u64`, so reads like
   `assert_eq!(spike.timestamp, 5)` and `spike.timestamp <= other` still work.
   Construction sites need `SpikeEvent::new(channel, 5u64, true)`,
   `SpikeEvent::at_step_start(channel, true)`, or `TickOffset::new(5)` in the
   struct literal; use `spike.timestamp.ticks()` where a raw `u64` is required.
   The serde representation is unchanged — `TickOffset` is `#[serde(transparent)]`,
   so 0.4 payloads still deserialize.
2. **`PhaseEncoder` emits call-relative offsets.** It previously emitted
   `current_phase + phase_offset`, an absolute value that no other encoder used.
   The old number is `cursor.absolute(spike.timestamp)`, or
   `phase_before_the_call + spike.timestamp.ticks()` if you track the
   oscillation yourself; cycle position stays `absolute % cycle_steps`.
   Capture `current_phase()` **before** the emitting call — every encode call
   advances it afterward, so a read taken after the call is one tick ahead.

Two smaller behavior changes, both in service of making `span_ticks()` a hard
bound rather than an advisory one:

- A neuromodulated `latency_scale` above `1.0` no longer stretches spikes past
  `max_latency`. Latency gains still shorten the window.
- `LatencyEncoder::try_new` rejects `max_latency == u64::MAX` with
  `EncoderError::WindowTooLarge`, since the presentation window is
  `max_latency + 1` ticks and that value has no representable window. The
  `serde` `Deserialize` impl routes through `try_new`, so a 0.4 payload
  persisted with that `max_latency` now fails to load rather than round-tripping.

`Encoder::time_model()` has a default implementation, so out-of-crate `Encoder`
impls keep compiling and inherit `TimeModel::INSTANT`.

### Rate encoder time semantics

`RateEncoder` treats `base_rate` and `max_rate` as firing rates in **hertz**.
Prefer `RateEncoder::try_new(base_rate_hz, max_rate_hz, range, dt_seconds)` so the
sampling interval is explicit (finite and strictly positive). The two modes are
different generative models with different decoders:

| Mode | Model | Mean spikes per call | Decoder for `n` spikes over `N` calls |
| --- | --- | --- | --- |
| `encode` (batch) | Bernoulli, `p = 1 - exp(-λΔt)`, at most one spike per channel per call | `1 - exp(-λΔt)` (saturates at 1) | `λ̂ = -ln(1 - n/N) / Δt` (needs `n < N`; at saturation `n = N` the rate is unbounded) — naive `n/(N·Δt)` under-reads (≈0.79 λ at `λΔt = 0.5`) |
| `encode_step` (streaming) | deterministic integrate-and-fire, `phase += λΔt`, bursts allowed (≤ 1024 per step, remainder queued) | long-run average `λΔt` for a constant rate with no cap, backlog, or phase reset; individual calls emit integer counts that can differ | `λ̂ = n / (N·Δt)`, within `1/(N·Δt)` Hz when `λΔt ≤ 1024` and there is no queued-spike backlog or phase reset during the measurement window |

Draining queued spikes from earlier capped steps does not satisfy the streaming
estimator bound, even when the current `λΔt ≤ 1024`.

In streaming mode the increment is computed in `f64` from the shortest
round-tripping decimal of `dt_seconds`, not from the plainly widened `f32`
(`0.01f32` widens to `0.0099999997…`, so the f64 product of the widened
operands for `100 Hz × 0.01` is `0.99999998` and would miss the first step;
the f32 × f32 product itself rounds to exactly `1.0`). Decimal `dt` values whose
product with the rate is an exact `f64` integer (`100 × 0.01`, `10 × 0.1`) fire
on time; products that are not exactly representable in `f64` (`100 × 0.29 =
28.999999999999996`) may land one step late.

`RateEncoder::new(base_rate, max_rate, range)` remains for compatibility and
uses `dt_seconds = 0.1`.

### Constructor errors

Most encoders expose `try_new(...) -> Result<Self, EncoderError>` for invalid
rates, ranges, windows, thresholds, or channel counts. Prefer those over
panicking `new(...)` in libraries and applications. `PredictiveEncoder` is the
exception: its `new(...)` already returns a `Result`.

### Embedding-driven encoding

`EmbeddingRateEncoder` is a general-purpose integrate-and-fire `Encoder`: it
accumulates each call's input into a persistent per-channel membrane
potential and fires whenever a channel crosses `config.v_th`, so it fits any
fixed-width numeric vector — not just embeddings.

```rust
use axon_encoder::prelude::*;

fn main() -> Result<(), EncoderError> {
    let drive = [0.2_f32, 0.9, 0.5];
    let mut encoder = EmbeddingRateEncoder::try_new(drive.len(), EmbeddingEncoderConfig {
        v_th: 0.4,
    })?;

    for _ in 0..3 {
        let output = encoder.encode(&drive);
        println!("{} channels fired", output.spikes.len());
    }

    encoder.reset(); // zero the membrane potentials before reusing the encoder
    Ok(())
}
```

**Migrating from `forward` / `EncoderState` (0.4, removed in 0.5).** 0.4
threaded state explicitly and normalized a fixed embedding vector once at
construction:

```text
let enc = EmbeddingRateEncoder::new(&embeddings, config);
let (out, next) = enc.forward(&EncoderState::new_zeros(embeddings.len()));
```

0.5 owns its membrane state internally and takes the drive vector as
`encode`'s input, matching every other `Encoder` in the crate:

```text
let mut enc = EmbeddingRateEncoder::try_new(embeddings.len(), config)?;
let out = enc.encode(&embeddings);
```

The built-in min-max normalization is also removed, since it was a hidden
construction-time transform whose result depended on the full embedding
distribution rather than on any one call's input. Callers that relied on it
should normalize before calling `encode`, using the former formula
`(x - min) / (max - min + 1e-5)`.

## NIR export (optional)

NIR (Neuromorphic Intermediate Representation) is a framework-agnostic graph
format for spiking networks. The opt-in `nir` feature exports an encoder's
**static parameters** as a `nir-rs` graph, so a downstream tool can read the
encoding front-end configuration in a standard form.

This is an **export of parameters, not of data**. What leaves the crate at
runtime is still `SpikeEvent` values on a caller-owned `TimeCursor` timeline;
the `nir` feature adds a projection of an encoder's configuration and never
touches that contract.

The `nir` feature is available from 0.7.0. If you are on an older release, upgrade to 0.7; depending on the repository's default branch will select that branch's current code, not an older release.

```toml
[dependencies]
axon-encoder = { version = "0.7", features = ["nir"] }
```

```rust
use axon_encoder::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let encoder = EmbeddingRateEncoder::try_new(2, EmbeddingEncoderConfig { v_th: 0.4 })?;

    // `input` -> `encoder` -> `output`, carrying the encoder's parameters.
    let graph = encoder.to_nir(2)?;
    graph.validate_structure()?;
    Ok(())
}
```

Only encoders with a defensible NIR representation are mapped. `EmbeddingRateEncoder`
is an integrate-and-fire neuron, so it exports as a NIR `IF` node whose
`v_threshold` is `config.v_th`. Rate, latency, phase, population, directional
population, temporal,
predictive, derivative, delta, baseline-hold, and Poisson encoding all depend on
analog-to-spike semantics that NIR has no node for; they are deliberately not
mapped rather than approximated. See the `nir` module docs for the per-encoder
audit and the documented deviations (discrete per-call time, soft reset).

Exported graphs record provenance under the `axon_encoder.` metadata key prefix
(`axon_encoder.encoder`, `axon_encoder.channels`, and so on), so a consumer can
tell an exported parameter graph from a hand-authored network.

### Writing a `.nir` file

`axon-encoder` has no HDF5 dependency: `nir-rs` owns the wire format, and its
own `hdf5` feature is what serializes. Enable it in your dependency and Cargo
unifies the features:

```toml
[dependencies]
axon-encoder = { version = "0.7", features = ["nir"] }
nir-rs = { version = "0.4", features = ["hdf5"] }
```

```rust
use axon_encoder::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let encoder = EmbeddingRateEncoder::try_new(2, EmbeddingEncoderConfig { v_th: 0.4 })?;
    encoder.write_nir(std::env::temp_dir().join("encoder.nir"), 2)?;
    Ok(())
}
```

Without `nir-rs`'s `hdf5` feature, `write_nir` returns an error wrapping
`nir_rs::NirError::Unimplemented` rather than silently doing nothing. See
`cargo run --example nir_export --features nir` for a runnable walkthrough.

Acceptance by an independent consumer is a documented manual gate, not a CI
step: the repository runs no Python. The gate has been performed for the current
mapping — an exported graph was written through `nir-rs` 0.4.5 and loaded with
the reference implementation, Python `nir` 1.0.8, which read back the `input`,
`encoder`, and `output` nodes, both edges, the `IF` parameters, and the
provenance metadata. To repeat it when a mapping changes, write a graph and load
it with `nir.read(...)` (`pip install "nir==1.0.8"`).

Serializing and reloading preserves graph semantics: node names and types,
ordered edges, parameter values, and metadata. Node *insertion order* is not
preserved by the HDF5 round-trip, so look nodes up by name.

## Features

- **Encoders** for different signal structures:
  - **`RateEncoder`** — spike *rate* tracks input magnitude
  - **`DerivativeEncoder`** — fires on *change* (jumps / drops)
  - **`TemporalEncoder`** — dual-window *change detector* (recent 3-sample mean vs the 3 before); not a timing code
  - **`PopulationEncoder`** — value distributed across a *population* of units
  - **`DirectionalPopulationEncoder`** — angle in radians distributed across a
    ring of direction-tuned units, with exportable preferred angles
  - **`DeltaEncoder`** — spike when the signal moves by a threshold
  - **`BaselineHoldTernaryEncoder`** — signed baseline-hold ternary events
    (Corinth telemetry semantics; baseline updates only on crossings)
  - **`LatencyEncoder`** — stronger input → earlier spike in a window
  - **`PoissonEncoder`** — Poisson-process style sampling
  - **`EmbeddingRateEncoder`** — general-purpose integrate-and-fire over a
    fixed-width numeric vector
- **`Encoder` / `ModulatedEncoder` traits** — plug in custom encoders or apply
  gain scales (`EncodingGains`) without owning a full neuromodulator runtime
- **`SpikeSink` + `encode_into`** — write spikes into caller-owned storage and
  reuse one buffer across steps, or translate straight into your own event type
- **Optional `ndarray` helpers** — `NdarrayEncoderExt` for view-based batch input
- **Small dependency surface** — easy to embed in larger systems

## Randomness (stochastic encoders)

`RateEncoder`, `PopulationEncoder`, `DirectionalPopulationEncoder`, and
`PoissonEncoder` sample unit floats in `[0, 1)` via `axon_encoder::rng`:

- **Default:** their unseeded encoding methods use a thread-local `rand`
  generator (not reproducible across runs).
- **Reproducible runs:** use each encoder's seeded `encode_with_rng` /
  `encode_step_with_rng` method where available, with a seeded RNG (for example
  `rand::rngs::StdRng`); internally they sample through
  `gen_unit_f32_with_rng(&mut rng)`.
- For **encoding only** — not cryptographic use.

## WebAssembly

Consumers targeting browsers, Web Workers, or supported Node.js hosts (Node.js
19+) on `wasm32-unknown-unknown` must enable the `wasm-js` feature to select
`getrandom`'s supported `wasm_js` backend:

```toml
[dependencies]
axon-encoder = { version = "0.7", features = ["wasm-js"] }
```

The feature is opt-in because `wasm32-unknown-unknown` also supports non-JS and
non-Web runtimes where a JavaScript backend is unavailable. Leave `wasm-js`
disabled for those targets and select a randomness backend appropriate to the
runtime at the final binary or application layer.

## Examples

Clone the repository and run:

```bash
cargo run --example rate_encoding
cargo run --example delta_encoding
cargo run --example embedding_encoding
cargo run --example spike_timebase
cargo run --example encode_into_sink
cargo run --example streaming_encoder
cargo run --example ndarray_encoding --features ndarray
```

Other examples live under `examples/` (latency, population, temporal,
predictive, gain-adapter patterns, and more).

## What this crate is (and is not)

### In scope

- Sensory / signal → spike encoding algorithms
- Deterministic and stochastic encoding pipelines
- Generic gain controls (`EncodingGains`, gain curves) used only for scaling
  rate, threshold, latency, or sensitivity at encode time

### Out of scope

- Full SNN simulation, network topology, or synaptic plasticity (STDP)
- Long-horizon biological neuromodulator *dynamics* or reward loops (this crate
  only provides encoding-local gain helpers)
- FPGA / ASIC / GPU device bindings

The library is intentionally unopinionated about which simulator or hardware
stack you plug the spikes into.

## Contributing

Issues and pull requests are welcome—new encoders, fixes, and docs improvements
alike. Development notes and CI conventions live in the repository
(`REVIEW.md`, `.github/`).

The `.devcontainer/` configuration is available for VS Code Dev Containers
and Codespaces contributor workflows. It is an editor development environment,
not a published or supported distribution artifact; consumers should use the
crate from Cargo as described in [Installation](#installation).

## License

Dual-licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE-2.0](LICENSE-APACHE-2.0) or
  <http://www.apache.org/licenses/LICENSE-2.0>)
- MIT License ([LICENSE-MIT](LICENSE-MIT) or
  <http://opensource.org/licenses/MIT>)

at your option.

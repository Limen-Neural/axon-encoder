//! # axon-encoder
//!
//! Flexible sensory encoding for spiking neural networks: continuous signals
//! in, spike events out. Optional [`EncodingGains`] scale rate / threshold /
//! latency / sensitivity without requiring an external neuromodulator runtime.
//!
//! ## Spike time contract
//!
//! Every encoder here shares one time model: a [`SpikeEvent::timestamp`] is a
//! [`TickOffset`] — encoder ticks counted **from the start of the call that
//! emitted it**. Timestamps are call-relative, so this crate never owns a clock
//! or a scheduler; the caller keeps absolute time with a [`TimeCursor`] and
//! advances it by [`TimeModel::step_ticks`] per call. Encoders configured in
//! physical units also report a [`Timebase`], the duration of one tick.
//!
//! ```rust
//! use axon_encoder::prelude::*;
//! # fn main() -> Result<(), EncoderError> {
//! let mut encoder = LatencyEncoder::try_new(9, (0.0, 1.0))?;
//! let mut cursor = TimeCursor::new(encoder.time_model());
//!
//! let first = encoder.encode(&[1.0, 0.0]);
//! assert_eq!(first.spikes[0].timestamp, 0); // strong input → early
//! assert_eq!(first.spikes[1].timestamp, 9); // weak input → late
//! cursor.advance();
//!
//! let second = encoder.encode(&[1.0, 0.0]);
//! // Offsets repeat per call; absolute time does not.
//! assert_eq!(second.spikes[0].timestamp, 0);
//! assert_eq!(cursor.absolute(second.spikes[0].timestamp), 10);
//! # Ok(())
//! # }
//! ```
//!
//! See the [`time`] module for the full contract: batch versus streaming, spike
//! ordering, and conversion guidance for simulators and hardware adapters.
//!
//! ## Serde checkpoints
//!
//! The optional `serde` feature round-trips encoder **configuration and live
//! mutable state** where applicable. A lossless checkpoint taken mid-stream
//! resumes deterministic [`encode_step`] paths exactly: the restored encoder
//! emits the same spikes on the remaining inputs and finishes in the same
//! state. Live state is always finite because stateful encoders
//! ([`DeltaEncoder`], [`DerivativeEncoder`],
//! [`TemporalEncoder`], [`PredictiveEncoder`], [`BaselineHoldTernaryEncoder`],
//! [`EmbeddingRateEncoder`]) skip a
//! `NaN`/`±inf` sample at encode time: nothing is stored, no spike fires, and
//! the next finite sample behaves as if the non-finite step never happened.
//! JSON has no NaN/Inf (`serde_json` writes `null`), and deserialize rejects a
//! hand-built payload containing one.
//!
//! The crate has no runtime format dependency. `serde_json` is a dev-dependency
//! used for checkpoint continuation and compatibility tests. RON is exercised
//! only for non-finite rejection, not for replay or wire compatibility.
//!
//! JSON is the supported checkpoint format. Binary formats such as bincode
//! are not a supported portable interchange. Named-field JSON readers ignore
//! unknown fields and do not preserve them on reserialization. Omitted optional
//! fields such as [`EncodedOutput::embeddings`] and the four
//! [`ModulatorGainCurves`](modulators::ModulatorGainCurves) fields deserialize as
//! `None`; fields without a default remain required.
//!
//! [`CHECKPOINT_SCHEMA_VERSION`] is a best-effort marker that applications can
//! record alongside their payloads. It is not written or checked by an
//! encoder's serde implementation, and individual types can evolve
//! independently. Unwrapped historical JSON follows the same per-type
//! compatibility rules. The marker does not include RNG state or expand the
//! stochastic replay guarantees described below.
//!
//! Save the caller's [`TimeCursor`] separately to restore absolute time.
//! For example, save a deterministic encoder and its cursor after one call:
//!
//! ```rust
//! # #[cfg(feature = "serde")]
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use axon_encoder::prelude::*;
//!
//! let mut live = DeltaEncoder::try_new(0.25, 1)?;
//! let mut cursor = TimeCursor::new(live.time_model());
//! live.encode_step(&[0.5]);
//! cursor.advance();
//!
//! let checkpoint = serde_json::to_string(&(&live, &cursor))?;
//! let (mut restored, restored_cursor): (DeltaEncoder, TimeCursor) =
//!     serde_json::from_str(&checkpoint)?;
//! let next = restored.encode_step(&[0.0]);
//! assert_eq!(next, live.encode_step(&[0.0]));
//! assert_eq!(restored_cursor.absolute(next.spikes[0].timestamp), 1);
//! # Ok(())
//! # }
//! # #[cfg(not(feature = "serde"))]
//! # fn main() {}
//! ```
//!
//! Checkpoints are Rust type state, not a stable cross-version or cross-language
//! interchange format. The optional `nir` feature exports static parameters,
//! not live state. The old generic `EncoderConfig` was removed; configure the
//! concrete encoder instead. Built-in encoders leave [`EncodedOutput::embeddings`]
//! as `None` (`null` in JSON), and `metadata` is no longer a field. Spikes stay
//! in channel-major order; sort by timestamp if you need chronological order.
//!
//! ## Reproducible stochastic encoding
//!
//! [`RateEncoder::encode_with_rng`],
//! [`PopulationEncoder::encode_with_rng`],
//! [`DirectionalPopulationEncoder::encode_with_rng`], and
//! [`PoissonEncoder::encode_with_rng`] let callers own the random stream. With
//! the same crate versions, seeded RNG, encoder configuration, and input-call
//! sequence, each method reproduces the same spike sequence. Their default
//! counterparts continue to construct a thread-local generator and remain
//! nondeterministic. `PopulationEncoder`, `DirectionalPopulationEncoder`, and
//! `PoissonEncoder` also expose `encode_step_with_rng`;
//! `RateEncoder::encode_step` needs no RNG because its accumulator-driven
//! streaming path is deterministic.
//!
//! Serde checkpoints do not include caller-owned RNG state, so checkpoint that
//! generator separately when replay must cross a process boundary. Exact
//! seeded streams are not guaranteed across crate or RNG-version upgrades:
//! implementations and draw order may change in a future release.
//!
//! [`encode_step`]: Encoder::encode_step
//! [`RateEncoder::encode_with_rng`]: encoders::RateEncoder::encode_with_rng
//! [`DeltaEncoder`]: encoders::DeltaEncoder
//! [`BaselineHoldTernaryEncoder`]: encoders::BaselineHoldTernaryEncoder
//! [`EmbeddingRateEncoder`]: encoder::EmbeddingRateEncoder
//! [`DerivativeEncoder`]: encoders::DerivativeEncoder
//! [`TemporalEncoder`]: encoders::TemporalEncoder
//! [`PredictiveEncoder`]: encoders::PredictiveEncoder
//! [`PopulationEncoder::encode_with_rng`]: encoders::PopulationEncoder::encode_with_rng
//! [`DirectionalPopulationEncoder::encode_with_rng`]: encoders::DirectionalPopulationEncoder::encode_with_rng
//! [`PoissonEncoder::encode_with_rng`]: poisson::PoissonEncoder::encode_with_rng
//!
//! ## Reusing storage
//!
//! `encode` / `encode_step` allocate the `Vec<SpikeEvent>` they return.
//! [`Encoder::encode_into`] / [`Encoder::encode_step_into`] write the same
//! spikes into caller-owned storage instead, so a runtime can refill one buffer
//! forever — or translate spikes straight into its own event type by
//! implementing [`SpikeSink`]. See the [`sink`] module.
//!
//! [`SpikeEvent::timestamp`]: types::SpikeEvent::timestamp
//! [`TickOffset`]: time::TickOffset
//! [`TimeCursor`]: time::TimeCursor
//! [`TimeModel::step_ticks`]: time::TimeModel::step_ticks
//! [`Timebase`]: time::Timebase

pub mod encoder;
pub mod encoders;
pub mod error;
pub mod modulators;
#[cfg(feature = "ndarray")]
pub mod ndarray_ext;
#[cfg(feature = "nir")]
pub mod nir;
pub mod poisson;
pub mod rng;
pub mod sink;
pub mod streaming;
pub mod time;
pub mod types;

pub use error::EncoderError;
pub use error::StreamingError;
#[cfg(feature = "ndarray")]
pub use ndarray_ext::NdarrayEncoderExt;
pub use sink::SpikeSink;

/// Best-effort schema marker for the named JSON checkpoint policy.
///
/// Applications can store the marker in their own checkpoint envelope or
/// alongside the payload. Axon Encoder never inserts or validates it during
/// serialization, and each persisted type has its own compatibility rules.
/// This marker is independent of the crate's package version.
pub const CHECKPOINT_SCHEMA_VERSION: u32 = 1;

pub mod prelude {
    pub use crate::Encoder;
    pub use crate::ModulatedEncoder;
    pub use crate::encoder::{EmbeddingEncoderConfig, EmbeddingRateEncoder};
    pub use crate::encoders::*;
    pub use crate::error::*;
    pub use crate::modulators::*;
    #[cfg(feature = "ndarray")]
    pub use crate::ndarray_ext::NdarrayEncoderExt;
    #[cfg(feature = "nir")]
    pub use crate::nir::*;
    pub use crate::poisson::*;
    pub use crate::sink::*;
    pub use crate::streaming::*;
    pub use crate::time::*;
    pub use crate::types::*;
}

use modulators::{EncodingGains, NeuroModulators, NeuromodulatorGainCurves};
use time::TimeModel;
use types::EncodedOutput;

/// Moves an owned output's spikes into `sink`.
///
/// Backs the default `encode_*_into` implementations: correct for any encoder,
/// but it still allocates the intermediate `EncodedOutput`. Every [`Encoder`]
/// in this crate overrides those methods to write into the sink directly.
/// (`PoissonEncoder` implements no `Encoder` path at all, so it has nothing
/// to override — see its own docs.)
fn drain_spikes_into(output: EncodedOutput, sink: &mut dyn SpikeSink) {
    sink.reserve(output.spikes.len());
    sink.extend_from_slice(&output.spikes);
}

/// Encoders that can apply neuromodulator-driven gain curves.
///
/// Object-safe so callers can use `&mut dyn ModulatedEncoder` when the concrete
/// encoder type is not known at compile time. Implementations map the relevant
/// component of [`EncodingGains`] to encoder-specific scaling; public modulator
/// helpers are provided once here.
///
/// Call `encode_with_modulators` / `encode_step_with_modulators` on this
/// trait (the prelude re-exports it). Concrete encoder types do not wrap those
/// methods inherently.
///
/// # Examples
///
/// Prefer the **streaming** path for doctests: batch `encode_with_modulators` is
/// stochastic, while `encode_step_with_modulators` on rate encoders is deterministic.
///
/// ```rust
/// use axon_encoder::prelude::*;
/// # fn main() -> Result<(), EncoderError> {
/// let mut enc = RateEncoder::try_new(0.0, 100.0, (0.0, 1.0), 0.01)?;
/// let mods = NeuroModulators {
///     dopamine: 1.0,
///     ..Default::default()
/// };
/// let curves = NeuromodulatorGainCurves {
///     dopamine: ModulatorGainCurves {
///         firing_rate: Some(GainCurve::new((0.0, 1.0), (1.0, 2.0))),
///         ..Default::default()
///     },
///     ..Default::default()
/// };
/// // Accumulates rate_hz * dt; at unit input with elevated gain, a spike fires soon.
/// let mut saw_spike = false;
/// for _ in 0..20 {
///     if !enc
///         .encode_step_with_modulators(&[1.0], &mods, &curves)
///         .spikes
///         .is_empty()
///     {
///         saw_spike = true;
///         break;
///     }
/// }
/// assert!(saw_spike);
/// # Ok(())
/// # }
/// ```
pub trait ModulatedEncoder: Encoder {
    /// Encodes input using already evaluated encoding gains.
    ///
    /// Implementations must sanitize `gains` (or the component they use) before
    /// applying them.
    fn encode_with_gains(&mut self, input: &[f32], gains: EncodingGains) -> EncodedOutput;

    /// Encodes one streaming step using already evaluated encoding gains.
    ///
    /// Stateful encoders should override this when streaming requires distinct
    /// state handling from the batch path.
    fn encode_step_with_gains(&mut self, input: &[f32], gains: EncodingGains) -> EncodedOutput {
        self.encode_with_gains(input, gains)
    }

    /// Gain-scaled [`encode_with_gains`](Self::encode_with_gains) that writes
    /// into a caller-owned [`SpikeSink`].
    ///
    /// Same spikes as `encode_with_gains`, appended to `sink` instead of
    /// returned in a freshly allocated [`EncodedOutput`]. The default delegates
    /// to `encode_with_gains`; encoders in this crate override it to skip that
    /// allocation.
    fn encode_with_gains_into(
        &mut self,
        input: &[f32],
        gains: EncodingGains,
        sink: &mut dyn SpikeSink,
    ) {
        drain_spikes_into(self.encode_with_gains(input, gains), sink);
    }

    /// Streaming counterpart of
    /// [`encode_with_gains_into`](Self::encode_with_gains_into).
    ///
    /// Mirrors [`encode_step_with_gains`](Self::encode_step_with_gains), so an
    /// encoder whose streaming path differs from its batch path must override
    /// this too.
    fn encode_step_with_gains_into(
        &mut self,
        input: &[f32],
        gains: EncodingGains,
        sink: &mut dyn SpikeSink,
    ) {
        drain_spikes_into(self.encode_step_with_gains(input, gains), sink);
    }

    /// Encodes input using neuromodulator-driven gain curves.
    fn encode_with_modulators(
        &mut self,
        input: &[f32],
        modulators: &NeuroModulators,
        gain_curves: &NeuromodulatorGainCurves,
    ) -> EncodedOutput {
        self.encode_with_gains(input, gain_curves.evaluate(modulators))
    }

    /// Encodes one streaming step using neuromodulator-driven gain curves.
    fn encode_step_with_modulators(
        &mut self,
        input: &[f32],
        modulators: &NeuroModulators,
        gain_curves: &NeuromodulatorGainCurves,
    ) -> EncodedOutput {
        self.encode_step_with_gains(input, gain_curves.evaluate(modulators))
    }

    /// Neuromodulated [`encode_with_modulators`](Self::encode_with_modulators)
    /// that writes into a caller-owned [`SpikeSink`].
    ///
    /// # Overriding
    ///
    /// The default delegates to `encode_with_modulators`, so it emits the same
    /// spikes as the returning path no matter which layer an implementation
    /// overrides — including an `encode_with_modulators` override that does
    /// something the gains layer cannot express. It pays for that with the
    /// allocation the sink API exists to avoid: it drains an intermediate
    /// [`EncodedOutput`].
    ///
    /// Override this to skip that allocation. Every encoder in this crate
    /// does, evaluating the curves and delegating to `encode_with_gains_into`,
    /// since here the modulator layer *is* the gains layer. An out-of-crate
    /// encoder that overrides `encode_with_gains_into` for the same reason
    /// wants this override too — without it the neuromodulated sink path stays
    /// correct, but allocates.
    fn encode_with_modulators_into(
        &mut self,
        input: &[f32],
        modulators: &NeuroModulators,
        gain_curves: &NeuromodulatorGainCurves,
        sink: &mut dyn SpikeSink,
    ) {
        drain_spikes_into(
            self.encode_with_modulators(input, modulators, gain_curves),
            sink,
        );
    }

    /// Streaming counterpart of
    /// [`encode_with_modulators_into`](Self::encode_with_modulators_into),
    /// carrying the same overriding rule.
    fn encode_step_with_modulators_into(
        &mut self,
        input: &[f32],
        modulators: &NeuroModulators,
        gain_curves: &NeuromodulatorGainCurves,
        sink: &mut dyn SpikeSink,
    ) {
        drain_spikes_into(
            self.encode_step_with_modulators(input, modulators, gain_curves),
            sink,
        );
    }
}

/// The core trait for all encoders in this crate.
///
/// Encoders convert continuous analog values into discrete spike events for
/// spiking neural networks (SNNs). Two modes are supported:
///
/// - **Batch mode** (`encode`): Process a complete input vector at once.
/// - **Streaming mode** (`encode_step`): Process incrementally, one step at a time.
///
/// Both modes come in two flavors: the ergonomic one that returns an owned
/// [`EncodedOutput`], and the allocation-reusing
/// [`encode_into`](Encoder::encode_into) /
/// [`encode_step_into`](Encoder::encode_step_into) that write into a
/// caller-owned [`SpikeSink`]. They emit identical spikes; pick the second when
/// a per-call allocation matters.
///
/// # Non-finite input
///
/// Built-in encoders never store a non-finite sample. A skipped channel emits
/// no spike and does not consume a history slot. A call still represents a
/// step in time; the caller should advance its clock as usual.
///
/// | Encoder | Handling of a NaN, +∞ or −∞ sample |
/// | --- | --- |
/// | [`BaselineHoldTernaryEncoder`](encoders::BaselineHoldTernaryEncoder), [`DeltaEncoder`](prelude::DeltaEncoder), [`DerivativeEncoder`](prelude::DerivativeEncoder) | Skip; do not seed or update the channel’s baseline or previous value. |
/// | [`EmbeddingRateEncoder`](prelude::EmbeddingRateEncoder), [`PredictiveEncoder`](prelude::PredictiveEncoder), [`TemporalEncoder`](prelude::TemporalEncoder) | Skip; do not integrate, warm up, or update history or prediction. |
/// | [`PhaseEncoder`](encoders::PhaseEncoder) | Skip the channel; the shared background phase still advances. |
/// | [`PopulationEncoder`](encoders::PopulationEncoder) | No spikes from that input channel’s population. |
/// | [`RateEncoder`](encoders::RateEncoder) | Zero new rate drive. A streaming channel can still emit previously queued spikes. |
/// | [`LatencyEncoder`](encoders::LatencyEncoder) | Keep one spike per channel: NaN and −∞ map to the latest tick, +∞ to the earliest. |
/// | [`PoissonEncoder`](poisson::PoissonEncoder) (separate dense API) | Probability input: NaN and −∞ produce zeroes, +∞ produces ones. Non-finite physical rate or step duration produces zeroes. |
///
/// # Time semantics
///
/// Both modes emit call-relative timestamps: a [`SpikeEvent::timestamp`] counts
/// encoder ticks from the start of *that* call, never from an absolute origin.
/// [`time_model`](Encoder::time_model) reports how a call maps onto the caller's
/// timeline — how far the origin advances per call, how far a single call can
/// reach, and how long a tick is in physical units when the encoder knows.
///
/// [`SpikeEvent::timestamp`]: types::SpikeEvent::timestamp
///
/// # Example
///
/// ```rust
/// use axon_encoder::prelude::*;
/// # fn main() -> Result<(), EncoderError> {
///
/// let mut encoder = RateEncoder::try_new(5.0, 50.0, (0.0, 1.0), 0.010)?;
/// let input = [0.25, 0.75, 0.5];
///
/// // Batch encoding
/// let output = encoder.encode(&input);
///
/// // Reset for streaming (if using stateful encoder)
/// encoder.reset();
/// # Ok(())
/// # }
/// ```
pub trait Encoder {
    /// Encodes a slice of analog values into spike events (batch mode).
    fn encode(&mut self, input: &[f32]) -> EncodedOutput;

    /// Encodes a single step incrementally (streaming mode).
    ///
    /// By default, this delegates to `encode()` for stateless encoders.
    /// Stateful encoders should override this to maintain state between calls.
    ///
    /// # Arguments
    ///
    /// * `input` - A slice of analog values to encode
    ///
    /// # Returns
    ///
    /// An `EncodedOutput` containing any spike events generated in this step
    fn encode_step(&mut self, input: &[f32]) -> EncodedOutput {
        self.encode(input)
    }

    /// Encodes a slice into caller-owned storage (batch mode).
    ///
    /// The allocation-reusing counterpart of [`encode`](Encoder::encode): the
    /// same spikes, in the same order, **appended** to `sink` instead of
    /// returned in a freshly allocated [`EncodedOutput`]. A runtime that clears
    /// and refills one buffer per step allocates once rather than once per call.
    ///
    /// `sink` is never cleared, so a caller that wants one step per buffer
    /// clears it first. Only spikes travel this path — see [`SpikeSink`] for
    /// the full contract.
    ///
    /// # Overriding
    ///
    /// The default is correct for any encoder but still allocates: it calls
    /// `encode` and moves the resulting spikes across. Every `Encoder` in this
    /// crate overrides it to write into `sink` directly; an out-of-crate
    /// encoder that cares about allocations should do the same.
    /// (`PoissonEncoder` implements no `Encoder` path at all and is a
    /// documented exception.)
    ///
    /// # Examples
    ///
    /// ```rust
    /// use axon_encoder::prelude::*;
    /// # fn main() -> Result<(), EncoderError> {
    /// let mut encoder = LatencyEncoder::try_new(9, (0.0, 1.0))?;
    /// let mut buffer: Vec<SpikeEvent> = Vec::new();
    ///
    /// encoder.encode_into(&[1.0, 0.0], &mut buffer);
    /// assert_eq!(buffer, encoder.encode(&[1.0, 0.0]).spikes);
    ///
    /// // Reused across steps: clear keeps the capacity the first call bought.
    /// buffer.clear();
    /// encoder.encode_into(&[0.5], &mut buffer);
    /// assert_eq!(buffer.len(), 1);
    /// # Ok(())
    /// # }
    /// ```
    fn encode_into(&mut self, input: &[f32], sink: &mut dyn SpikeSink) {
        drain_spikes_into(self.encode(input), sink);
    }

    /// Encodes a single step into caller-owned storage (streaming mode).
    ///
    /// Stands to [`encode_step`](Encoder::encode_step) exactly as
    /// [`encode_into`](Encoder::encode_into) stands to
    /// [`encode`](Encoder::encode), including the append-don't-clear contract.
    /// A stateful encoder that overrides `encode_step` must override this too,
    /// or the two streaming paths will drift apart.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use axon_encoder::prelude::*;
    /// # fn main() -> Result<(), EncoderError> {
    /// let mut encoder = RateEncoder::try_new(0.0, 10.0, (0.0, 1.0), 0.1)?;
    /// let mut buffer: Vec<SpikeEvent> = Vec::new();
    ///
    /// // One buffer drives the whole stream; state still advances per call.
    /// let mut total = 0;
    /// for _ in 0..4 {
    ///     buffer.clear();
    ///     encoder.encode_step_into(&[1.0], &mut buffer);
    ///     total += buffer.len();
    /// }
    /// assert_eq!(total, 4); // 10 Hz * 0.1 s = one spike per step
    /// # Ok(())
    /// # }
    /// ```
    fn encode_step_into(&mut self, input: &[f32], sink: &mut dyn SpikeSink) {
        drain_spikes_into(self.encode_step(input), sink);
    }

    /// Describes how this encoder places spikes in time.
    ///
    /// Callers use it to drive any encoder — including a `&mut dyn Encoder` —
    /// on one timeline: advance a [`TimeCursor`](time::TimeCursor) by
    /// [`TimeModel::step_ticks`](time::TimeModel::step_ticks) after each call,
    /// and convert offsets with [`TimeModel::timebase`](time::TimeModel::timebase).
    ///
    /// The default is [`TimeModel::INSTANT`](time::TimeModel::INSTANT): one call
    /// is one tick and every spike lands at
    /// [`TickOffset::ZERO`](time::TickOffset::ZERO). Encoders that place spikes
    /// *within* a step (latency, phase) override it.
    ///
    /// **Override this if your encoder emits any offset past tick 0.** The
    /// default exists so pre-0.5 `Encoder` impls keep compiling, but an encoder
    /// that emits later offsets while inheriting it advertises a one-tick span
    /// its own output violates — and consumers that trust
    /// [`span_ticks`](time::TimeModel::span_ticks) will mis-place those spikes.
    /// Nothing catches that at compile time.
    fn time_model(&self) -> TimeModel {
        TimeModel::INSTANT
    }

    /// Resets the encoder to its initial state
    fn reset(&mut self);
}

#[cfg(test)]
mod tests {
    #[test]
    fn test_lib_prelude_imports() {
        use crate::prelude::*;
        let _ = EncodedOutput::new();
    }

    /// Guard: `axon-encoder` must not depend on the neuromod crate (#21).
    ///
    /// Uses `cargo metadata` so table syntax, workspace inheritance, rename/
    /// package aliases, and normal/dev/build/target scopes are all covered
    /// without matching description prose.
    #[test]
    fn cargo_toml_has_no_neuromod_crate_dependency() {
        // `CARGO` is always set when this crate is built by cargo (no fallback branch).
        let output = std::process::Command::new(env!("CARGO"))
            .args(["metadata", "--no-deps", "--locked", "--format-version", "1"])
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .output()
            .expect("spawn cargo metadata");
        // Always materialize stderr so a --locked/offline failure is actionable
        // and codecov does not see a cold format arm.
        let metadata_detail = format!(
            "cargo metadata failed (status={:?}): {}",
            output.status.code(),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(output.status.success(), "{metadata_detail}");

        let meta: serde_json::Value =
            serde_json::from_slice(&output.stdout).expect("parse cargo metadata json");
        let packages = meta["packages"].as_array().expect("packages array");
        let deps = packages
            .iter()
            .find(|p| p["name"] == "axon-encoder")
            .expect("axon-encoder package in metadata")["dependencies"]
            .as_array()
            .expect("dependencies array");

        // Collect offenders so a failure names them; build the message on the
        // success path too so codecov patch does not see cold format arms.
        let forbidden: Vec<&serde_json::Value> =
            deps.iter().filter(|d| d["name"] == "neuromod").collect();
        let detail = format!(
            "forbidden neuromod deps (name/kind): {:?}",
            forbidden
                .iter()
                .map(|d| (&d["name"], &d["kind"]))
                .collect::<Vec<_>>()
        );
        assert!(forbidden.is_empty(), "{detail}");
    }

    /// Guard: browser entropy stays explicit and target-specific.
    #[test]
    fn wasm_js_backend_is_opt_in_and_browser_target_only() {
        let output = std::process::Command::new(env!("CARGO"))
            .args(["metadata", "--no-deps", "--locked", "--format-version", "1"])
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .output()
            .expect("spawn cargo metadata");
        let metadata_detail = format!(
            "cargo metadata failed (status={:?}): {}",
            output.status.code(),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(output.status.success(), "{metadata_detail}");

        let meta: serde_json::Value =
            serde_json::from_slice(&output.stdout).expect("parse cargo metadata json");
        let package = meta["packages"]
            .as_array()
            .expect("packages array")
            .iter()
            .find(|p| p["name"] == "axon-encoder")
            .expect("axon-encoder package in metadata");
        assert_eq!(
            package["features"]["wasm-js"],
            serde_json::json!(["dep:getrandom"])
        );

        let getrandom = package["dependencies"]
            .as_array()
            .expect("dependencies array")
            .iter()
            .find(|dependency| dependency["name"] == "getrandom")
            .expect("target-specific getrandom dependency");
        assert!(
            getrandom["optional"]
                .as_bool()
                .expect("getrandom optional boolean")
        );
        assert_eq!(getrandom["features"], serde_json::json!(["wasm_js"]));
        assert_eq!(
            getrandom["target"],
            "cfg(all(target_arch = \"wasm32\", target_os = \"unknown\"))"
        );
    }

    #[test]
    fn test_encoder_default_encode_step_delegates_to_encode() {
        use crate::prelude::*;

        struct PassThrough;
        impl Encoder for PassThrough {
            fn encode(&mut self, input: &[f32]) -> EncodedOutput {
                let mut out = EncodedOutput::new();
                for (i, _value) in input.iter().enumerate() {
                    // Offset 0: the inherited TimeModel::INSTANT spans one tick,
                    // so anything later would break the contract this encoder
                    // silently opts into.
                    out.spikes.push(SpikeEvent::at_step_start(i as u16, true));
                }
                out
            }
            fn reset(&mut self) {}
        }

        let mut enc = PassThrough;
        let out = enc.encode_step(&[1.0, 2.0]);
        assert_eq!(out.spikes.len(), 2);
        // Out-of-crate impls inherit the instant time model without opting in.
        assert_eq!(enc.time_model(), TimeModel::INSTANT);
    }
}

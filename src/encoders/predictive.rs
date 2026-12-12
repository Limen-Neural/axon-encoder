use crate::prelude::*;
use std::collections::VecDeque;
use std::fmt;

/// Errors that can occur when initializing a [`PredictiveEncoder`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PredictiveEncoderError {
    /// `history_depth` was less than 5 (the minimum window used by the predictor).
    HistoryDepthTooSmall,
    /// `num_channels` exceeds the `u16` channel-ID range used when emitting spikes.
    ///
    /// Valid channel indices are `0..=u16::MAX`, so at most `u16::MAX as usize + 1` channels.
    NumChannelsTooLarge,
    /// A deviation threshold was non-finite or negative.
    InvalidDeviationThreshold,
}

impl fmt::Display for PredictiveEncoderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::HistoryDepthTooSmall => write!(f, "history_depth must be at least 5"),
            Self::NumChannelsTooLarge => write!(
                f,
                "num_channels exceeds u16::MAX as usize + 1 (max addressable spike channels)"
            ),
            Self::InvalidDeviationThreshold => {
                write!(f, "deviation_threshold must be finite and non-negative")
            }
        }
    }
}

impl std::error::Error for PredictiveEncoderError {}

impl From<PredictiveEncoderError> for EncoderError {
    fn from(error: PredictiveEncoderError) -> Self {
        match error {
            PredictiveEncoderError::HistoryDepthTooSmall => {
                EncoderError::HistoryDepthTooSmall { minimum: 5 }
            }
            PredictiveEncoderError::NumChannelsTooLarge => EncoderError::NumChannelsTooLarge,
            PredictiveEncoderError::InvalidDeviationThreshold => EncoderError::NonNegativeFinite {
                parameter: "deviation_threshold",
            },
        }
    }
}

/// Encodes based on causal predictive error from expected values.
///
/// This encoder is best understood as an adaptive EWMA anomaly detector with
/// predictive-coding-style signed error spikes. It keeps per-channel history,
/// predicts the next sample from prior samples only, and fires a spike when the
/// signed prediction error is large enough. Positive errors emit
/// `polarity: true`; negative errors emit `polarity: false`.
///
/// # Mathematical Model
///
/// Tracks an exponentially weighted moving average of recent history means per
/// channel. The first five samples are a warm-up period: they update history and
/// initialize the prediction baseline but never emit spikes. After warm-up, each
/// input is evaluated against the predictor state formed before that input is
/// inserted, so the current observation cannot leak into its own prediction.
///
/// ```text
/// if history.len() < 5:
///     push value; initialize prediction when five samples are available; no spike
/// else:
///     prediction = threshold[i]
///     error = value - prediction
///     spike if |error| > threshold, with polarity = error >= 0
///     push value
///     threshold[i] = 0.9 * threshold[i] + 0.1 * mean(history[-5:])
/// ```
///
/// # Non-finite input
///
/// A `NaN` or `±inf` sample is **skipped**: it is not pushed into history,
/// does not count toward warm-up, emits no spike, and does not advance the
/// EWMA prediction. The next finite sample is evaluated against the prediction
/// formed from finite samples only, as if the non-finite step never happened.
/// Without the skip a single `NaN` would poison the EWMA (`0.9 * NaN + ...`)
/// and silence the channel until [`reset`](Encoder::reset). This is the
/// crate-wide rule for stateful encoders (see also [`DerivativeEncoder`] and
/// [`TemporalEncoder`]); constructor and serde validation of non-finite
/// thresholds is unchanged.
///
/// [`DerivativeEncoder`]: crate::encoders::DerivativeEncoder
/// [`TemporalEncoder`]: crate::encoders::TemporalEncoder
///
/// # When to Use
///
/// - Anomaly detection in sensor streams
/// - Learning patterns and detecting deviations
/// - Adaptive encoding that adjusts to baseline activity
///
/// # Parameters
///
/// - `history_depth`: Number of past values to track per channel
/// - `deviation_thresholds`: Vec of (threshold, spike_value) pairs
/// - `num_channels`: Number of input channels
///
/// # Examples
///
/// ```rust
/// use axon_encoder::prelude::*;
/// # fn main() -> Result<(), EncoderError> {
/// let mut enc = PredictiveEncoder::try_new(8, vec![(0.5, 1)], 1)?;
/// // First five samples warm up without spikes.
/// for v in [1.0, 1.0, 1.0, 1.0, 1.0] {
///     assert!(enc.encode_step(&[v]).spikes.is_empty());
/// }
/// // A large jump after warm-up can emit a prediction-error spike.
/// let _ = enc.encode_step(&[3.0]);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct PredictiveEncoder {
    history: Vec<VecDeque<f32>>,
    thresholds: Vec<f32>,
    history_depth: usize,
    deviation_thresholds: Vec<(f32, u16)>,
}

impl PredictiveEncoder {
    /// Creates a new `PredictiveEncoder`.
    ///
    /// Retains the historical `PredictiveEncoderError` surface for source
    /// compatibility. Prefer [`try_new`](Self::try_new) for the unified
    /// [`EncoderError`] type used by other fallible constructors.
    ///
    /// # Errors
    ///
    /// - [`PredictiveEncoderError::HistoryDepthTooSmall`] if `history_depth < 5`
    /// - [`PredictiveEncoderError::NumChannelsTooLarge`] if `num_channels > u16::MAX as usize + 1`
    ///   (spike `channel` IDs are `u16`, so indices must stay in `0..=u16::MAX`)
    /// - [`PredictiveEncoderError::InvalidDeviationThreshold`] if any threshold is
    ///   non-finite or negative
    pub fn new(
        history_depth: usize,
        deviation_thresholds: Vec<(f32, u16)>,
        num_channels: usize,
    ) -> Result<Self, PredictiveEncoderError> {
        Self::try_new(history_depth, deviation_thresholds, num_channels).map_err(
            |error| match error {
                EncoderError::HistoryDepthTooSmall { .. } => {
                    PredictiveEncoderError::HistoryDepthTooSmall
                }
                EncoderError::NumChannelsTooLarge => PredictiveEncoderError::NumChannelsTooLarge,
                EncoderError::NonNegativeFinite {
                    parameter: "deviation_threshold",
                } => PredictiveEncoderError::InvalidDeviationThreshold,
                other => panic!("unexpected EncoderError from PredictiveEncoder::try_new: {other}"),
            },
        )
    }

    /// Creates a new `PredictiveEncoder`, returning the unified [`EncoderError`].
    ///
    /// Prefer this over [`new`](Self::new) when propagating constructor failures
    /// alongside other encoders via `EncoderError`. Each `deviation_threshold`
    /// must be finite and non-negative (same rule as
    /// [`TemporalEncoder::try_new`](crate::encoders::TemporalEncoder::try_new)).
    pub fn try_new(
        history_depth: usize,
        deviation_thresholds: Vec<(f32, u16)>,
        num_channels: usize,
    ) -> Result<Self, EncoderError> {
        if history_depth < 5 {
            return Err(EncoderError::HistoryDepthTooSmall { minimum: 5 });
        }
        for &(threshold, _) in &deviation_thresholds {
            crate::error::validate_non_negative_finite("deviation_threshold", threshold)?;
        }
        // encode_with_threshold_scale maps channel index → u16 via try_from.
        crate::error::validate_channel_count(num_channels)?;
        Ok(Self {
            // Cloning an empty deque would lose its reserved capacity.
            history: (0..num_channels)
                .map(|_| VecDeque::with_capacity(history_depth))
                .collect(),
            thresholds: vec![0.0; num_channels],
            history_depth,
            deviation_thresholds,
        })
    }

    /// Samples a channel must collect before its prediction means anything.
    ///
    /// `history_depth` is validated against this, so a warmed-up channel can
    /// always supply a full window.
    const WARMUP_SAMPLES: usize = 5;

    /// Spike-emitting core: writes straight into `sink`, allocating nothing.
    ///
    /// Every public encoding path on this encoder routes through here, so the
    /// returning and sink-based APIs cannot drift apart.
    fn encode_with_threshold_scale_into<S: SpikeSink + ?Sized>(
        &mut self,
        input: &[f32],
        threshold_scale: f32,
        sink: &mut S,
    ) {
        for (i, &value) in input.iter().enumerate() {
            if i >= self.history.len() {
                break;
            }
            // Skip rule: a non-finite sample never enters history, the
            // prediction, or the EWMA; it also does not count toward warm-up.
            if !value.is_finite() {
                continue;
            }

            if self.warm_up_channel(i, value) {
                continue;
            }

            let error = value - self.thresholds[i];
            if let Some(spike) = self.deviation_spike(i, error, threshold_scale) {
                sink.push(spike);
            }

            self.advance_channel(i, value);
        }
    }

    /// Collects a channel's first [`Self::WARMUP_SAMPLES`] values, seeding its
    /// prediction once the window fills.
    ///
    /// Returns `true` while the channel is still warming up — the caller has
    /// no prediction to compare against yet, so the step emits nothing.
    fn warm_up_channel(&mut self, channel_idx: usize, value: f32) -> bool {
        let history = &mut self.history[channel_idx];
        if history.len() >= Self::WARMUP_SAMPLES {
            return false;
        }

        // `history_depth >= WARMUP_SAMPLES`, so no eviction can fire here.
        history.push_back(value);
        if history.len() == Self::WARMUP_SAMPLES {
            self.thresholds[channel_idx] = Self::recent_average(&self.history[channel_idx]);
        }

        true
    }

    /// The spike this channel's prediction error earns, if any.
    ///
    /// Scans the configured bands from the end and stops at the first one the
    /// deviation clears; polarity carries the sign of the error. A channel
    /// index past `u16::MAX` has no `SpikeEvent` to name it, so it emits
    /// nothing.
    fn deviation_spike(
        &self,
        channel_idx: usize,
        error: f32,
        threshold_scale: f32,
    ) -> Option<SpikeEvent> {
        let deviation = error.abs();
        for &(threshold, _spike_val) in self.deviation_thresholds.iter().rev() {
            if deviation > (threshold * threshold_scale).max(0.0) {
                let channel = u16::try_from(channel_idx).ok()?;
                return Some(SpikeEvent::at_step_start(channel, error >= 0.0));
            }
        }

        None
    }

    /// Records `value` and eases the channel's prediction toward its recent mean.
    ///
    /// Every input is finite here (the skip rule filtered the rest) and the
    /// mean is computed overflow-safely, so the new EWMA is finite in
    /// practice. The guard is defensive: if it ever were not, the step is
    /// treated as a skip (sample dropped, prediction untouched) so live state
    /// never holds a non-finite value.
    fn advance_channel(&mut self, channel_idx: usize, value: f32) {
        let history = &mut self.history[channel_idx];
        let evicted = if history.len() == self.history_depth {
            history.pop_front()
        } else {
            None
        };
        history.push_back(value);

        let recent_avg = Self::recent_average(&self.history[channel_idx]);
        let next = 0.9 * self.thresholds[channel_idx] + 0.1 * recent_avg;
        if !next.is_finite() {
            let history = &mut self.history[channel_idx];
            history.pop_back();
            if let Some(evicted) = evicted {
                history.push_front(evicted);
            }
            return;
        }
        self.thresholds[channel_idx] = next;
    }

    /// Mean of the newest [`Self::WARMUP_SAMPLES`] samples.
    ///
    /// Only called on a channel holding at least that many, so the divisor is
    /// always the number of values actually summed. The sum is accumulated in
    /// f64 so a window of `f32::MAX` samples cannot overflow to `+inf` on the
    /// way to a mean that is itself representable. For ordinary magnitudes the
    /// result usually rounds to the same f32 as the old direct f32 sum, but it
    /// can differ by one ULP, which may flip a spike sitting exactly on a
    /// deviation-threshold boundary relative to pre-0.6 output.
    fn recent_average(history: &VecDeque<f32>) -> f32 {
        let sum: f64 = history
            .iter()
            .rev()
            .take(Self::WARMUP_SAMPLES)
            .map(|&v| f64::from(v))
            .sum();
        (sum / Self::WARMUP_SAMPLES as f64) as f32
    }

    fn encode_with_threshold_scale(
        &mut self,
        input: &[f32],
        threshold_scale: f32,
    ) -> EncodedOutput {
        let mut output = EncodedOutput::new();
        self.encode_with_threshold_scale_into(input, threshold_scale, &mut output.spikes);
        output
    }

    /// Streaming inputs are truncated to the configured channel count.
    fn clamp_to_channels<'a>(&self, input: &'a [f32]) -> &'a [f32] {
        if input.len() > self.history.len() {
            &input[..self.history.len()]
        } else {
            input
        }
    }
}

impl Encoder for PredictiveEncoder {
    fn encode(&mut self, input: &[f32]) -> EncodedOutput {
        self.encode_with_threshold_scale(input, 1.0)
    }

    fn encode_step(&mut self, input: &[f32]) -> EncodedOutput {
        let safe_input = self.clamp_to_channels(input);
        self.encode_with_threshold_scale(safe_input, 1.0)
    }

    fn encode_into(&mut self, input: &[f32], sink: &mut dyn SpikeSink) {
        crate::sink::through_chunks(sink, |sink| {
            self.encode_with_threshold_scale_into(input, 1.0, sink)
        });
    }

    fn encode_step_into(&mut self, input: &[f32], sink: &mut dyn SpikeSink) {
        let safe_input = self.clamp_to_channels(input);
        crate::sink::through_chunks(sink, |sink| {
            self.encode_with_threshold_scale_into(safe_input, 1.0, sink)
        });
    }

    /// One call is one tick; batch and streaming are identical here.
    ///
    /// A channel emits at most one spike per call, at
    /// [`TickOffset::ZERO`](crate::time::TickOffset::ZERO), with polarity set by
    /// the sign of the prediction error. Ticks are dimensionless: one tick is
    /// one predicted sample.
    fn time_model(&self) -> TimeModel {
        TimeModel::INSTANT
    }

    fn reset(&mut self) {
        for history in self.history.iter_mut() {
            history.clear();
        }
        for threshold in self.thresholds.iter_mut() {
            *threshold = 0.0;
        }
    }
}

impl ModulatedEncoder for PredictiveEncoder {
    fn encode_with_gains(&mut self, input: &[f32], gains: EncodingGains) -> EncodedOutput {
        let safe_input = self.clamp_to_channels(input);
        self.encode_with_threshold_scale(safe_input, gains.sanitize().threshold_scale)
    }

    fn encode_with_gains_into(
        &mut self,
        input: &[f32],
        gains: EncodingGains,
        sink: &mut dyn SpikeSink,
    ) {
        let safe_input = self.clamp_to_channels(input);
        let threshold_scale = gains.sanitize().threshold_scale;
        crate::sink::through_chunks(sink, |sink| {
            self.encode_with_threshold_scale_into(safe_input, threshold_scale, sink)
        });
    }

    /// Mirrors [`encode_step_with_gains`], which this encoder leaves at its
    /// default of [`encode_with_gains`]. Without this the trait default would
    /// build and drain an intermediate `EncodedOutput`, so the streaming
    /// modulated path would allocate on every step.
    ///
    /// [`encode_step_with_gains`]: ModulatedEncoder::encode_step_with_gains
    /// [`encode_with_gains`]: ModulatedEncoder::encode_with_gains
    fn encode_step_with_gains_into(
        &mut self,
        input: &[f32],
        gains: EncodingGains,
        sink: &mut dyn SpikeSink,
    ) {
        self.encode_with_gains_into(input, gains, sink);
    }

    /// Skips the intermediate [`EncodedOutput`] the trait default builds.
    ///
    /// The default mirrors the returning [`encode_with_modulators`], which
    /// allocates. This encoder's modulator layer *is* its gains layer, so it
    /// can evaluate the curves and write straight into `sink`.
    ///
    /// [`encode_with_modulators`]: ModulatedEncoder::encode_with_modulators
    fn encode_with_modulators_into(
        &mut self,
        input: &[f32],
        modulators: &NeuroModulators,
        gain_curves: &NeuromodulatorGainCurves,
        sink: &mut dyn SpikeSink,
    ) {
        self.encode_with_gains_into(input, gain_curves.evaluate(modulators), sink);
    }

    /// Streaming counterpart of [`encode_with_modulators_into`], allocation-free
    /// for the same reason.
    ///
    /// [`encode_with_modulators_into`]: ModulatedEncoder::encode_with_modulators_into
    fn encode_step_with_modulators_into(
        &mut self,
        input: &[f32],
        modulators: &NeuroModulators,
        gain_curves: &NeuromodulatorGainCurves,
        sink: &mut dyn SpikeSink,
    ) {
        self.encode_step_with_gains_into(input, gain_curves.evaluate(modulators), sink);
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for PredictiveEncoder {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        use std::collections::VecDeque;

        #[derive(serde::Deserialize)]
        struct Helper {
            history: Vec<VecDeque<f32>>,
            thresholds: Vec<f32>,
            history_depth: usize,
            deviation_thresholds: Vec<(f32, u16)>,
        }

        let helper = Helper::deserialize(deserializer)?;
        validate_restored_shape(
            helper.history.len(),
            helper.thresholds.len(),
            helper.history_depth,
        )
        .map_err(serde::de::Error::custom)?;
        validate_restored_values(
            &helper.history,
            &helper.thresholds,
            helper.history_depth,
            &helper.deviation_thresholds,
        )
        .map_err(serde::de::Error::custom)?;

        Ok(Self {
            history: helper.history,
            thresholds: helper.thresholds,
            history_depth: helper.history_depth,
            deviation_thresholds: helper.deviation_thresholds,
        })
    }
}

/// Shape checks for a restored checkpoint: channel-count agreement, the u16
/// channel-ID ceiling, and the minimum `history_depth` (all mirror `new()`).
#[cfg(feature = "serde")]
fn validate_restored_shape(
    history_len: usize,
    thresholds_len: usize,
    history_depth: usize,
) -> Result<(), String> {
    if history_len != thresholds_len {
        return Err(format!(
            "mismatched history length ({history_len}) and thresholds length ({thresholds_len})"
        ));
    }
    // Mirror `new()`: spike channel IDs are u16 (indices 0..=u16::MAX).
    if history_len > u16::MAX as usize + 1 {
        return Err(
            "num_channels exceeds u16::MAX as usize + 1 (max addressable spike channels)".into(),
        );
    }
    if history_depth < PredictiveEncoder::WARMUP_SAMPLES {
        return Err("history_depth must be at least 5".into());
    }
    Ok(())
}

/// Value checks for a restored checkpoint: finite non-negative deviation
/// thresholds (as `try_new`), per-channel history within `history_depth`, and
/// — mirroring `DerivativeEncoder`/`DeltaEncoder` — no non-finite history or
/// EWMA entry, so a checkpoint cannot re-poison the state the encode-time skip
/// rule keeps finite.
#[cfg(feature = "serde")]
fn validate_restored_values(
    history: &[VecDeque<f32>],
    thresholds: &[f32],
    history_depth: usize,
    deviation_thresholds: &[(f32, u16)],
) -> Result<(), String> {
    for &(threshold, _) in deviation_thresholds {
        crate::error::validate_non_negative_finite("deviation_threshold", threshold)
            .map_err(|error| error.to_string())?;
    }
    for (i, deque) in history.iter().enumerate() {
        if deque.len() > history_depth {
            return Err(format!(
                "history channel {i} length ({}) exceeds history_depth ({history_depth})",
                deque.len()
            ));
        }
        if deque.iter().any(|value| !value.is_finite()) {
            return Err(format!("history channel {i} must be finite"));
        }
    }
    if thresholds.iter().any(|value| !value.is_finite()) {
        return Err("thresholds must be finite".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ModulatedEncoder;

    #[test]
    fn history_is_reserved_per_channel_and_reused_after_reset() {
        let mut encoder = PredictiveEncoder::try_new(32, vec![(0.2, 1)], 3).unwrap();
        assert!(encoder.history.iter().all(|h| h.capacity() >= 32));

        for _ in 0..33 {
            encoder.encode_step(&[1.0, 2.0, 3.0]);
        }
        assert!(encoder.history.iter().all(|h| h.len() == 32));
        encoder.reset();
        assert!(
            encoder
                .history
                .iter()
                .all(|h| h.is_empty() && h.capacity() >= 32)
        );
        assert_eq!(encoder.thresholds, [0.0; 3]);
    }

    #[test]
    fn test_predictive_encoder_rejects_small_history_depth() {
        let err = PredictiveEncoder::new(4, vec![(2.0, 1)], 1).err();
        assert_eq!(err, Some(PredictiveEncoderError::HistoryDepthTooSmall));
        assert_eq!(
            PredictiveEncoderError::HistoryDepthTooSmall.to_string(),
            "history_depth must be at least 5"
        );
        assert!(PredictiveEncoder::new(5, vec![(2.0, 1)], 1).is_ok());
        assert!(PredictiveEncoder::new(0, vec![(2.0, 1)], 1).is_err());

        // try_new uses the unified EncoderError surface.
        assert_eq!(
            PredictiveEncoder::try_new(4, vec![(2.0, 1)], 1).err(),
            Some(EncoderError::HistoryDepthTooSmall { minimum: 5 })
        );
        assert_eq!(
            PredictiveEncoder::try_new(5, vec![(2.0, 1)], u16::MAX as usize + 2).err(),
            Some(EncoderError::NumChannelsTooLarge)
        );
        assert_eq!(
            PredictiveEncoder::try_new(5, vec![(f32::NAN, 1)], 1).err(),
            Some(EncoderError::NonNegativeFinite {
                parameter: "deviation_threshold"
            })
        );
        assert_eq!(
            PredictiveEncoder::try_new(5, vec![(-1.0, 1)], 1).err(),
            Some(EncoderError::NonNegativeFinite {
                parameter: "deviation_threshold"
            })
        );
        assert_eq!(
            PredictiveEncoder::new(5, vec![(-1.0, 1)], 1).err(),
            Some(PredictiveEncoderError::InvalidDeviationThreshold)
        );
        assert!(PredictiveEncoder::try_new(5, vec![(0.0, 1)], 1).is_ok());
    }

    #[test]
    fn test_predictive_encoder_num_channels_u16_range() {
        let max_ok = u16::MAX as usize + 1;
        let first_bad = max_ok + 1;

        // First rejected: fails before allocation / without panicking.
        assert_eq!(
            PredictiveEncoder::new(5, vec![(0.2, 1)], first_bad).err(),
            Some(PredictiveEncoderError::NumChannelsTooLarge)
        );
        assert!(
            PredictiveEncoderError::NumChannelsTooLarge
                .to_string()
                .contains("u16::MAX")
        );

        // Accepted maximum: every channel index is representable as u16.
        let encoder =
            PredictiveEncoder::new(5, vec![(0.2, 1)], max_ok).expect("max u16 channel count");
        assert_eq!(encoder.history.len(), max_ok);
        assert_eq!(encoder.thresholds.len(), max_ok);
    }

    #[test]
    fn test_predictive_encoder() {
        let mut encoder =
            PredictiveEncoder::new(5, vec![(2.0, 1)], 1).expect("valid PredictiveEncoder");
        let _output = encoder.encode(&[1.0]);
        let _output = encoder.encode(&[1.0]);
        let _output = encoder.encode(&[1.0]);
        let _output = encoder.encode(&[1.0]);
        let _output = encoder.encode(&[1.0]);
        let output = encoder.encode(&[10.0]);
        assert!(!output.spikes.is_empty());
    }

    #[test]
    fn test_predictive_encoder_constant_signal_has_no_cold_start_burst() {
        let mut encoder =
            PredictiveEncoder::new(5, vec![(0.5, 1)], 1).expect("valid PredictiveEncoder");

        for _ in 0..16 {
            let output = encoder.encode(&[42.0]);
            assert!(output.spikes.is_empty());
        }
    }

    #[test]
    fn test_predictive_encoder_short_history_warms_up_without_spikes() {
        let mut encoder =
            PredictiveEncoder::new(5, vec![(0.5, 1)], 1).expect("valid PredictiveEncoder");

        for _ in 0..5 {
            let output = encoder.encode(&[10.0]);
            assert!(output.spikes.is_empty());
        }

        assert_eq!(encoder.history[0].len(), 5);
        assert_eq!(encoder.thresholds[0], 10.0);
    }

    #[test]
    fn test_predictive_encoder_positive_step_preserves_positive_polarity() {
        let mut encoder =
            PredictiveEncoder::new(5, vec![(1.0, 1)], 1).expect("valid PredictiveEncoder");
        for _ in 0..5 {
            assert!(encoder.encode(&[1.0]).spikes.is_empty());
        }

        let output = encoder.encode(&[4.0]);
        assert_eq!(output.spikes.len(), 1);
        assert!(output.spikes[0].polarity);
    }

    #[test]
    fn test_predictive_encoder_negative_step_preserves_negative_polarity() {
        let mut encoder =
            PredictiveEncoder::new(5, vec![(1.0, 1)], 1).expect("valid PredictiveEncoder");
        for _ in 0..5 {
            assert!(encoder.encode(&[4.0]).spikes.is_empty());
        }

        let output = encoder.encode(&[1.0]);
        assert_eq!(output.spikes.len(), 1);
        assert!(!output.spikes[0].polarity);
    }

    #[test]
    fn test_predictive_encoder_trend_uses_prior_prediction_before_update() {
        let mut encoder =
            PredictiveEncoder::new(5, vec![(0.75, 1)], 1).expect("valid PredictiveEncoder");
        for value in [1.0, 2.0, 3.0, 4.0, 5.0] {
            assert!(encoder.encode(&[value]).spikes.is_empty());
        }
        assert_eq!(encoder.thresholds[0], 3.0);

        let output = encoder.encode(&[6.0]);
        assert_eq!(output.spikes.len(), 1);
        assert!(output.spikes[0].polarity);
        assert_eq!(encoder.thresholds[0], 3.1);
    }

    #[test]
    fn test_predictive_encoder_reset() {
        let mut encoder =
            PredictiveEncoder::new(5, vec![(2.0, 1)], 2).expect("valid PredictiveEncoder");
        for _ in 0..6 {
            encoder.encode(&[1.0, 2.0]);
        }
        encoder.reset();
        assert!(encoder.history.iter().all(|h| h.is_empty()));
        assert!(encoder.thresholds.iter().all(|&t| t == 0.0));
    }

    #[test]
    fn test_predictive_encoder_reset_restarts_warmup_without_spikes() {
        let mut encoder =
            PredictiveEncoder::new(5, vec![(0.5, 1)], 1).expect("valid PredictiveEncoder");
        for _ in 0..5 {
            assert!(encoder.encode(&[1.0]).spikes.is_empty());
        }
        assert_eq!(encoder.encode(&[10.0]).spikes.len(), 1);

        encoder.reset();

        for _ in 0..5 {
            assert!(encoder.encode(&[10.0]).spikes.is_empty());
        }
        assert_eq!(encoder.thresholds[0], 10.0);
    }

    const NON_FINITE: [f32; 3] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
    const PATHS: [&str; 4] = ["encode", "encode_step", "encode_into", "encode_step_into"];

    /// One-channel encoder warmed up on five `1.0` samples (prediction = 1.0).
    fn warmed(history_depth: usize, channels: usize) -> PredictiveEncoder {
        let mut enc =
            PredictiveEncoder::new(history_depth, vec![(0.5, 1)], channels).expect("valid");
        for _ in 0..5 {
            let _ = enc.encode_step(&vec![1.0; channels]);
        }
        enc
    }

    /// Collects one step's spikes through the named public path.
    fn step_via(path: &str, enc: &mut PredictiveEncoder, input: &[f32]) -> Vec<SpikeEvent> {
        let mut sink = Vec::new();
        match path {
            "encode" => sink = enc.encode(input).spikes,
            "encode_step" => sink = enc.encode_step(input).spikes,
            "encode_into" => enc.encode_into(input, &mut sink),
            "encode_step_into" => enc.encode_step_into(input, &mut sink),
            other => panic!("unknown path {other}"),
        }
        sink
    }

    fn assert_state_finite(enc: &PredictiveEncoder, label: &str) {
        assert!(
            enc.thresholds.iter().all(|t| t.is_finite()),
            "{label}: EWMA must stay finite"
        );
        assert!(
            enc.history.iter().flatten().all(|v| v.is_finite()),
            "{label}: history must stay finite"
        );
    }

    #[cfg(feature = "serde")]
    fn assert_json_round_trips(enc: &PredictiveEncoder) {
        let json = serde_json::to_string(enc).expect("serialize");
        let restored: PredictiveEncoder = serde_json::from_str(&json).expect("round-trip");
        assert_eq!(&restored, enc);
    }

    /// Skip rule: a non-finite sample during warm-up neither counts toward the
    /// window nor disturbs the finite channel beside it.
    #[test]
    fn test_predictive_encoder_non_finite_sample_does_not_count_toward_warmup() {
        for bad in NON_FINITE {
            let mut enc = PredictiveEncoder::new(5, vec![(0.5, 1)], 2).expect("valid");
            assert!(enc.encode_step(&[bad, 1.0]).spikes.is_empty(), "{bad}");
            assert_eq!(enc.history[0].len(), 0, "{bad}: must not be stored");
            assert_eq!(enc.history[1].len(), 1, "{bad}: finite channel proceeds");
        }
    }

    /// Skip rule: after warm-up a non-finite sample leaves the whole encoder
    /// untouched — no fire, no EWMA advance, nothing stored.
    #[test]
    fn test_predictive_encoder_non_finite_sample_leaves_state_untouched() {
        for bad in NON_FINITE {
            let mut live = warmed(5, 2);
            let before = live.clone();
            assert!(live.encode_step(&[bad, bad]).spikes.is_empty(), "{bad}");
            assert_eq!(live, before, "{bad}: state must be untouched");
            assert_state_finite(&live, "after non-finite");
        }
    }

    /// Skip rule: a finite jump after a non-finite step fires exactly as on a
    /// fresh encoder that never saw it.
    #[test]
    fn test_predictive_encoder_recovers_after_non_finite_sample() {
        for bad in NON_FINITE {
            let mut live = warmed(5, 2);
            let mut fresh = warmed(5, 2);
            let _ = live.encode_step(&[bad, bad]);

            let live_out = live.encode_step(&[4.0, 4.0]);
            let fresh_out = fresh.encode_step(&[4.0, 4.0]);
            assert_eq!(live_out.spikes, fresh_out.spikes, "{bad}: finite recovery");
            assert_eq!(live_out.spikes.len(), 2, "{bad}: both channels fire");
            assert_eq!(live.thresholds, fresh.thresholds, "{bad}: EWMA agrees");
        }
    }

    /// Defensive branch in `advance_channel`: a non-finite EWMA result is a
    /// skip. With a full window the evicted sample is restored.
    #[test]
    fn test_predictive_encoder_non_finite_ewma_result_restores_evicted_sample() {
        for bad in NON_FINITE {
            let mut enc = warmed(5, 1);
            let before = enc.clone();
            enc.advance_channel(0, bad);
            assert_eq!(enc, before, "{bad}: evicted sample restored");
        }
    }

    /// Defensive branch in `advance_channel`, no-eviction path: the sample is
    /// dropped and the prediction left alone.
    #[test]
    fn test_predictive_encoder_non_finite_ewma_result_drops_sample() {
        for bad in NON_FINITE {
            let mut enc = warmed(8, 1);
            let before = enc.clone();
            enc.advance_channel(0, bad);
            assert_eq!(enc, before, "{bad}: sample dropped");
        }
    }

    /// Finite-but-huge inputs must not overflow the mean/EWMA to `+inf`.
    #[test]
    fn test_predictive_encoder_f32_max_inputs_keep_state_finite() {
        let mut enc = PredictiveEncoder::new(5, vec![(0.5, 1)], 1).expect("valid");
        for _ in 0..8 {
            let _ = enc.encode_step(&[f32::MAX]);
        }
        assert_state_finite(&enc, "after f32::MAX run");
        #[cfg(feature = "serde")]
        assert_json_round_trips(&enc);
    }

    /// Opposite extreme after a `f32::MAX` run: the prediction error is
    /// transiently infinite, which fires a negative spike, but nothing
    /// stored becomes non-finite.
    #[test]
    fn test_predictive_encoder_f32_min_after_max_fires_negative_and_stays_finite() {
        let mut enc = PredictiveEncoder::new(5, vec![(0.5, 1)], 1).expect("valid");
        for _ in 0..8 {
            let _ = enc.encode_step(&[f32::MAX]);
        }
        let out = enc.encode_step(&[f32::MIN]);
        assert_eq!(out.spikes, vec![SpikeEvent::at_step_start(0, false)]);
        assert_state_finite(&enc, "after f32::MIN");
        #[cfg(feature = "serde")]
        assert_json_round_trips(&enc);
    }

    #[test]
    fn test_predictive_encoder_skip_rule_holds_on_every_public_path() {
        for path in PATHS {
            let mut enc = warmed(5, 1);
            let silent: Vec<_> = NON_FINITE
                .iter()
                .flat_map(|&bad| step_via(path, &mut enc, &[bad]))
                .collect();
            assert!(silent.is_empty(), "{path}: non-finite steps must be silent");
            assert_eq!(enc, warmed(5, 1), "{path}: state untouched");
            assert_eq!(
                step_via(path, &mut enc, &[4.0]),
                vec![SpikeEvent::at_step_start(0, true)],
                "{path}: finite recovery"
            );
        }
    }

    #[test]
    fn test_predictive_encoder_multi_channel() {
        let mut encoder =
            PredictiveEncoder::new(5, vec![(2.0, 1)], 3).expect("valid PredictiveEncoder");
        for _ in 0..6 {
            encoder.encode(&[1.0, 2.0, 3.0]);
        }
        let output = encoder.encode(&[10.0, 20.0, 30.0]);
        // All channels should spike on large deviation
        assert!(!output.spikes.is_empty());
    }

    #[test]
    fn test_predictive_encoder_input_truncation() {
        let mut encoder =
            PredictiveEncoder::new(5, vec![(2.0, 1)], 2).expect("valid PredictiveEncoder");
        for _ in 0..6 {
            // 4 values but only 2 channels tracked — should truncate
            encoder.encode(&[1.0, 2.0, 3.0, 4.0]);
        }
        // Should not panic; only first 2 channels processed
        let output = encoder.encode(&[10.0, 20.0, 30.0, 40.0]);
        assert!(output.spikes.len() <= 2);
    }

    #[test]
    fn test_predictive_encoder_step_input_truncation() {
        let mut encoder =
            PredictiveEncoder::new(5, vec![(2.0, 1)], 2).expect("valid PredictiveEncoder");
        for _ in 0..6 {
            encoder.encode_step(&[1.0, 2.0, 3.0]);
        }
        let output = encoder.encode_step(&[10.0, 20.0, 30.0]);
        assert!(output.spikes.len() <= 2);
    }

    #[test]
    fn test_predictive_encoder_encode_with_modulators() {
        let mut encoder =
            PredictiveEncoder::new(5, vec![(5.0, 1)], 1).expect("valid PredictiveEncoder");
        let mods = NeuroModulators {
            acetylcholine: 1.0,
            ..Default::default()
        };
        let curves = NeuromodulatorGainCurves {
            acetylcholine: ModulatorGainCurves {
                threshold: Some(GainCurve::new((0.0, 1.0), (1.0, 0.5))),
                ..Default::default()
            },
            ..Default::default()
        };
        for _ in 0..5 {
            encoder.encode_with_modulators(&[1.0], &mods, &curves);
        }
        let output = encoder.encode_with_modulators(&[5.0], &mods, &curves);
        assert_eq!(output.spikes.len(), 1);
    }

    #[test]
    fn test_predictive_encoder_modulators_reduce_threshold() {
        let mut encoder =
            PredictiveEncoder::new(5, vec![(5.0, 1)], 1).expect("valid PredictiveEncoder");
        let modulators = NeuroModulators {
            acetylcholine: 1.0,
            ..Default::default()
        };
        let gain_curves = NeuromodulatorGainCurves {
            acetylcholine: ModulatorGainCurves {
                threshold: Some(GainCurve::new((0.0, 1.0), (1.0, 0.5))),
                ..Default::default()
            },
            ..Default::default()
        };

        for _ in 0..5 {
            encoder.encode(&[1.0]);
        }
        assert!(encoder.encode(&[5.0]).spikes.is_empty());

        encoder.reset();

        for _ in 0..5 {
            encoder.encode_step_with_modulators(&[1.0], &modulators, &gain_curves);
        }
        let output = encoder.encode_step_with_modulators(&[5.0], &modulators, &gain_curves);
        assert_eq!(output.spikes.len(), 1);
    }

    #[test]
    fn test_predictive_encoder_encode_with_modulators_truncate() {
        let mut encoder =
            PredictiveEncoder::new(5, vec![(5.0, 1)], 1).expect("valid PredictiveEncoder");
        let mods = NeuroModulators {
            acetylcholine: 1.0,
            ..Default::default()
        };
        let curves = NeuromodulatorGainCurves {
            acetylcholine: ModulatorGainCurves {
                threshold: Some(GainCurve::new((0.0, 1.0), (1.0, 0.5))),
                ..Default::default()
            },
            ..Default::default()
        };
        for _ in 0..5 {
            encoder.encode_with_modulators(&[1.0, 2.0], &mods, &curves);
        }
        let output = encoder.encode_with_modulators(&[5.0, 6.0], &mods, &curves);
        assert_eq!(output.spikes.len(), 1);
    }

    #[test]
    fn test_predictive_encoder_step_shorter_input() {
        let mut encoder =
            PredictiveEncoder::new(5, vec![(2.0, 1)], 2).expect("valid PredictiveEncoder");
        for _ in 0..6 {
            encoder.encode_step(&[1.0]);
        }
        let output = encoder.encode_step(&[10.0]);
        assert!(!output.spikes.is_empty());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn test_predictive_serde_history_channel_too_long() {
        let json = r#"{
            "history": [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
            "thresholds": [0.0],
            "history_depth": 5,
            "deviation_thresholds": []
        }"#;
        let res: Result<PredictiveEncoder, _> = serde_json::from_str(json);
        assert!(res.is_err());
    }

    /// RON payload carrying a non-finite literal in the named field. JSON
    /// cannot carry those values (`serde_json` writes `null`, rejected as a
    /// type error before our check), RON can.
    #[cfg(feature = "serde")]
    fn ron_with(history_tail: &str, threshold: &str) -> String {
        format!(
            "(history: [[1.0{history_tail}]], thresholds: [{threshold}], history_depth: 5, deviation_thresholds: [(0.5, 1)])"
        )
    }

    /// A checkpoint carrying NaN/±inf in `history` must not restore: it would
    /// re-poison the state the encode-time skip rule keeps finite.
    #[cfg(feature = "serde")]
    #[test]
    fn test_predictive_serde_rejects_non_finite_history() {
        for bad in ["NaN", "inf", "-inf"] {
            let err = ron::from_str::<PredictiveEncoder>(&ron_with(&format!(", {bad}"), "1.0"))
                .expect_err("non-finite history must not restore");
            assert!(
                err.to_string().contains("history channel 0 must be finite"),
                "{bad}: unexpected error {err}"
            );
        }
    }

    /// Same for the EWMA `thresholds` vector.
    #[cfg(feature = "serde")]
    #[test]
    fn test_predictive_serde_rejects_non_finite_ewma() {
        for bad in ["NaN", "inf", "-inf"] {
            let err = ron::from_str::<PredictiveEncoder>(&ron_with("", bad))
                .expect_err("non-finite EWMA threshold must not restore");
            assert!(
                err.to_string().contains("thresholds must be finite"),
                "{bad}: unexpected error {err}"
            );
        }
        let finite = r#"{"history": [[1e30]], "thresholds": [-1e30], "history_depth": 5, "deviation_thresholds": [[0.5, 1]]}"#;
        assert!(serde_json::from_str::<PredictiveEncoder>(finite).is_ok());
    }

    #[cfg(feature = "serde")]
    const DEV: [(f32, u16); 1] = [(0.5, 1)];

    #[cfg(feature = "serde")]
    fn ok_history() -> Vec<VecDeque<f32>> {
        vec![VecDeque::from(vec![1.0f32; 5])]
    }

    #[cfg(feature = "serde")]
    #[test]
    fn test_predictive_validate_restored_values_rejects_non_finite_history() {
        assert!(validate_restored_values(&ok_history(), &[1.0], 5, &DEV).is_ok());
        for bad in NON_FINITE {
            let poisoned = vec![VecDeque::from(vec![1.0f32, bad])];
            assert_eq!(
                validate_restored_values(&poisoned, &[1.0], 5, &DEV),
                Err("history channel 0 must be finite".to_string()),
                "{bad}"
            );
        }
    }

    #[cfg(feature = "serde")]
    #[test]
    fn test_predictive_validate_restored_values_rejects_non_finite_ewma() {
        for bad in NON_FINITE {
            assert_eq!(
                validate_restored_values(&ok_history(), &[bad], 5, &DEV),
                Err("thresholds must be finite".to_string()),
                "{bad}"
            );
        }
    }

    #[cfg(feature = "serde")]
    #[test]
    fn test_predictive_validate_restored_values_rejects_bad_depth_and_thresholds() {
        assert!(validate_restored_values(&ok_history(), &[1.0], 4, &DEV).is_err());
        assert!(validate_restored_values(&ok_history(), &[1.0], 5, &[(-1.0, 1)]).is_err());
        assert!(validate_restored_values(&ok_history(), &[1.0], 5, &[(f32::NAN, 1)]).is_err());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn test_predictive_validate_restored_shape_reports_each_reason() {
        assert!(validate_restored_shape(1, 1, 5).is_ok());
        assert!(
            validate_restored_shape(1, 2, 5)
                .unwrap_err()
                .contains("mismatched")
        );
        assert!(
            validate_restored_shape(u16::MAX as usize + 2, u16::MAX as usize + 2, 5)
                .unwrap_err()
                .contains("u16::MAX")
        );
        assert!(
            validate_restored_shape(1, 1, 4)
                .unwrap_err()
                .contains("at least 5")
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn test_predictive_serde_rejects_too_many_channels() {
        let max_ok = u16::MAX as usize + 1;
        let first_bad = max_ok + 1;

        // First rejected: same ceiling as `new()` (untrusted saved state cannot bypass).
        let history: Vec<Vec<f32>> = vec![vec![]; first_bad];
        let thresholds = vec![0.0f32; first_bad];
        let value = serde_json::json!({
            "history": history,
            "thresholds": thresholds,
            "history_depth": 5,
            "deviation_thresholds": [[0.2, 1]],
        });
        let res: Result<PredictiveEncoder, _> = serde_json::from_value(value);
        assert!(res.is_err());
        let err = res.err().unwrap().to_string();
        assert!(
            err.contains("u16::MAX") || err.contains("num_channels"),
            "unexpected error: {err}"
        );

        // Accepted maximum boundary still deserializes.
        let history_ok: Vec<Vec<f32>> = vec![vec![]; max_ok];
        let thresholds_ok = vec![0.0f32; max_ok];
        let value_ok = serde_json::json!({
            "history": history_ok,
            "thresholds": thresholds_ok,
            "history_depth": 5,
            "deviation_thresholds": [[0.2, 1]],
        });
        let enc: PredictiveEncoder =
            serde_json::from_value(value_ok).expect("max channel count deserializes");
        assert_eq!(enc.history.len(), max_ok);
        assert_eq!(enc.thresholds.len(), max_ok);
    }
}

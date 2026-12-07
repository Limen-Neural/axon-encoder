//! Shared implementation for stochastic tuning-curve population encoders.
//!
//! The scalar and directional population encoders differ only in how a tuned
//! neuron responds to an input. Their fan-out, sensitivity scaling, seeded RNG
//! draw order, instant time model, and allocation-free sink/modulated paths are
//! identical and live here once so the public encoders cannot drift apart.

use crate::prelude::*;

/// Sensitivity and RNG for one population encoding call.
pub(crate) struct PopulationEncodeContext<'a, R: rand::Rng + ?Sized> {
    sensitivity_scale: f32,
    rng: &'a mut R,
}

impl<'a, R: rand::Rng + ?Sized> PopulationEncodeContext<'a, R> {
    fn new(sensitivity_scale: f32, rng: &'a mut R) -> Self {
        Self {
            sensitivity_scale,
            rng,
        }
    }
}

/// Effective tuning parameters for active sampling.
pub(crate) struct PopulationSampling {
    tuning_width: f32,
    rate_gain: f32,
}

/// Crate-internal tuning model shared by population-style encoders.
pub(crate) trait PopulationCore {
    /// Number of tuned neurons emitted for each input channel.
    fn num_neurons(&self) -> usize;

    /// Base tuning width before sensitivity modulation.
    fn tuning_width(&self) -> f32;

    /// Human-readable encoder kind used in panic messages.
    fn encoder_kind(&self) -> &'static str;

    /// Unmodulated response of one neuron at an explicit tuning width.
    fn get_rate_with_tuning_width(&self, input: f32, neuron_index: usize, tuning_width: f32)
    -> f32;

    /// Effective tuning width under a sensitivity gain.
    ///
    /// Scales at or above one narrow the tuning curve. Positive sub-unity
    /// scales keep the base width and suppress firing probability instead of
    /// widening toward universal firing.
    fn effective_tuning_width(&self, sensitivity_scale: f32) -> f32 {
        let base_width = self.tuning_width().max(f32::EPSILON);
        if !sensitivity_scale.is_finite() || sensitivity_scale <= 0.0 {
            return base_width;
        }
        if sensitivity_scale >= 1.0 {
            return (self.tuning_width() / sensitivity_scale).max(f32::EPSILON);
        }
        base_width
    }

    fn validate_spike_channel_count(&self, input_channels: usize, num_neurons: usize) {
        let spike_channels = input_channels
            .checked_mul(num_neurons)
            .unwrap_or_else(|| panic!("{} channel count overflow", self.encoder_kind()));
        assert!(
            spike_channels <= crate::error::MAX_SPIKE_CHANNELS,
            "{} channel count exceeds u16 channel-ID space",
            self.encoder_kind()
        );
    }

    fn sampling_parameters(&self, sensitivity_scale: f32) -> Option<PopulationSampling> {
        if !sensitivity_scale.is_finite() || sensitivity_scale <= 0.0 {
            return None;
        }
        Some(PopulationSampling {
            tuning_width: self.effective_tuning_width(sensitivity_scale),
            rate_gain: sensitivity_scale.min(1.0),
        })
    }

    /// Spike-emitting core shared by every returning and sink-based path.
    fn encode_with_rng_into<S: SpikeSink + ?Sized, R: rand::Rng + ?Sized>(
        &mut self,
        input: &[f32],
        context: PopulationEncodeContext<'_, R>,
        sink: &mut S,
    ) {
        let num_neurons = self.num_neurons();
        self.validate_spike_channel_count(input.len(), num_neurons);

        // Zero/negative/non-finite sensitivity fully suppresses population responses.
        let Some(sampling) = self.sampling_parameters(context.sensitivity_scale) else {
            return;
        };
        // Scales > 1 narrow the width above; scales in (0, 1) only reduce rate
        // so small positive gains never produce near-universal firing.

        for (input_channel, &value) in input.iter().enumerate() {
            let channel_base = input_channel * num_neurons;
            for neuron_index in 0..num_neurons {
                let channel = u16::try_from(channel_base + neuron_index)
                    .expect("population channel count was validated above");
                let rate =
                    self.get_rate_with_tuning_width(value, neuron_index, sampling.tuning_width)
                        * sampling.rate_gain;
                if crate::rng::gen_unit_f32_with_rng(&mut *context.rng) < rate {
                    sink.push(SpikeEvent::at_step_start(channel, true));
                }
            }
        }
    }

    fn encode_with_scale_into(
        &mut self,
        input: &[f32],
        sensitivity_scale: f32,
        sink: &mut dyn SpikeSink,
    ) {
        crate::sink::through_chunks(sink, |sink| {
            let mut rng = rand::rng();
            let context = PopulationEncodeContext::new(sensitivity_scale, &mut rng);
            self.encode_with_rng_into(input, context, sink);
        });
    }

    /// Encodes through the thread-local RNG with an explicit sensitivity scale.
    fn encode_with_sensitivity_scale(
        &mut self,
        input: &[f32],
        sensitivity_scale: f32,
    ) -> EncodedOutput {
        self.encode_to_output(
            input,
            PopulationEncodeContext::new(sensitivity_scale, &mut rand::rng()),
        )
    }

    /// Encodes with a caller-supplied RNG and no sensitivity modulation.
    fn encode_with_rng<R: rand::Rng + ?Sized>(
        &mut self,
        input: &[f32],
        rng: &mut R,
    ) -> EncodedOutput {
        self.encode_to_output(input, PopulationEncodeContext::new(1.0, rng))
    }

    fn encode_to_output<R: rand::Rng + ?Sized>(
        &mut self,
        input: &[f32],
        context: PopulationEncodeContext<'_, R>,
    ) -> EncodedOutput {
        let mut output = EncodedOutput::new();
        self.encode_with_rng_into(input, context, &mut output.spikes);
        output
    }
}

macro_rules! impl_population_encoder_api {
    ($ty:ty) => {
        impl $ty {
            /// [`Encoder::encode`] with a caller-supplied RNG.
            ///
            /// Pass a seeded generator (for example `StdRng::seed_from_u64`) when the
            /// spike selection must be reproducible; the draw order is one sample per
            /// tuned neuron, input channel by input channel.
            ///
            /// [`Encoder::encode`]: crate::Encoder::encode
            pub fn encode_with_rng<R: rand::Rng + ?Sized>(
                &mut self,
                input: &[f32],
                rng: &mut R,
            ) -> $crate::types::EncodedOutput {
                <Self as $crate::encoders::population_core::PopulationCore>::encode_with_rng(
                    self, input, rng,
                )
            }

            /// [`Encoder::encode_step`] with a caller-supplied RNG. Identical to
            /// `encode_with_rng`: batch and streaming share one path for this encoder.
            ///
            /// [`Encoder::encode_step`]: crate::Encoder::encode_step
            pub fn encode_step_with_rng<R: rand::Rng + ?Sized>(
                &mut self,
                input: &[f32],
                rng: &mut R,
            ) -> $crate::types::EncodedOutput {
                self.encode_with_rng(input, rng)
            }
        }

        impl $crate::Encoder for $ty {
            fn encode(&mut self, input: &[f32]) -> $crate::types::EncodedOutput {
                <Self as $crate::encoders::population_core::PopulationCore>::encode_with_sensitivity_scale(
                    self, input, 1.0,
                )
            }

            fn encode_step(&mut self, input: &[f32]) -> $crate::types::EncodedOutput {
                self.encode(input)
            }

            fn encode_into(&mut self, input: &[f32], sink: &mut dyn $crate::sink::SpikeSink) {
                <Self as $crate::encoders::population_core::PopulationCore>::encode_with_scale_into(
                    self, input, 1.0, sink,
                );
            }

            fn encode_step_into(&mut self, input: &[f32], sink: &mut dyn $crate::sink::SpikeSink) {
                self.encode_into(input, sink);
            }

            /// One call is one tick; batch and streaming are identical here.
            ///
            /// Each tuned neuron independently emits at most one spike per call, all at
            /// [`TickOffset::ZERO`](crate::time::TickOffset::ZERO), so the population
            /// code is carried by *which* channels fire rather than by their offsets.
            /// Ticks are dimensionless: tuning curves yield a per-call probability, not
            /// a rate in hertz.
            fn time_model(&self) -> $crate::time::TimeModel {
                $crate::time::TimeModel::INSTANT
            }

            fn reset(&mut self) {
                // No state to reset
            }
        }

        impl $crate::ModulatedEncoder for $ty {
            fn encode_with_gains(
                &mut self,
                input: &[f32],
                gains: $crate::modulators::EncodingGains,
            ) -> $crate::types::EncodedOutput {
                <Self as $crate::encoders::population_core::PopulationCore>::encode_with_sensitivity_scale(
                    self,
                    input,
                    gains.sanitize().sensitivity_scale,
                )
            }

            fn encode_with_gains_into(
                &mut self,
                input: &[f32],
                gains: $crate::modulators::EncodingGains,
                sink: &mut dyn $crate::sink::SpikeSink,
            ) {
                <Self as $crate::encoders::population_core::PopulationCore>::encode_with_scale_into(
                    self, input, gains.sanitize().sensitivity_scale, sink,
                );
            }

            fn encode_step_with_gains_into(
                &mut self,
                input: &[f32],
                gains: $crate::modulators::EncodingGains,
                sink: &mut dyn $crate::sink::SpikeSink,
            ) {
                self.encode_with_gains_into(input, gains, sink);
            }

            fn encode_with_modulators_into(
                &mut self,
                input: &[f32],
                modulators: &$crate::modulators::NeuroModulators,
                gain_curves: &$crate::modulators::NeuromodulatorGainCurves,
                sink: &mut dyn $crate::sink::SpikeSink,
            ) {
                self.encode_with_gains_into(input, gain_curves.evaluate(modulators), sink);
            }

            fn encode_step_with_modulators_into(
                &mut self,
                input: &[f32],
                modulators: &$crate::modulators::NeuroModulators,
                gain_curves: &$crate::modulators::NeuromodulatorGainCurves,
                sink: &mut dyn $crate::sink::SpikeSink,
            ) {
                self.encode_step_with_gains_into(input, gain_curves.evaluate(modulators), sink);
            }
        }
    };
}

pub(crate) use impl_population_encoder_api;

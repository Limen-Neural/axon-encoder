#![cfg(feature = "serde")]

use axon_encoder::prelude::*;

#[test]
fn test_serde_core_io() {
    // 1. Test SpikeEvent
    let spike = SpikeEvent::new(12, 42u64, true);
    let serialized_spike = serde_json::to_string(&spike).unwrap();
    let deserialized_spike: SpikeEvent = serde_json::from_str(&serialized_spike).unwrap();
    assert_eq!(spike, deserialized_spike);
    // `TickOffset` is transparent on the wire: pre-0.5 payloads still load.
    assert_eq!(
        serialized_spike,
        r#"{"channel":12,"timestamp":42,"polarity":true}"#
    );

    // 2. Test EncodedOutput
    let mut output = EncodedOutput::new();
    output.spikes.push(spike);
    output.embeddings = Some(vec![1.0, 2.0, 3.0]);

    let serialized_output = serde_json::to_string(&output).unwrap();
    let deserialized_output: EncodedOutput = serde_json::from_str(&serialized_output).unwrap();
    assert_eq!(output, deserialized_output);
}

#[test]
fn test_serde_encoders_and_state() {
    // 3. Test EmbeddingEncoderConfig
    let embed_config = EmbeddingEncoderConfig { v_th: 1.5 };
    let serialized_embed_config = serde_json::to_string(&embed_config).unwrap();
    let deserialized_embed_config: EmbeddingEncoderConfig =
        serde_json::from_str(&serialized_embed_config).unwrap();
    assert_eq!(embed_config, deserialized_embed_config);

    // 6. Test RateEncoder
    let rate_encoder = RateEncoder::new(2.0, 10.0, (0.0, 1.0));
    let serialized_rate = serde_json::to_string(&rate_encoder).unwrap();
    let deserialized_rate: RateEncoder = serde_json::from_str(&serialized_rate).unwrap();
    assert_eq!(rate_encoder, deserialized_rate);

    // 7. Test DeltaEncoder
    let delta_encoder = DeltaEncoder::new(0.5, 3);
    let serialized_delta = serde_json::to_string(&delta_encoder).unwrap();
    let deserialized_delta: DeltaEncoder = serde_json::from_str(&serialized_delta).unwrap();
    assert_eq!(delta_encoder, deserialized_delta);

    // 8. Test PopulationEncoder
    let pop_encoder = PopulationEncoder::new(5, (0.0, 1.0), 0.2);
    let serialized_pop = serde_json::to_string(&pop_encoder).unwrap();
    let deserialized_pop: PopulationEncoder = serde_json::from_str(&serialized_pop).unwrap();
    assert_eq!(pop_encoder, deserialized_pop);

    // 9. Test PredictiveEncoder
    let pred_encoder =
        PredictiveEncoder::new(10, vec![(1.0, 1), (2.0, 2)], 2).expect("valid PredictiveEncoder");
    let serialized_pred = serde_json::to_string(&pred_encoder).unwrap();
    let deserialized_pred: PredictiveEncoder = serde_json::from_str(&serialized_pred).unwrap();
    assert_eq!(pred_encoder, deserialized_pred);

    // 10. Test TemporalEncoder
    let temp_encoder = TemporalEncoder::new(6, vec![0.5], 2);
    let serialized_temp = serde_json::to_string(&temp_encoder).unwrap();
    let deserialized_temp: TemporalEncoder = serde_json::from_str(&serialized_temp).unwrap();
    assert_eq!(temp_encoder, deserialized_temp);

    // 12. Test LatencyEncoder
    let latency_encoder = LatencyEncoder::new(12, (0.0, 1.0));
    let serialized_latency = serde_json::to_string(&latency_encoder).unwrap();
    let deserialized_latency: LatencyEncoder = serde_json::from_str(&serialized_latency).unwrap();
    assert_eq!(latency_encoder, deserialized_latency);

    // 13. Test PhaseEncoder
    let phase_encoder = PhaseEncoder::new(8, (0.0, 1.0));
    let serialized_phase = serde_json::to_string(&phase_encoder).unwrap();
    let deserialized_phase: PhaseEncoder = serde_json::from_str(&serialized_phase).unwrap();
    assert_eq!(phase_encoder, deserialized_phase);
}

#[test]
fn test_serde_modulation_config() {
    let gain_curve = GainCurve::new((0.0, 1.0), (0.5, 2.0));
    let serialized_curve = serde_json::to_string(&gain_curve).unwrap();
    let deserialized_curve: GainCurve = serde_json::from_str(&serialized_curve).unwrap();
    assert_eq!(gain_curve, deserialized_curve);

    let modulator_curves = ModulatorGainCurves {
        threshold: Some(gain_curve),
        sensitivity: Some(GainCurve::new((0.0, 1.0), (1.0, 1.5))),
        firing_rate: Some(GainCurve::new((0.0, 1.0), (1.0, 2.5))),
        latency: Some(GainCurve::new((0.0, 1.0), (1.0, 0.8))),
    };
    let serialized_modulator_curves = serde_json::to_string(&modulator_curves).unwrap();
    let deserialized_modulator_curves: ModulatorGainCurves =
        serde_json::from_str(&serialized_modulator_curves).unwrap();
    assert_eq!(modulator_curves, deserialized_modulator_curves);

    let encoding_gains = EncodingGains {
        threshold_scale: 0.75,
        sensitivity_scale: 1.25,
        firing_rate_scale: 1.5,
        latency_scale: 0.9,
    };
    let serialized_gains = serde_json::to_string(&encoding_gains).unwrap();
    let deserialized_gains: EncodingGains = serde_json::from_str(&serialized_gains).unwrap();
    assert_eq!(encoding_gains, deserialized_gains);

    let neuromodulator_gain_curves = NeuromodulatorGainCurves {
        dopamine: modulator_curves,
        cortisol: ModulatorGainCurves {
            threshold: Some(GainCurve::new((0.0, 1.0), (1.0, 0.5))),
            ..Default::default()
        },
        acetylcholine: ModulatorGainCurves {
            firing_rate: Some(GainCurve::new((0.0, 1.0), (1.0, 1.2))),
            ..Default::default()
        },
        tempo: ModulatorGainCurves {
            sensitivity: Some(GainCurve::new((0.0, 1.0), (1.0, 1.1))),
            ..Default::default()
        },
    };
    let serialized_neuromodulator_gain_curves =
        serde_json::to_string(&neuromodulator_gain_curves).unwrap();
    let deserialized_neuromodulator_gain_curves: NeuromodulatorGainCurves =
        serde_json::from_str(&serialized_neuromodulator_gain_curves).unwrap();
    assert_eq!(
        neuromodulator_gain_curves,
        deserialized_neuromodulator_gain_curves
    );
}

#[test]
fn test_directional_population_serde_round_trip() {
    let directional_encoder = DirectionalPopulationEncoder::new(8, 0.35);
    let serialized_directional = serde_json::to_string(&directional_encoder).unwrap();
    let deserialized_directional: DirectionalPopulationEncoder =
        serde_json::from_str(&serialized_directional).unwrap();
    assert_eq!(directional_encoder, deserialized_directional);
}

#[test]
fn test_directional_population_serde_validation_failures() {
    let invalid_directional_json = r#"{"num_neurons":8,"tuning_width":0.0}"#;
    let res: Result<DirectionalPopulationEncoder, _> =
        serde_json::from_str(invalid_directional_json);
    assert!(res.is_err());
}

#[test]
fn test_serde_validation_failures() {
    // 1. Mismatched history and thresholds length in PredictiveEncoder
    let invalid_pred_json = r#"{
        "history": [[0.0]],
        "thresholds": [],
        "history_depth": 10,
        "deviation_thresholds": []
    }"#;
    let res: Result<PredictiveEncoder, _> = serde_json::from_str(invalid_pred_json);
    assert!(res.is_err());

    // 2. PredictiveEncoder history_depth too small
    let invalid_pred_depth_json = r#"{
        "history": [[0.0]],
        "thresholds": [0.0],
        "history_depth": 2,
        "deviation_thresholds": []
    }"#;
    let res: Result<PredictiveEncoder, _> = serde_json::from_str(invalid_pred_depth_json);
    assert!(res.is_err());

    // 3. TemporalEncoder history_depth too small
    let invalid_temp_depth_json = r#"{
        "history": [[0.0]],
        "history_depth": 5,
        "change_thresholds": [0.5]
    }"#;
    let res: Result<TemporalEncoder, _> = serde_json::from_str(invalid_temp_depth_json);
    assert!(res.is_err());

    // 4. DerivativeEncoder mismatched last_values/thresholds lengths
    let invalid_derivative_json = r#"{
        "last_values": [0.0],
        "thresholds": [1.0, 2.0]
    }"#;
    let res: Result<DerivativeEncoder, _> = serde_json::from_str(invalid_derivative_json);
    assert!(res.is_err());

    // 5. LatencyEncoder invalid range (min >= max) must be rejected
    let invalid_latency_json = r#"{
        "max_latency": 5,
        "range": [1.0, 0.5]
    }"#;
    let res: Result<LatencyEncoder, _> = serde_json::from_str(invalid_latency_json);
    assert!(res.is_err());

    // 6. DerivativeEncoder rejects non-finite thresholds
    let nonfinite_derivative_json = r#"{
        "last_values": [0.0, 0.0],
        "thresholds": [1e309, 1e309]
    }"#;
    let res: Result<DerivativeEncoder, _> = serde_json::from_str(nonfinite_derivative_json);
    assert!(res.is_err());

    // 7. DerivativeEncoder rejects non-finite last_values
    let nonfinite_state_json = r#"{
        "last_values": [1e309, 0.0],
        "thresholds": [1.0, 2.0]
    }"#;
    let res: Result<DerivativeEncoder, _> = serde_json::from_str(nonfinite_state_json);
    assert!(res.is_err());

    // 5. GainCurve invalid input_range (min >= max) must be rejected
    let invalid_gain_curve_json = r#"{
        "input_range": [1.0, 0.0],
        "output_range": [0.0, 2.0]
    }"#;
    let res: Result<GainCurve, _> = serde_json::from_str(invalid_gain_curve_json);
    assert!(res.is_err());

    // 6. GainCurve valid case passes (JSON cannot represent NaN/Infinity, so
    //    non-finite rejection is tested via direct struct construction elsewhere)
    let valid_gain_curve_json = r#"{
        "input_range": [0.0, 1.0],
        "output_range": [0.0, 1.0]
    }"#;
    let res: Result<GainCurve, _> = serde_json::from_str(valid_gain_curve_json);
    assert!(res.is_ok());

    // 7. PhaseEncoder zero cycle_steps must be rejected
    let invalid_phase_json = r#"{
        "cycle_steps": 0,
        "range": [0.0, 1.0],
        "current_phase": 0
    }"#;
    let res: Result<PhaseEncoder, _> = serde_json::from_str(invalid_phase_json);
    assert!(res.is_err());

    // 8. Newly fallible encoders apply constructor validation on deserialize.
    let invalid_rate_json =
        r#"{"base_rate":2.0,"max_rate":1.0,"range":[0.0,1.0],"accumulators":[]}"#;
    let res: Result<RateEncoder, _> = serde_json::from_str(invalid_rate_json);
    assert!(res.is_err());

    // threshold == 0 is valid (any nonzero change spikes); reject negatives.
    let zero_delta_json = r#"{"last_values":[0.0],"threshold":0.0}"#;
    let res: Result<DeltaEncoder, _> = serde_json::from_str(zero_delta_json);
    assert!(res.is_ok());
    let invalid_delta_json = r#"{"last_values":[0.0],"threshold":-1.0}"#;
    let res: Result<DeltaEncoder, _> = serde_json::from_str(invalid_delta_json);
    assert!(res.is_err());

    let invalid_population_json = r#"{"num_neurons":0,"input_range":[0.0,1.0],"tuning_width":0.1}"#;
    let res: Result<PopulationEncoder, _> = serde_json::from_str(invalid_population_json);
    assert!(res.is_err());

    // max_latency == 0 is valid (instantaneous spikes at t=0).
    let zero_latency_json = r#"{"max_latency":0,"range":[0.0,1.0]}"#;
    let res: Result<LatencyEncoder, _> = serde_json::from_str(zero_latency_json);
    assert!(res.is_ok());
    let invalid_latency_json = r#"{"max_latency":1,"range":[1.0,1.0]}"#;
    let res: Result<LatencyEncoder, _> = serde_json::from_str(invalid_latency_json);
    assert!(res.is_err());
}

#[test]
#[cfg(feature = "serde")]
fn test_serde_embedding_rate_encoder() {
    let config = EmbeddingEncoderConfig { v_th: 1.0 };
    let mut encoder = EmbeddingRateEncoder::try_new(2, config).unwrap();
    encoder.encode(&[0.5, 0.8]); // give it non-zero membrane state to round-trip

    let serialized = serde_json::to_string(&encoder).unwrap();
    let deserialized: EmbeddingRateEncoder = serde_json::from_str(&serialized).unwrap();

    assert_eq!(encoder, deserialized);
}

#[test]
#[cfg(feature = "serde")]
fn test_serde_derivative_encoder() {
    let encoder = DerivativeEncoder::new(vec![1.0, 2.0]);
    let serialized = serde_json::to_string(&encoder).unwrap();
    let deserialized: DerivativeEncoder = serde_json::from_str(&serialized).unwrap();
    assert_eq!(encoder, deserialized);
}

#[test]
#[cfg(feature = "serde")]
fn test_serde_validation_errors_extended() {
    // Test v_th <= 0
    let invalid_config_json = r#"{"v_th": 0.0}"#;
    let res: Result<EmbeddingEncoderConfig, _> = serde_json::from_str(invalid_config_json);
    assert!(res.is_err());

    // Test non-finite membrane state
    let invalid_rate_json = r#"{
        "config": {"v_th": 1.0},
        "membrane_potentials": [1e309, 1e309]
    }"#;
    let res: Result<EmbeddingRateEncoder, _> = serde_json::from_str(invalid_rate_json);
    assert!(res.is_err());
}

#[test]
#[cfg(feature = "serde")]
fn test_serde_poisson_encoder() {
    let enc = PoissonEncoder::new(10);
    let serialized = serde_json::to_string(&enc).unwrap();
    let deserialized: PoissonEncoder = serde_json::from_str(&serialized).unwrap();
    assert_eq!(enc.num_steps, deserialized.num_steps);
}

#[test]
#[cfg(feature = "serde")]
fn test_serde_neuromodulators() {
    let nm = NeuroModulators {
        dopamine: 0.5,
        cortisol: 0.2,
        acetylcholine: 0.8,
        tempo: 1.0,
    };
    let serialized = serde_json::to_string(&nm).unwrap();
    let deserialized: NeuroModulators = serde_json::from_str(&serialized).unwrap();
    assert_eq!(nm, deserialized);
}

#[test]
fn test_rate_encoder_serde_rejects_invalid_dt_seconds() {
    let value = serde_json::json!({
        "base_rate": 0.0,
        "max_rate": 10.0,
        "range": [0.0, 1.0],
        "dt_seconds": 0.0,
        "accumulators": []
    });

    let result: Result<RateEncoder, _> = serde_json::from_value(value);
    assert!(result.is_err());
}

#[test]
fn test_serde_timebase_named_field() {
    // Named-field wire form: the object, not a bare integer, carries the unit.
    // If this ever serialized as seconds (or an unlabelled u64), this fixture
    // fails loudly.
    let timebase = Timebase::MILLISECOND;
    let serialized = serde_json::to_string(&timebase).unwrap();
    assert_eq!(serialized, r#"{"tick_nanos":1000000}"#);
    let deserialized: Timebase = serde_json::from_str(&serialized).unwrap();
    assert_eq!(timebase, deserialized);
}

#[test]
fn test_serde_timebase_rejects_zero_tick_nanos() {
    let res: Result<Timebase, _> = serde_json::from_str(r#"{"tick_nanos":0}"#);
    assert!(res.is_err());
}

#[test]
fn test_serde_time_model_round_trip() {
    let models = [
        TimeModel::INSTANT,
        TimeModel::window(11),
        TimeModel::overlapping(1, 8),
        TimeModel::window(11).with_timebase(Timebase::MILLISECOND),
    ];
    for model in models {
        let serialized = serde_json::to_string(&model).unwrap();
        let deserialized: TimeModel = serde_json::from_str(&serialized).unwrap();
        assert_eq!(model, deserialized);
    }

    // Named-field JSON keeps the wire self-describing.
    let serialized =
        serde_json::to_string(&TimeModel::window(11).with_timebase(Timebase::MILLISECOND)).unwrap();
    let value: serde_json::Value = serde_json::from_str(&serialized).unwrap();
    assert!(value.get("step_ticks").is_some());
    assert!(value.get("span_ticks").is_some());
    assert_eq!(value["timebase"]["tick_nanos"], 1_000_000);

    // Dimensionless models keep timebase as an explicit null.
    let value: serde_json::Value =
        serde_json::from_str(&serde_json::to_string(&TimeModel::INSTANT).unwrap()).unwrap();
    assert_eq!(value["timebase"], serde_json::Value::Null);
}

#[test]
fn test_serde_time_model_rejects_invalid_wire_values() {
    // Zero tick counts are unbuildable in Rust and must not load.
    let res: Result<TimeModel, _> =
        serde_json::from_str(r#"{"step_ticks":0,"span_ticks":1,"timebase":null}"#);
    assert!(res.is_err());
    let res: Result<TimeModel, _> =
        serde_json::from_str(r#"{"step_ticks":1,"span_ticks":0,"timebase":null}"#);
    assert!(res.is_err());

    // A gap — stride wider than the window — is unbuildable in Rust and must
    // not load from the wire either.
    let res: Result<TimeModel, _> =
        serde_json::from_str(r#"{"step_ticks":2,"span_ticks":1,"timebase":null}"#);
    assert!(res.is_err());

    // A zero tick duration nested inside a model is rejected too.
    let res: Result<TimeModel, _> =
        serde_json::from_str(r#"{"step_ticks":1,"span_ticks":1,"timebase":{"tick_nanos":0}}"#);
    assert!(res.is_err());
}

#[test]
fn test_serde_time_cursor_round_trip() {
    // Checkpoint pairing an encoder restore with the caller's clock: origin,
    // step, span, and the optional timebase must all survive the round trip.
    let cursor = TimeCursor::starting_at(
        TimeModel::window(11).with_timebase(Timebase::MILLISECOND),
        42,
    );
    let serialized = serde_json::to_string(&cursor).unwrap();
    let value: serde_json::Value = serde_json::from_str(&serialized).unwrap();
    assert_eq!(value["origin"], 42);
    assert_eq!(value["model"]["step_ticks"], 11);
    assert_eq!(value["model"]["span_ticks"], 11);
    assert_eq!(value["model"]["timebase"]["tick_nanos"], 1_000_000);

    let deserialized: TimeCursor = serde_json::from_str(&serialized).unwrap();
    assert_eq!(cursor, deserialized);

    // Horizon-adjacent origins round-trip exactly.
    let at_horizon = TimeCursor::starting_at(TimeModel::INSTANT, u64::MAX);
    let serialized = serde_json::to_string(&at_horizon).unwrap();
    let deserialized: TimeCursor = serde_json::from_str(&serialized).unwrap();
    assert_eq!(at_horizon, deserialized);
}

#[test]
fn test_serde_time_cursor_continues_absolute_time() {
    // The restored cursor must resume the same absolute timeline: after
    // deserialize + advance, origin matches the live cursor's next call.
    let model = TimeModel::window(8).with_timebase(Timebase::MILLISECOND);
    let mut live = TimeCursor::new(model);
    live.advance_by(3);
    let serialized = serde_json::to_string(&live).unwrap();
    let mut restored: TimeCursor = serde_json::from_str(&serialized).unwrap();
    assert_eq!(restored.origin(), 24);
    restored.advance();
    assert_eq!(restored.absolute(TickOffset::new(5)), 37);
    assert_eq!(
        restored.absolute_nanos(TickOffset::new(5)),
        Some(37_000_000)
    );
}

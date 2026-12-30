import json
import subprocess
import sys
import unittest
from pathlib import Path

from examples.read_spike_fixtures import decode_spike_event, decode_tick_offset


FIXTURES = Path(__file__).resolve().parent / "fixtures" / "serde"


class ReadSpikeFixturesTests(unittest.TestCase):
    def test_spike_event_fixtures(self):
        for fixture in (
            "v0.4/spike_event.json",
            "v0.5/spike_event.json",
            "head/spike_event_extra.json",
        ):
            with self.subTest(fixture=fixture):
                source = (FIXTURES / fixture).read_text(encoding="utf-8")
                self.assertEqual(
                    decode_spike_event(source),
                    {"channel": 12, "timestamp": 42, "polarity": False},
                )

    def test_tick_offset_fixture_preserves_integer_precision(self):
        source = (FIXTURES / "v0.5/tick_offset.json").read_text(encoding="utf-8")
        tick = decode_tick_offset(source)
        self.assertIs(type(tick), int)
        self.assertEqual(tick, 9_007_199_254_740_993)

    def test_cli_reads_fixture_from_standard_input(self):
        result = subprocess.run(
            [sys.executable, "examples/read_spike_fixtures.py", "tick-offset"],
            input=(FIXTURES / "v0.5/tick_offset.json").read_bytes(),
            capture_output=True,
            check=True,
        )
        self.assertEqual(result.stdout.strip(), b"9007199254740993")

    def test_integer_bounds_and_large_event_timestamp(self):
        for tick in (0, 2**53 + 1, 2**64 - 1):
            with self.subTest(tick=tick):
                event = {"channel": 65_535, "timestamp": tick, "polarity": True}
                self.assertEqual(decode_tick_offset(str(tick)), tick)
                self.assertEqual(decode_spike_event(json.dumps(event)), event)

    def test_invalid_tick_offsets(self):
        for source in ("-1", str(2**64), "42.0", "1e3", '"42"', "true", "null", "{}"):
            with self.subTest(source=source):
                with self.assertRaisesRegex(ValueError, "TickOffset"):
                    decode_tick_offset(source)
                event = f'{{"channel":0,"timestamp":{source},"polarity":false}}'
                with self.assertRaisesRegex(ValueError, "timestamp"):
                    decode_spike_event(event)

    def test_invalid_channel_and_polarity(self):
        valid = {"channel": 0, "timestamp": 0, "polarity": False}
        for field, values in (
            ("channel", (-1, 65_536, 12.0, "12", True, None)),
            ("polarity", (0, 1, "false", None)),
        ):
            for value in values:
                with self.subTest(field=field, value=value):
                    event = dict(valid, **{field: value})
                    with self.assertRaisesRegex(ValueError, field):
                        decode_spike_event(json.dumps(event))

    def test_spike_event_requires_an_object_with_all_three_fields(self):
        with self.assertRaisesRegex(ValueError, "SpikeEvent"):
            decode_spike_event("[]")
        valid = {"channel": 0, "timestamp": 0, "polarity": False}
        for field in valid:
            with self.subTest(field=field):
                event = valid.copy()
                del event[field]
                with self.assertRaisesRegex(ValueError, field):
                    decode_spike_event(json.dumps(event))

    def test_duplicate_required_fields_are_rejected(self):
        for field, invalid in (("channel", "65536"), ("timestamp", "-1"), ("polarity", "0")):
            with self.subTest(field=field):
                source = f'{{"{field}":{invalid},"channel":0,"timestamp":0,"polarity":false}}'
                with self.assertRaisesRegex(ValueError, f"duplicate SpikeEvent field: {field}"):
                    decode_spike_event(source)

    def test_non_json_constants_are_rejected(self):
        for constant in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(constant=constant):
                with self.assertRaisesRegex(ValueError, "invalid JSON constant"):
                    decode_tick_offset(constant)
                source = f'{{"channel":0,"timestamp":0,"polarity":false,"extra":{constant}}}'
                with self.assertRaisesRegex(ValueError, "invalid JSON constant"):
                    decode_spike_event(source)

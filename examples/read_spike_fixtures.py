"""Read Rust SpikeEvent and TickOffset JSON fixtures with the standard library."""

import argparse
import json
import sys


def _unsigned_integer(value: object, field: str, bits: int) -> int:
    maximum = (1 << bits) - 1
    # bool is a subclass of int, so check the exact type of the JSON value.
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError(f"{field} must be a JSON integer between 0 and {maximum}")
    return value


def _reject_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant: {value}")


def decode_tick_offset(source: str) -> int:
    """Read a bare JSON integer representing a TickOffset."""
    value = json.loads(source, parse_constant=_reject_constant)
    return _unsigned_integer(value, "TickOffset", 64)


def _collect_spike_event_fields(members: tuple[tuple[str, object], ...]) -> dict[str, object]:
    event = {}
    for field, value in members:
        if field not in ("channel", "timestamp", "polarity"):
            continue
        if field in event:
            raise ValueError(f"duplicate SpikeEvent field: {field}")
        event[field] = value
    return event


def decode_spike_event(source: str) -> dict[str, int | bool]:
    """Read a SpikeEvent object, keeping its three required fields."""
    # Keep object members as pairs so duplicate fields survive decoding.
    members = json.loads(source, object_pairs_hook=tuple, parse_constant=_reject_constant)
    if not isinstance(members, tuple):
        raise ValueError("SpikeEvent must be a JSON object")

    event = _collect_spike_event_fields(members)
    channel = _unsigned_integer(event.get("channel"), "channel", 16)
    timestamp = _unsigned_integer(event.get("timestamp"), "timestamp", 64)
    polarity = event.get("polarity")
    if not isinstance(polarity, bool):
        raise ValueError("polarity must be a JSON boolean")
    return {"channel": channel, "timestamp": timestamp, "polarity": polarity}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="Read UTF-8 JSON from standard input."
    )
    parser.add_argument("kind", choices=("spike-event", "tick-offset"))
    args = parser.parse_args()

    try:
        source = sys.stdin.buffer.read().decode("utf-8")
        if args.kind == "spike-event":
            value = decode_spike_event(source)
        else:
            value = decode_tick_offset(source)
    except (OSError, ValueError) as error:
        parser.error(f"standard input: {error}")

    print(json.dumps(value))


if __name__ == "__main__":
    main()

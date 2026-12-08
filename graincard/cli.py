"""Command line interface: ``verify`` and ``demo`` entry points.

Both subcommands operate on files containing GC01 source rolls.  They are
deliberately single-entry programs (one argv each) as required by the
pointwise runtime manifest.
"""

import argparse
import sys

from . import at, pack, reader
from .codec import parse_source_roll
from .encoding import build_source_roll
from .errors import Reject
from .format import MAX_CHUNK_BYTES, MAX_READ_BUDGET


def _iter_chunks(blob):
    for start in range(0, len(blob), MAX_CHUNK_BYTES):
        yield blob[start:start + MAX_CHUNK_BYTES]


def _verify_blob(blob):
    try:
        entries, total = parse_source_roll(blob)
    except Reject as exc:
        return None, str(exc)
    return (entries, total), None


def cmd_verify(argv=None):
    parser = argparse.ArgumentParser(
        prog="graincard-verify",
        description="verify one or more GC01 source roll files",
    )
    parser.add_argument("rolls", nargs="+", help="path to a GC01 roll file")
    args = parser.parse_args(argv)

    failed = 0
    for path in args.rolls:
        try:
            with open(path, "rb") as fh:
                blob = fh.read()
        except OSError as exc:
            print("FAIL %s: unreadable (%s)" % (path, exc))
            failed += 1
            continue
        result, error = _verify_blob(blob)
        if result is None:
            print("FAIL %s: %s" % (path, error))
            failed += 1
        else:
            _entries, total = result
            print("OK   %s: %d point(s)" % (path, total))

    return 1 if failed else 0


def _make_tape():
    tape = bytearray()

    def append(product):
        if not isinstance(product, (bytes, bytearray)) or len(product) == 0:
            raise ValueError("append rejected zero or invalid product")
        tape.extend(product)

    return tape, append


def _tape_reader(tape, base):
    def raw(offset, n):
        if offset < 0 or n <= 0 or base + offset + n > len(tape):
            raise ValueError("read outside product bounds")
        return bytes(tape[base + offset:base + offset + n])

    return raw


def _demo_named_roll(path, tape, append):
    with open(path, "rb") as fh:
        blob = fh.read()

    base = len(tape)
    result = pack(_iter_chunks(blob), append)
    if result is None:
        print("roll %s: REJECTED (bad roll, no bytes appended)" % path)
        return

    raw = _tape_reader(tape, base)
    budgeted = reader(raw)
    points = result
    probes = sorted({0, points // 2, points - 1})
    print("roll %s: accepted, %d point(s)" % (path, points))
    for idx in probes:
        value, origin = at(budgeted, idx)
        print(
            "  at(%d) = (value=%d, origin_bit=%d)" % (idx, value, origin)
        )
    print(
        "  cold inspection read %d of %d allowed bytes"
        % (budgeted.bytes_read, MAX_READ_BUDGET)
    )


def _demo_synthetic(tape, append):
    # Good roll: literal 7, literal 7, concat(entry0, entry1).
    good = build_source_roll([7, 7, (0, 1)])
    base_good = len(tape)
    total = pack(_iter_chunks(good), append)
    print("synthetic good roll: accepted, %d point(s)" % total)

    raw = _tape_reader(tape, base_good)
    budgeted = reader(raw)
    for idx in range(total):
        value, origin = at(budgeted, idx)
        print(
            "  at(%d) = (value=%d, origin_bit=%d)" % (idx, value, origin)
        )
    print(
        "  cold inspection read %d of %d allowed bytes"
        % (budgeted.bytes_read, MAX_READ_BUDGET)
    )

    # A second good roll through the SAME outlet must keep succeeding.
    second = build_source_roll([-3, -3, (0, 1)])
    base_second = len(tape)
    total2 = pack(_iter_chunks(second), append)
    print(
        "second good roll on same outlet: accepted, %d point(s)" % total2
    )
    raw2 = _tape_reader(tape, base_second)
    value, origin = at(reader(raw2), 1)
    print("  at(1) = (value=%d, origin_bit=%d)" % (value, origin))

    # Bad roll: correct framing but corrupted CRC; pack must refuse it and
    # leave the tape untouched, after which the good roll is still readable.
    corrupted = bytearray(good)
    corrupted[-1] ^= 0xFF
    before = len(tape)
    refused = pack(_iter_chunks(bytes(corrupted)), append)
    after = len(tape)
    print(
        "corrupted roll: pack() -> %r, tape growth %d byte(s)"
        % (refused, after - before)
    )

    raw3 = _tape_reader(tape, base_good)
    value, origin = at(reader(raw3), 0)
    print(
        "re-check first roll after rejection: at(0) = (value=%d, origin_bit=%d)"
        % (value, origin)
    )


def cmd_demo(argv=None):
    parser = argparse.ArgumentParser(
        prog="graincard-demo",
        description="demonstrate controlled rejection and cold lookup",
    )
    parser.add_argument(
        "rolls",
        nargs="*",
        help="optional GC01 roll files; a synthetic pair is used if omitted",
    )
    args = parser.parse_args(argv)

    tape, append = _make_tape()
    try:
        if args.rolls:
            for path in args.rolls:
                _demo_named_roll(path, tape, append)
        else:
            _demo_synthetic(tape, append)
    except (OSError, ValueError) as exc:
        print("demo error: %s" % exc)
        return 1
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="graincard")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("verify")
    sub.add_parser("demo")

    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        parser.print_help()
        return 2
    command, rest = argv[0], argv[1:]
    if command == "verify":
        return cmd_verify(rest)
    if command == "demo":
        return cmd_demo(rest)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

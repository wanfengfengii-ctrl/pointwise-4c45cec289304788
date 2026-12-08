import struct
import unittest
import zlib

from graincard import at, pack, reader
from graincard.codec import parse_source_roll
from graincard.encoding import _BitWriter, build_source_roll
from graincard.errors import Reject
from graincard.format import (
    MAX_CHUNK_BYTES,
    MAX_READ_BUDGET,
    SOURCE_MAGIC,
)


def expand(entries):
    """Reference expansion: list of (value, origin) points."""
    expanded = []
    for e in entries:
        if e["kind"] == "lit":
            expanded.append([(e["value"], e["origin"])])
        else:
            seq = expanded[e["a"]] + expanded[e["b"]]
            expanded.append(seq)
    return expanded[-1]


def parse_roll(entries):
    return parse_source_roll(build_source_roll(entries))


class Tape:
    def __init__(self):
        self.buf = bytearray()
        self.calls = 0

    def append(self, data):
        if not data:
            raise ValueError("zero append rejected")
        self.calls += 1
        self.buf.extend(data)

    def raw(self, base):
        def raw(offset, n):
            start = base + offset
            return bytes(self.buf[start:start + n])
        return raw


class ParsingTests(unittest.TestCase):
    def test_literal_bit_layout_and_origins(self):
        # The exact worked example from the specification: literal 7,
        # literal 7, then concat(entry0, entry1) yields points (7, 49)
        # and (7, 66).  Origins count bits from the start of the whole
        # roll; the 6 byte header occupies bits 0..47.
        entries, total = parse_roll([7, 7, (0, 1)])
        self.assertEqual(total, 2)
        points = expand(entries)
        # entry 0: tag at bit 48, value field first bit at bit 49
        self.assertEqual(points[0], (7, 49))
        # entry 1 starts at bit 65: tag at 65, value first bit at 66
        self.assertEqual(points[1], (7, 66))

    def test_signed_literals(self):
        entries, _ = parse_roll([0, -1, -32768, 32767])
        self.assertEqual([e["value"] for e in entries],
                         [0, -1, -32768, 32767])

    def test_lsb_first_bit_order(self):
        # 1 literal with value 1: tag 0 then 16 value bits, first is 1
        roll = build_source_roll([1])
        # strip header and crc
        body = roll[6:-4]
        self.assertEqual(body[0], 0b00000010)  # bit0 tag=0, bit1 value=1

    def test_padding_zero_is_required(self):
        # One zero literal: tag 0 + sixteen zero value bits = 17 used bits,
        # leaving seven padding bits in the second bitstream byte.
        head = SOURCE_MAGIC + struct.pack("<H", 1)
        bitstream_zero_pad = b"\x00\x00\x00"
        payload = head + bitstream_zero_pad
        good_roll = payload + struct.pack(
            "<I", zlib.crc32(payload) & 0xFFFFFFFF
        )
        entries, total = parse_source_roll(good_roll)
        self.assertEqual(total, 1)
        self.assertEqual(entries[0]["value"], 0)

        # Bitstream bytes are blob[6..8] holding bits 0..23.  The tag and
        # value consume bits 0..16, so the first padding bit is bit 17:
        # bit 1 of blob[8].
        bad = bytearray(good_roll)
        bad[8] |= 0b00000010
        bad[-4:] = struct.pack(
            "<I", zlib.crc32(bytes(bad[:-4])) & 0xFFFFFFFF
        )
        with self.assertRaises(Reject):
            parse_source_roll(bytes(bad))

    def test_reject_bad_magic(self):
        roll = bytearray(build_source_roll([1]))
        roll[0] = ord("X")
        with self.assertRaises(Reject):
            parse_source_roll(bytes(roll))

    def test_reject_crc(self):
        roll = bytearray(build_source_roll([1, 2, (0, 1)]))
        roll[-1] ^= 0x01
        with self.assertRaises(Reject):
            parse_source_roll(bytes(roll))

    def test_reject_truncation(self):
        roll = build_source_roll([1])
        with self.assertRaises(Reject):
            parse_source_roll(roll[:-1])
        with self.assertRaises(Reject):
            parse_source_roll(b"GC01")

    def test_reject_trailing_bytes(self):
        # An extra whole byte beyond the byte-aligned bitstream is trailing
        # data.  A zero byte would be legal zero padding, so use a byte with
        # a set bit, which must be rejected as non-zero padding.
        head = SOURCE_MAGIC + struct.pack("<H", 1)
        bitstream = b"\x02\x00\x00"  # one literal, 24 bits consumed
        payload = head + bitstream + b"\x01"
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        with self.assertRaises(Reject):
            parse_source_roll(payload + struct.pack("<I", crc))

    def test_reject_illegal_count(self):
        head = SOURCE_MAGIC + struct.pack("<H", 0)
        crc = zlib.crc32(head) & 0xFFFFFFFF
        with self.assertRaises(Reject):
            parse_source_roll(head + struct.pack("<I", crc))

    def test_reject_forward_reference(self):
        writer = _BitWriter()
        writer.write_bit(1)
        writer.write_bits(0, 15)
        writer.write_bits(2, 15)  # entry 2 does not exist yet
        bitstream = writer.finish()
        head = SOURCE_MAGIC + struct.pack("<H", 1)
        payload = head + bitstream
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        with self.assertRaises(Reject):
            parse_source_roll(payload + struct.pack("<I", crc))

    def test_reject_expansion_limit(self):
        # Build a doubling DAG that exceeds 2**40 points: 41 concat levels
        # on top of one literal -> level k has 2**k points.
        entries = [1]
        entries.append((0, 0))  # 2 points
        for k in range(2, 42):
            entries.append((k - 1, k - 1))
        roll = build_source_roll(entries)
        with self.assertRaises(Reject):
            parse_source_roll(roll)

    def test_doubling_dag_at_limit_passes(self):
        entries = [1, (0, 0)]
        for k in range(2, 41):  # last entry = 2**40 points exactly
            entries.append((k - 1, k - 1))
        parsed, total = parse_roll(entries)
        self.assertEqual(total, 1 << 40)


class PackTests(unittest.TestCase):
    def test_roundtrip_basic(self):
        tape = Tape()
        roll = build_source_roll([7, 7, (0, 1)])
        total = pack([roll], tape.append)
        self.assertEqual(total, 2)
        self.assertEqual(tape.calls, 1)

        r = reader(tape.raw(0))
        self.assertEqual(at(r, 0), (7, 49))
        self.assertEqual(at(r, 1), (7, 66))

    def test_pack_chunk_size_limit(self):
        tape = Tape()
        # an oversize chunk makes pack reject the roll and append nothing
        big = b"0" * (MAX_CHUNK_BYTES + 1)
        self.assertIsNone(pack([big], tape.append))
        self.assertEqual(len(tape.buf), 0)

        # the same bytes, split into legal 4 KiB pieces, are ingestible
        roll = build_source_roll([1])
        self.assertIsNotNone(pack([roll], tape.append))

    def test_pack_empty_input_returns_none(self):
        tape = Tape()
        self.assertIsNone(pack([], tape.append))
        self.assertIsNone(pack([b""], tape.append))
        self.assertEqual(tape.calls, 0)

    def test_pack_bad_roll_returns_none_and_appends_nothing(self):
        tape = Tape()
        bad = bytearray(build_source_roll([1, 2, (0, 1)]))
        bad[-1] ^= 0xFF
        self.assertIsNone(pack([bytes(bad)], tape.append))
        self.assertEqual(len(tape.buf), 0)

    def test_same_outlet_accepts_sequential_good_rolls(self):
        tape = Tape()
        roll1 = build_source_roll([7, 7, (0, 1)])
        roll2 = build_source_roll([-5, (0, 0)])
        t1 = pack([roll1], tape.append)
        base2 = len(tape.buf)
        t2 = pack([roll2], tape.append)
        self.assertEqual((t1, t2), (2, 2))

        r1 = reader(tape.raw(0))
        self.assertEqual(at(r1, 0)[0], 7)
        r2 = reader(tape.raw(base2))
        self.assertEqual(at(r2, 1), (-5, at(reader(tape.raw(base2)), 0)[1]))

    def test_zero_append_is_rejected_by_contract(self):
        def broken_append(data):
            if not data:
                raise ValueError("no zero append")

        # successful pack always delivers a non-empty product
        roll = build_source_roll([1])
        self.assertEqual(pack([roll], broken_append), 1)


class AccessTests(unittest.TestCase):
    def _product(self, entries):
        tape = Tape()
        roll = build_source_roll(entries)
        total = pack([roll], tape.append)
        self.assertIsNotNone(total)
        return tape, total

    def test_out_of_range_raises_value_error(self):
        tape, total = self._product([1, 2, (0, 1)])
        r = reader(tape.raw(0))
        with self.assertRaises(ValueError):
            at(r, total)
        with self.assertRaises(ValueError):
            at(reader(tape.raw(0)), -1)

    def test_budget_is_enforced(self):
        tape, _ = self._product([1])
        r = reader(tape.raw(0), budget=8)
        with self.assertRaises(ValueError):
            at(r, 0)

    def test_single_literal(self):
        tape, total = self._product([42])
        self.assertEqual(total, 1)
        self.assertEqual(at(reader(tape.raw(0)), 0), (42, 49))

    def test_chain_dag(self):
        entries = [10, 20]
        entries.append((0, 1))
        for k in range(3, 200):
            entries.append((k - 1, 0))
        parsed, _ = parse_roll(entries)
        expected = expand(parsed)
        tape, total = self._product(entries)
        self.assertEqual(total, len(expected))
        for i, point in enumerate(expected):
            # each lookup is an independent cold inspection with its own
            # 32 KiB read budget
            r = reader(tape.raw(0))
            self.assertEqual(at(r, i), point)
            self.assertLessEqual(r.bytes_read, MAX_READ_BUDGET)

    def test_deep_doubling_dag_budget(self):
        entries = [9, (0, 0)]
        for k in range(2, 41):
            entries.append((k - 1, k - 1))
        parsed, total = parse_roll(entries)
        self.assertEqual(total, 1 << 40)
        tape, _ = self._product(entries)

        for idx in (0, 1, (1 << 40) - 1, (1 << 39), (1 << 20) + 7):
            r = reader(tape.raw(0))
            value, origin = at(r, idx)
            self.assertEqual(value, 9)
            self.assertEqual(origin, 49)  # every point traces to entry 0
            self.assertLessEqual(r.bytes_read, MAX_READ_BUDGET)

    def test_random_dags_match_reference_expansion(self):
        import random
        rng = random.Random(20261208)
        for trial in range(40):
            m = rng.randint(1, 260)
            spec = [rng.randint(-32768, 32767)]
            for _ in range(1, m):
                if rng.random() < 0.35:
                    spec.append(rng.randint(-32768, 32767))
                else:
                    a = rng.randrange(len(spec))
                    b = rng.randrange(len(spec))
                    spec.append((a, b))
            parsed, total = parse_roll(spec)
            expected = expand(parsed)
            self.assertEqual(total, len(expected))

            tape, _ = self._product(spec)
            probes = list(range(min(total, 12)))
            probes += [rng.randrange(total) for _ in range(24)]
            if total:
                probes.append(total - 1)
            for idx in sorted(set(probes)):
                r = reader(tape.raw(0))
                self.assertEqual(at(r, idx), expected[idx])
                self.assertLessEqual(
                    r.bytes_read, MAX_READ_BUDGET
                )

    def test_each_cold_inspection_gets_its_own_budget(self):
        # linear chain: entry k = concat(k-1, 0) grows by one point each
        entries = [1, 2, (0, 1)]
        for k in range(3, 60):
            entries.append((k - 1, 0))
        tape, total = self._product(entries)

        # Every individual cold lookup must stay inside 32 KiB, and each
        # fresh reader starts a new cold inspection with a fresh budget.
        for idx in range(total):
            r = reader(tape.raw(0))
            at(r, idx)
            self.assertLessEqual(r.bytes_read, MAX_READ_BUDGET)


class ChunkingTests(unittest.TestCase):
    def test_multiple_small_chunks_assemble(self):
        tape = Tape()
        roll = build_source_roll([1, 2, 3, (0, 1), (3, 2)])
        chunks = [roll[i:i + 7] for i in range(0, len(roll), 7)]
        self.assertTrue(all(len(c) <= MAX_CHUNK_BYTES for c in chunks))
        total = pack(chunks, tape.append)
        self.assertEqual(total, 3)
        self.assertEqual(at(reader(tape.raw(0)), 2)[0], 3)

    def test_raw_product_byte_offset_reads(self):
        # The budgeted reader is itself a plain (offset, n) byte reader over
        # the finished product: independent reads must return exact slices.
        tape = Tape()
        roll = build_source_roll([5, 6, (0, 1)])
        pack([roll], tape.append)
        product = bytes(tape.buf)

        r = reader(tape.raw(0))
        self.assertEqual(r(0, 4), product[:4])            # product magic
        self.assertEqual(r(10, 8), product[10:18])
        # budget accumulates across the cold inspection
        used = r.bytes_read
        self.assertEqual(used, 12)

    def test_reader_rejects_bad_arguments(self):
        r = reader(lambda off, n: b"\x00" * n)
        with self.assertRaises(ValueError):
            r(0, 0)
        with self.assertRaises(ValueError):
            r(-1, 4)

    def test_single_read_larger_than_budget_rejected(self):
        tape = Tape()
        pack([build_source_roll([1])], tape.append)
        r = reader(tape.raw(0), budget=16)
        with self.assertRaises(ValueError):
            r(0, 32)


if __name__ == "__main__":
    unittest.main()

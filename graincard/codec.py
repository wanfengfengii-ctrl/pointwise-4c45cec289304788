"""Single-pass parser for GC01 source rolls.

The parser is deliberately strict: every condition named in the contract
(bad magic, illegal count, dangling/self references, per-entry expansion
limit, truncation, non-zero padding, trailing bytes, CRC mismatch) raises
:class:`~graincard.errors.Reject`, which the public API converts to
``None``.
"""

import struct
import zlib

from .errors import Reject
from .format import (
    CRC_BYTES,
    LITERAL_BITS,
    MAX_ENTRIES,
    MAX_POINTS_PER_ENTRY,
    REF_BITS,
    SOURCE_HEADER_BITS,
    SOURCE_MAGIC,
)


class _BitReader:
    """LSB-first bit reader over an in-memory byte string.

    Bit numbers are absolute positions inside the bitstream, starting at
    zero; each byte emits bit 0 before bit 7.
    """

    __slots__ = ("data", "byte_pos", "bit_pos", "length_bits")

    def __init__(self, data):
        self.data = data
        self.byte_pos = 0
        self.bit_pos = 0
        self.length_bits = len(data) * 8

    @property
    def position(self):
        return self.byte_pos * 8 + self.bit_pos

    def read_bit(self):
        if self.byte_pos >= len(self.data):
            raise Reject("truncated bitstream")
        bit = (self.data[self.byte_pos] >> self.bit_pos) & 1
        self.bit_pos += 1
        if self.bit_pos == 8:
            self.bit_pos = 0
            self.byte_pos += 1
        return bit

    def read_bits(self, count):
        value = 0
        for i in range(count):
            value |= self.read_bit() << i
        return value

    def read_signed(self, count):
        value = self.read_bits(count)
        if value & (1 << (count - 1)):
            value -= 1 << count
        return value

    def remaining_bits(self):
        return self.length_bits - self.position


def parse_source_roll(blob):
    """Validate and parse a complete GC01 source roll.

    Returns ``(entries, total_points)`` where each entry is a dict of one
    of the forms::

        {"kind": "lit", "value": int, "origin": int}
        {"kind": "cat", "a": int, "b": int, "size": int}

    ``origin`` is the absolute bit number, counted from the first byte of
    the whole source roll (magic included), of the first bit of the
    literal's 16 bit value field (the tag bit is the preceding bit).
    """
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise Reject("source roll must be bytes-like")
    blob = bytes(blob)

    header_len = len(SOURCE_MAGIC) + 2
    if len(blob) < header_len + CRC_BYTES:
        raise Reject("truncated roll")

    if blob[: len(SOURCE_MAGIC)] != SOURCE_MAGIC:
        raise Reject("bad magic")

    (count,) = struct.unpack_from("<H", blob, len(SOURCE_MAGIC))
    if not 1 <= count <= MAX_ENTRIES:
        raise Reject("illegal entry count")

    body = blob[header_len:-CRC_BYTES]
    (stored_crc,) = struct.unpack_from("<I", blob, len(blob) - CRC_BYTES)
    if zlib.crc32(blob[:-CRC_BYTES]) & 0xFFFFFFFF != stored_crc:
        raise Reject("crc mismatch")

    reader = _BitReader(body)
    entries = []

    for idx in range(count):
        tag = reader.read_bit()
        if tag == 0:
            value_pos = reader.position
            value = reader.read_signed(LITERAL_BITS)
            entries.append(
                {
                    "kind": "lit",
                    "value": value,
                    "origin": SOURCE_HEADER_BITS + value_pos,
                }
            )
            continue

        # concat: two 15 bit references to *earlier* entries
        a = reader.read_bits(REF_BITS)
        b = reader.read_bits(REF_BITS)
        if a >= idx or b >= idx:
            raise Reject("reference to non-earlier entry")
        size_a = entries[a]["size"] if entries[a]["kind"] == "cat" else 1
        size_b = entries[b]["size"] if entries[b]["kind"] == "cat" else 1
        size = size_a + size_b
        if size > MAX_POINTS_PER_ENTRY:
            raise Reject("entry expansion exceeds 2**40 points")
        entries.append({"kind": "cat", "a": a, "b": b, "size": size})

    # The last entry describes the whole roll; its size is the roll size.
    total_points = entries[-1]["size"] if entries[-1]["kind"] == "cat" else 1

    # Every bit not consumed by entries is padding and must be zero.  This
    # covers both a partial final byte and any whole trailing bytes.
    if reader.position > reader.length_bits:  # pragma: no cover
        raise Reject("reader overrun")
    padding_bits = reader.remaining_bits()
    if padding_bits:
        padding = reader.read_bits(padding_bits)
        if padding != 0:
            raise Reject("non-zero padding bits")
    if reader.position != reader.length_bits:
        raise Reject("trailing bytes after bitstream")

    return entries, total_points

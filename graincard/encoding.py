"""Encoder for GC01 source rolls.

This is the inverse of the strict parser and exists for tests, demos and
tooling; the contract only requires decoding on the ingestion side.
"""

import struct
import zlib

from .format import LITERAL_BITS, MAX_ENTRIES, REF_BITS, SOURCE_MAGIC


class _BitWriter:
    def __init__(self):
        self._bytes = bytearray()
        self._current = 0
        self._bits = 0

    def write_bit(self, bit):
        self._current |= (bit & 1) << self._bits
        self._bits += 1
        if self._bits == 8:
            self._bytes.append(self._current)
            self._current = 0
            self._bits = 0

    def write_bits(self, value, count):
        for i in range(count):
            self.write_bit((value >> i) & 1)

    def finish(self):
        """Pad the final byte with zero bits and return the bytes."""
        if self._bits:
            self._bytes.append(self._current)
            self._current = 0
            self._bits = 0
        return bytes(self._bytes)


def build_source_roll(entries):
    """Build a GC01 byte string from a list of entry descriptions.

    Each entry is either an int (literal sample) or a tuple
    ``(a, b)`` referencing two earlier entry numbers.
    """
    if not 1 <= len(entries) <= MAX_ENTRIES:
        raise ValueError("illegal entry count")

    writer = _BitWriter()
    for idx, entry in enumerate(entries):
        if isinstance(entry, int):
            if not -(1 << 15) <= entry < (1 << 15):
                raise ValueError("literal out of i16 range")
            writer.write_bit(0)
            writer.write_bits(entry & 0xFFFF, LITERAL_BITS)
        else:
            a, b = entry
            if not (0 <= a < idx and 0 <= b < idx):
                raise ValueError("concat must reference earlier entries")
            writer.write_bit(1)
            writer.write_bits(a, REF_BITS)
            writer.write_bits(b, REF_BITS)

    bitstream = writer.finish()
    head = SOURCE_MAGIC + struct.pack("<H", len(entries))
    body = head + bitstream
    crc = zlib.crc32(body) & 0xFFFFFFFF
    return body + struct.pack("<I", crc)

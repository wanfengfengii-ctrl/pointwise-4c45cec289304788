"""Binary formats and hard limits for :mod:`graincard`.

Source roll (the cold, compressed inspection roll)::

    b"GC01"          4 byte magic
    u16 LE           number of entries, 1..32768
    bitstream        LSB-first inside each byte and each field
    u32 LE           CRC32 covering every byte preceding the CRC field

Bitstream grammar (all numbers read low bit first):

* a 0 tag followed by a signed 16 bit literal value (two's complement);
* a 1 tag followed by two unsigned 15 bit *earlier* entry numbers, whose
  point sequences are concatenated in order.

The final entry represents the whole roll.  The bitstream is padded with
zero bits up to the next byte boundary; a non-zero padding bit rejects the
roll.  A single entry may describe at most ``2**40`` points.

Finished product layout (all multi-byte integers little endian, no
struct padding):

* header, fixed 48 bytes (see :func:`header_pack`);
* node table, 24 bytes per source entry:

  - literal: ``u32 kind=0``, ``i32 value``, ``u64 origin``, ``u64 size``
    (size is always 1);
  - concat:  ``u32 kind=1``, ``u32 child_a``, ``u32 child_b``,
    ``u32 reserved=0``, ``u64 size``;

* jump index, 8 bytes per entry: ``u32 offset`` (into jump data),
  ``u32 count`` of jump records;
* jump data, 24 bytes per heavy-chain jump: ``u32 node``,
  ``u32 heavy_child``, ``i64 interval_lo``, ``i64 interval_hi``.
"""

import struct

# --- source roll ---------------------------------------------------------

SOURCE_MAGIC = b"GC01"
MIN_ENTRIES = 1
MAX_ENTRIES = 1 << 15              # count field and 15 bit references
REF_BITS = 15
LITERAL_BITS = 16
MAX_POINTS_PER_ENTRY = 1 << 40
CRC_BYTES = 4

# Origin bit numbers count from the very first byte of the whole source
# roll, so the bitstream starts after the 4 byte magic and 2 byte count.
SOURCE_HEADER_BITS = (len(SOURCE_MAGIC) + 2) * 8

# --- finished product ----------------------------------------------------

PRODUCT_MAGIC = b"GCD1"
PRODUCT_VERSION = 1
HEADER_SIZE = 48
NODE_RECORD_SIZE = 24
JUMP_INDEX_RECORD_SIZE = 8
JUMP_RECORD_SIZE = 24

# --- runtime limits ------------------------------------------------------

MAX_CHUNK_BYTES = 4 * 1024          # pack() only accepts chunks <= 4 KiB
MAX_PRODUCT_BYTES = 256 * 1024 * 1024
MAX_READ_BUDGET = 32 * 1024         # per cold inspection through reader()

_HEADER_FORMAT = "<4sHBBIQIIIIIII"    # exactly 48 bytes, '<' disables padding
_NODE_LITERAL_FORMAT = "<IiQQ"      # exactly 24 bytes
_NODE_CONCAT_FORMAT = "<IIIIQ"      # exactly 24 bytes (last I is reserved)
_JUMP_INDEX_FORMAT = "<II"          # exactly 8 bytes
_JUMP_FORMAT = "<IIqq"              # exactly 24 bytes

assert struct.calcsize(_HEADER_FORMAT) == HEADER_SIZE
assert struct.calcsize(_NODE_LITERAL_FORMAT) == NODE_RECORD_SIZE
assert struct.calcsize(_NODE_CONCAT_FORMAT) == NODE_RECORD_SIZE
assert struct.calcsize(_JUMP_INDEX_FORMAT) == JUMP_INDEX_RECORD_SIZE
assert struct.calcsize(_JUMP_FORMAT) == JUMP_RECORD_SIZE


def header_pack(entry_count, root_id, total_points, node_offset, node_count,
                jump_index_offset, jump_data_offset, product_crc):
    """Build the fixed 48 byte product header."""
    return struct.pack(
        _HEADER_FORMAT,
        PRODUCT_MAGIC,
        entry_count,
        PRODUCT_VERSION,
        0,  # flags, reserved
        root_id,
        total_points,
        node_offset,
        node_count,
        jump_index_offset,
        jump_data_offset,
        product_crc,
        0,  # reserved 1
        0,  # reserved 2
    )


def header_unpack(buf):
    (magic, entry_count, version, flags, root_id, total_points,
     node_offset, node_count, jump_index_offset, jump_data_offset,
     product_crc, _r1, _r2) = struct.unpack(_HEADER_FORMAT, buf)
    return {
        "magic": magic,
        "entry_count": entry_count,
        "version": version,
        "flags": flags,
        "root_id": root_id,
        "total_points": total_points,
        "node_offset": node_offset,
        "node_count": node_count,
        "jump_index_offset": jump_index_offset,
        "jump_data_offset": jump_data_offset,
        "product_crc": product_crc,
        "reserved": (_r1, _r2),
    }


def literal_node_pack(value, origin, size=1):
    return struct.pack(_NODE_LITERAL_FORMAT, 0, value, origin, size)


def concat_node_pack(child_a, child_b, size):
    return struct.pack(_NODE_CONCAT_FORMAT, 1, child_a, child_b, 0, size)


def node_unpack(buf):
    kind = struct.unpack_from("<I", buf, 0)[0]
    if kind == 0:
        _kind, value, origin, size = struct.unpack(_NODE_LITERAL_FORMAT, buf)
        return 0, {"value": value, "origin": origin, "size": size}
    _kind, child_a, child_b, reserved, size = struct.unpack(
        _NODE_CONCAT_FORMAT, buf
    )
    return 1, {"a": child_a, "b": child_b, "size": size}


def jump_index_pack(offset, count):
    return struct.pack(_JUMP_INDEX_FORMAT, offset, count)


def jump_index_unpack(buf):
    return struct.unpack(_JUMP_INDEX_FORMAT, buf)


def jump_pack(node_id, child_id, lo, hi):
    """24 byte heavy jump record."""
    return struct.pack(_JUMP_FORMAT, node_id, child_id, lo, hi)


def jump_unpack(buf):
    return struct.unpack(_JUMP_FORMAT, buf)

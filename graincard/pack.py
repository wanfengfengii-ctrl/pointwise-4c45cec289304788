"""Product construction and the public :func:`pack` entry point."""

import zlib

from .codec import parse_source_roll
from .errors import Reject
from .format import (
    HEADER_SIZE,
    JUMP_INDEX_RECORD_SIZE,
    JUMP_RECORD_SIZE,
    MAX_CHUNK_BYTES,
    MAX_PRODUCT_BYTES,
    NODE_RECORD_SIZE,
    concat_node_pack,
    header_pack,
    jump_index_pack,
    jump_pack,
    literal_node_pack,
)


def _build_jumps(entries):
    """Build heavy-chain binary-lift jump tables.

    For every concat node the heavy child is the larger of its two
    children.  A jump record for power ``k`` says: following the heavy edge
    ``2**k`` times from this node reaches ``child``, and the destination
    subtree covers point offsets ``[lo, hi)`` of this node's sequence.

    A point descent crosses at most ``log2(2**40) = 40`` light edges, so
    every random lookup is provably bounded.
    """
    n = len(entries)
    sizes = [
        1 if e["kind"] == "lit" else e["size"] for e in entries
    ]
    heavy = [-1] * n
    for i, e in enumerate(entries):
        if e["kind"] == "cat":
            if sizes[e["a"]] >= sizes[e["b"]]:
                heavy[i] = e["a"]
            else:
                heavy[i] = e["b"]

    # jumps[i] is a list of (child_id, lo, hi) for k = 0, 1, 2, ...
    jumps = [[] for _ in range(n)]
    for i, e in enumerate(entries):
        if e["kind"] != "cat":
            continue
        h = heavy[i]
        size_left = sizes[e["a"]]
        if h == e["a"]:
            lo0, hi0 = 0, size_left
        else:
            lo0, hi0 = size_left, sizes[i]
        jumps[i].append((h, lo0, hi0))

        k = 1
        while True:
            prev_child, base_lo, _prev_hi = jumps[i][k - 1]
            # The 2**k jump exists only when the 2**(k-1) heavy descendant
            # itself still has a 2**(k-1) heavy jump to offer.
            if len(jumps[prev_child]) < k:
                break
            inner_child, inner_lo, inner_hi = jumps[prev_child][k - 1]
            lo = base_lo + inner_lo
            hi = base_lo + inner_hi
            jumps[i].append((inner_child, lo, hi))
            k += 1
    return sizes, heavy, jumps


def build_product(entries, total_points):
    """Serialize validated entries into a finished product byte string."""
    n = len(entries)
    sizes, _heavy, jumps = _build_jumps(entries)

    node_offset = HEADER_SIZE
    jump_index_offset = node_offset + n * NODE_RECORD_SIZE
    jump_data_offset = jump_index_offset + n * JUMP_INDEX_RECORD_SIZE

    # Pre-compute jump layout so index offsets are known.
    jump_layout = []  # (offset, count) per entry
    cursor = jump_data_offset
    for recs in jumps:
        count = len(recs)
        jump_layout.append((cursor - jump_data_offset, count))
        cursor += count * JUMP_RECORD_SIZE

    total_size = cursor
    if total_size > MAX_PRODUCT_BYTES:
        raise Reject("finished product exceeds 256 MiB")

    out = bytearray(total_size)

    # Node table.
    pos = node_offset
    for i, e in enumerate(entries):
        if e["kind"] == "lit":
            out[pos:pos + NODE_RECORD_SIZE] = literal_node_pack(
                e["value"], e["origin"], sizes[i]
            )
        else:
            out[pos:pos + NODE_RECORD_SIZE] = concat_node_pack(
                e["a"], e["b"], sizes[i]
            )
        pos += NODE_RECORD_SIZE

    # Jump index.
    assert pos == jump_index_offset
    for offset, count in jump_layout:
        out[pos:pos + JUMP_INDEX_RECORD_SIZE] = jump_index_pack(offset, count)
        pos += JUMP_INDEX_RECORD_SIZE

    # Jump data.
    assert pos == jump_data_offset
    for i, recs in enumerate(jumps):
        for child_id, lo, hi in recs:
            out[pos:pos + JUMP_RECORD_SIZE] = jump_pack(i, child_id, lo, hi)
            pos += JUMP_RECORD_SIZE
    assert pos == total_size

    product_crc = zlib.crc32(out[HEADER_SIZE:]) & 0xFFFFFFFF
    header = header_pack(
        entry_count=n,
        root_id=n - 1,
        total_points=total_points,
        node_offset=node_offset,
        node_count=n,
        jump_index_offset=jump_index_offset,
        jump_data_offset=jump_data_offset,
        product_crc=product_crc,
    )
    out[:HEADER_SIZE] = header
    return bytes(out)


def pack(chunks, append):
    """Cold-compress one GC01 source roll into a finished product.

    ``chunks`` is an iterable of ``bytes`` pieces, each at most 4 KiB.
    On success exactly one non-empty ``append(product)`` call is made and
    the number of expanded points is returned.  Any contract violation,
    including an oversize chunk, returns ``None`` after touching nothing.
    """
    try:
        pieces = []
        total = 0
        for chunk in chunks:
            if not isinstance(chunk, (bytes, bytearray, memoryview)):
                raise Reject("chunk is not bytes-like")
            chunk = bytes(chunk)
            if len(chunk) > MAX_CHUNK_BYTES:
                raise Reject("chunk exceeds 4 KiB")
            pieces.append(chunk)
            total += len(chunk)

        if total == 0:
            raise Reject("empty source roll")

        blob = b"".join(pieces)
        entries, total_points = parse_source_roll(blob)
        product = build_product(entries, total_points)

        if not product:
            raise Reject("zero-length product")
        append(product)
        return total_points
    except Reject:
        return None

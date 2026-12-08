"""Random-access readers over finished products.

The access side never holds source material: every decision is made from
product bytes obtained through the user supplied ``read(offset, n)``
callable.  :func:`reader` wraps a raw byte-offset reader and enforces the
32 KiB total-read budget for one cold inspection.
"""

from .format import (
    HEADER_SIZE,
    JUMP_INDEX_RECORD_SIZE,
    JUMP_RECORD_SIZE,
    MAX_READ_BUDGET,
    NODE_RECORD_SIZE,
    PRODUCT_MAGIC,
    PRODUCT_VERSION,
    header_unpack,
    jump_index_unpack,
    jump_unpack,
    node_unpack,
)

class BudgetExceeded(ValueError):
    """Raised when one cold inspection exceeds its total read budget."""


class _BudgetReader:
    """Callable reader enforcing the per-inspection byte budget.

    Instances are called as ``read(offset, n)`` and expose the cumulative
    ``bytes_read`` and the configured ``budget`` directly.
    """

    def __init__(self, raw, budget=MAX_READ_BUDGET):
        self._raw = raw
        self.budget = budget
        self.bytes_read = 0

    def __call__(self, offset, n):
        if not isinstance(n, int) or n <= 0:
            raise ValueError("read length must be a positive integer")
        if not isinstance(offset, int) or offset < 0:
            raise ValueError("read offset must be a non-negative integer")
        if self.bytes_read + n > self.budget:
            raise BudgetExceeded(
                "cold inspection read budget of %d bytes exceeded"
                % self.budget
            )
        data = self._raw(offset, n)
        if not isinstance(data, (bytes, bytearray, memoryview)) or len(data) != n:
            raise ValueError("reader returned an unexpected number of bytes")
        self.bytes_read += n
        return bytes(data)


def reader(raw, budget=MAX_READ_BUDGET):
    """Wrap a raw ``raw(offset, n) -> bytes`` reader with a read budget.

    Returns a callable whose ``bytes_read`` attribute reports the cumulative
    bytes consumed by one cold inspection and whose ``budget`` attribute is
    the enforced limit (default 32 KiB).
    """
    return _BudgetReader(raw, budget)


def _load_header(read):
    header = header_unpack(read(0, HEADER_SIZE))
    if header["magic"] != PRODUCT_MAGIC:
        raise ValueError("not a graincard product")
    if header["version"] != PRODUCT_VERSION:
        raise ValueError("corrupt product header")
    if header["node_count"] == 0 or header["root_id"] >= header["node_count"]:
        raise ValueError("corrupt product header")
    return header


def at(read, i):
    """Return point ``i`` as ``(sample_value, origin_bit_number)``.

    Only product bytes fetched through ``read`` are consulted.  An index
    outside ``[0, total_points)`` raises :class:`ValueError`.
    """
    if not isinstance(i, int) or i < 0:
        raise ValueError("point index must be a non-negative integer")

    header = _load_header(read)
    total = header["total_points"]
    if i >= total:
        raise ValueError(
            "point index %d out of range (0..%d)" % (i, total - 1)
        )

    node_cache = {}
    jump_cache = {}

    def load_node(node_id):
        if node_id not in node_cache:
            offset = header["node_offset"] + node_id * NODE_RECORD_SIZE
            node_cache[node_id] = node_unpack(read(offset, NODE_RECORD_SIZE))
        return node_cache[node_id]

    def load_jumps(node_id):
        """Return all heavy-jump records of a node in one read."""
        if node_id in jump_cache:
            return jump_cache[node_id]
        index_offset = (
            header["jump_index_offset"] + node_id * JUMP_INDEX_RECORD_SIZE
        )
        rel_offset, count = jump_index_unpack(
            read(index_offset, JUMP_INDEX_RECORD_SIZE)
        )
        base = header["jump_data_offset"] + rel_offset
        records = []
        if count:
            blob = read(base, count * JUMP_RECORD_SIZE)
            for slot in range(count):
                records.append(
                    jump_unpack(
                        blob[slot * JUMP_RECORD_SIZE:(slot + 1) * JUMP_RECORD_SIZE]
                    )
                )
        jump_cache[node_id] = records
        return records

    node_id = header["root_id"]
    d = i
    kind, info = load_node(node_id)

    # Heavy-light descent with binary lifting.  Every light edge leads to a
    # subtree at most half the parent's size, so a <= 2**40 point roll
    # needs no more than 40 light edges before reaching a literal.
    for _step in range(header["node_count"] + 1):
        if kind == 0:
            if d != 0:
                raise ValueError("corrupt literal node")
            return info["value"], info["origin"]

        _ak, a_info = load_node(info["a"])
        size_left = a_info["size"]
        heavy_is_a = size_left >= info["size"] - size_left

        records = load_jumps(node_id)
        if not records:
            raise ValueError("corrupt jump table")

        chosen = None
        for _node_id, child_id, lo, hi in reversed(records):
            if lo <= d < hi:
                chosen = (child_id, lo)
                break

        if chosen is not None:
            node_id, lo = chosen
            d -= lo
            kind, info = load_node(node_id)
            continue

        if heavy_is_a:
            if d < size_left:
                raise ValueError("corrupt heavy-chain interval")
            node_id = info["b"]
            d -= size_left
        else:
            if d >= size_left:
                raise ValueError("corrupt heavy-chain interval")
            node_id = info["a"]
        kind, info = load_node(node_id)

    raise ValueError("product descent failed to terminate")  # pragma: no cover

"""graincard: cold-read compressed inspection rolls.

Public API
----------

pack(chunks, append)
    Single-pass ingestion of a GC01 source roll delivered in <= 4 KiB
    byte pieces; appends one finished product and returns the expanded
    point count, or ``None`` for any contract violation.

at(read, i)
    Random access to point ``i`` of a finished product, returning
    ``(sample_value, origin_bit_number)``; raises :class:`ValueError`
    outside the product's point range.

reader(raw, budget=32768)
    Wrap a raw ``raw(offset, n) -> bytes`` callable so one cold
    inspection can never request more than the 32 KiB total budget.
"""

from .access import BudgetExceeded, at, reader
from .format import MAX_CHUNK_BYTES, MAX_PRODUCT_BYTES, MAX_READ_BUDGET
from .pack import pack

__all__ = [
    "at",
    "pack",
    "reader",
    "BudgetExceeded",
    "MAX_CHUNK_BYTES",
    "MAX_PRODUCT_BYTES",
    "MAX_READ_BUDGET",
]

__version__ = "1.0.0"

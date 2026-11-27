"""Shared helpers for the chapter scripts.

Every chapter script starts with

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

so that `from common import ...` works no matter which folder you run it from.
The Part 2 modules (luna_*) are imported explicitly where needed.
"""

from .utils import (BOOK_ROOT, DATA_ROOT, chapter_outputs, count_parameters, enumerateWithEstimate,
                    get_device, get_logger, outputs_dir, set_seed, try_import_matplotlib,
                    try_summary_writer)

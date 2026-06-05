# Setup Notes

Record any setup issues (and their resolutions) here as you encounter them.
This file is for your own troubleshooting record and for the SI/TA team to
reference if they need to help debug.

## Issue 1

**Problem:** `test_index_corpus_ingests_full_corpus` threw a `UnicodeDecodeError`
on Windows during pytest. The test fixture opens `data/corpus.jsonl` without
specifying an encoding, which causes Python to fall back to the Windows default
(`cp1252`). The corpus contains UTF-8 characters outside the cp1252 range
(byte `0x9d`), triggering:

```
UnicodeDecodeError: 'charmap' codec can't decode byte 0x9d in position 5543
```

**Resolution:** Add a `conftest.py` in the project root with:

```python
import os
os.environ["PYTHONUTF8"] = "1"
```

This is loaded by pytest before any fixture runs and forces UTF-8 as the
default encoding system-wide. Setting `PYTHONUTF8=1` via `set` did not work
because the terminal was PowerShell — the correct PowerShell syntax is
`$env:PYTHONUTF8="1"; pytest tests/ -v`, but the `conftest.py` approach is
cleaner and works for everyone without manual setup.

Note: this error is in the test fixture, not in `retrieval.py`. All `open()`
calls in `retrieval.py` already use `encoding="utf-8"` explicitly.
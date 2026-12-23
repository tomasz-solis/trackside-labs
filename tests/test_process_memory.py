"""The web service hands freed heap memory back to the OS on glibc, and does nothing elsewhere."""

import sys
from unittest.mock import Mock

import pytest

from src.utils import process_memory


def test_release_trims_every_arena_on_glibc(monkeypatch):
    libc = Mock()
    monkeypatch.setattr(process_memory, "_LIBC", libc)

    process_memory.release_freed_memory()

    libc.malloc_trim.assert_called_once_with(0)


def test_release_is_a_no_op_without_glibc(monkeypatch):
    monkeypatch.setattr(process_memory, "_LIBC", None)

    process_memory.release_freed_memory()


def test_no_c_library_is_loaded_off_linux(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")

    assert process_memory._load_glibc() is None


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="glibc runs on Linux only")
def test_linux_finds_both_glibc_calls():
    libc = process_memory._load_glibc()

    assert libc is not None
    assert libc.mallopt(process_memory._M_ARENA_MAX, 2) == 1  # mallopt returns 1 on success
    process_memory.release_freed_memory()

"""Tests run offline: a remote connection is refused at once, local ones still work."""

import socket

import pytest


def test_remote_connection_is_refused_without_waiting():
    with pytest.raises(ConnectionRefusedError, match="tests run offline"):
        socket.create_connection(("192.0.2.1", 443), timeout=5)  # TEST-NET-1, never routed


def test_local_connection_still_works():
    with socket.create_server(("127.0.0.1", 0)) as server:
        port = server.getsockname()[1]
        with socket.create_connection(("127.0.0.1", port), timeout=5):
            pass


@pytest.mark.live_fastf1
def test_live_fastf1_tests_get_the_real_network():
    assert socket.socket.connect is socket.SocketType.connect

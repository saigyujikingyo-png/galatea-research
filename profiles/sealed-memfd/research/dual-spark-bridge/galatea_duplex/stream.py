"""Reference socket carrier. Network performance claims use the registered transport."""
import socket
import threading

from .wire import Frame, PREFIX, frame_sizes


class SocketChannel:
    """One reader and independent serialized writers. A partial frame retires this connection."""

    def __init__(self, sock: socket.socket, *, timeout: float):
        if timeout <= 0:
            raise ValueError("finite positive I/O timeout required")
        self.sock = sock
        self.sock.settimeout(timeout)
        self._send_lock = threading.Lock()
        self._read_lock = threading.Lock()

    def close(self):
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()

    def _read(self, length):
        data = bytearray(length)
        remaining = memoryview(data)
        while remaining:
            n = self.sock.recv_into(remaining)
            if n == 0:
                raise EOFError("peer closed before the next complete frame")
            remaining = remaining[n:]
        return data

    def send(self, frame):
        parts = frame.parts()
        with self._send_lock:
            try:
                for part in parts:
                    if len(part):
                        self.sock.sendall(part)
            except BaseException:
                self.close()
                raise

    def receive(self):
        with self._read_lock:
            try:
                hlen, blen = frame_sizes(self._read(PREFIX.size))
                raw = self._read(hlen)
                header = Frame.parse_header(raw, blen)
                return Frame(header, memoryview(self._read(blen)).toreadonly())
            except BaseException:
                self.close()
                raise

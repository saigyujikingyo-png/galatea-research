"""Small records cross the station's already authenticated control socket. KV bytes take RegisteredLink."""
from station.ipc import send, receive
from .book import require


class Control:
    def __init__(self, sock, guard, role, allocation_sha256):
        self.sock, self.guard, self.role, self.pin = sock, guard, role, allocation_sha256
        self.sent = self.read = 0

    def tell(self, label, session, **data):
        self.sock.settimeout(self.guard())
        send(self.sock, dict(source=self.role, pin=self.pin, sequence=self.sent, label=label, session=session, data=data))
        self.sent += 1

    def take(self, label, session):
        self.sock.settimeout(self.guard())
        item = receive(self.sock, guard=self.guard)
        require((item["source"], item["pin"], item["sequence"], item["label"], item["session"]) ==
                ("B" if self.role == "A" else "A", self.pin, self.read, label, session), "wrong peer control record")
        self.read += 1
        return item["data"]

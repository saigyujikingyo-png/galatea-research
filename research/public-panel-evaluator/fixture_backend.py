"""Small public surrogate. No target model weights, target tokenizer or sealed panels."""
from contextlib import contextmanager
from functools import lru_cache
import io

import numpy as np
from PIL import Image
import torch

from sender_warmup import LocalReadout, SharedSender


FORMAT = "galatea.public-panel.cpu-checkpoint.v1"
LOCAL = "9b8b05ec8c30231659892e9a64720d82393ca6fb5f5b82c0c637dea391c059d4"
CUSTODIAN_FAKE = "48484b4d82763b675e75c0446b51f79b0b9b4b73f84a58be2cb63e21d6d4734e"
WIDTH = 16
VOCAB = 256


class Fixture:
    vocab = VOCAB
    choices = (ord("A"), ord("B"))

    def __init__(self, state):
        if state["format"] != FORMAT or state["width"] != WIDTH:
            raise ValueError("wrong fake checkpoint")
        self.sender = SharedSender(torch.zeros(WIDTH), key_dim=8)
        self.reader = LocalReadout(WIDTH, key_dim=8)
        self.sender.load_state_dict(state["sender"], strict=True)
        self.reader.load_state_dict(state["reader"], strict=True)
        self.sender.eval().requires_grad_(False)
        self.reader.eval().requires_grad_(False)
        self.table = state["byte_table"]
        self.head = state["head"]
        for p in (self.table, self.head):
            if p.shape != (VOCAB, WIDTH) or p.dtype != torch.float32 or not torch.isfinite(p).all():
                raise ValueError("invalid fake vocabulary")

    @lru_cache(maxsize=256)
    def tokens(self, text):
        ids = torch.tensor(list(text.encode("utf-8")), dtype=torch.long)
        vectors = self.table[ids]
        # Every UTF-8 byte contributes. Buckets retain order without storing long histories.
        chunks = vectors.tensor_split(min(8, len(ids)))
        return torch.stack([v.mean(0) for v in chunks])

    @contextmanager
    def source(self):
        def encode(pair, event, text, rgb, digest):
            text_rows = self.tokens(text)
            grid = np.asarray(rgb.resize((4, 4), Image.Resampling.BOX)).copy()
            pixels = torch.from_numpy(grid).long().reshape(16, 3)
            visual = (self.table[pixels[:, 0]] + self.table[pixels[:, 1]].roll(1, -1)
                      + self.table[pixels[:, 2]].roll(2, -1)) / 3
            rows = torch.cat((text_rows, visual))
            states = torch.stack((rows, rows.roll(1, -1)), dim=1).bfloat16()
            wire = self.sender(states)
            if wire.shape != (8, WIDTH) or wire.dtype != torch.bfloat16:
                raise ValueError("invalid sender wire")
            return event, wire
        yield encode

    @contextmanager
    def receiver(self):
        def read(text, condition, source):
            q = self.tokens(text).mean(0)
            question = torch.stack((q, q.roll(1, -1)))
            if condition == "off":
                if source is not None:
                    raise ValueError("unexpected source")
                hidden = question
            else:
                hidden = self.reader(question, source[1])
            return self.head @ hidden.mean(0)
        yield read


def open_backend(checkpoint_bytes, panel, digest):
    if panel not in (LOCAL, CUSTODIAN_FAKE):
        raise ValueError("unregistered fake panel")
    return Fixture(torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True))

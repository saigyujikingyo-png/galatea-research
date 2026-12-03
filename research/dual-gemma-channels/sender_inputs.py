"""Read original native token states under the pilot's existing signed provenance."""
from functools import lru_cache
import json

import torch

from campaign_import_pilot import PilotArchive
from native_alignment import read_row
from pilot_inputs import PILOT, REV, file_sha, require
from sender_module import BarePrompt, RightEvent


class PilotSenderInputs:
    def __init__(self, args):
        require(file_sha(args.pilot) == PILOT, "different pilot")
        self.archive = PilotArchive(args, json.loads(args.pilot.read_bytes()))
        self.run = self.archive.run

    def bind_cache(self, cache):
        for _, manifest in cache.parts.values():
            identity = manifest["runtime_identity"]
            require(identity["native_run"] == self.run and identity["native_manifests"] == self.archive.digests,
                    "receiver cache and original right/question captures differ")

    def _original(self, role, kind, key):
        folder, expected, entries = self.archive.roles[role]
        desc = entries[kind,key]
        content = read_row(folder, desc, expected[kind,key], "vllm-modelopt", 2816)
        return desc,content["actual"]

    @lru_cache(maxsize=12)
    def right(self, event):
        row, actual = self._original("source","right",event)
        hidden = torch.stack([actual["layer_24"],actual["layer_30"]],dim=1)
        return RightEvent(event,row["pair"],self.run,row["physical_uid"],row["sha256"],REV,hidden)

    @lru_cache(maxsize=10)
    def prompt(self, kind, key):
        require(kind in ("question","anchor"),"selector needs the bare request")
        row, actual = self._original("receiver",kind,key)
        require(row["event"] is None and row["target"] is None and row["png_sha256"] is None
                and not row["image_rows"] and row["lexical_ids_sha256"] == row["expanded_ids_sha256"],
                "selector got context beyond the bare request")
        result = BarePrompt(key,kind,self.run,row["physical_uid"],row["sha256"],row["expanded_ids_sha256"])
        result.verify(actual["embed_ids"].unsqueeze(0))
        return result

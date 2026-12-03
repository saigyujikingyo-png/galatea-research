"""Before any private request, check physical assets and identities. This performs zero model forwards."""
import hashlib
import json
import platform

import torch

from target_readout import canonical, digest, require
from target_site import open_target


def probe(profile,pins,child,raw):
    with open_target(profile,profile["panel"],profile["checkpoint"],pins,child,raw,{}) as target:
        from fixed_o300 import board
        from paired_run import open_base
        from pilot_inputs import inputs_identity
        actual=board(target.site.a)
        require(actual==target.binding["board"],"different receiving board")
        base=open_base(target.site.a)
        model_files=inputs_identity(target.site.a.model,weights=True)
        source=target.site.source_preflight()
        require(source["model_files_sha256"]==canonical(model_files),"source/receiver model files differ")
        return {"schema":"galatea.private-evaluation.native-preflight.v1","status":"REGISTERED_NO_FORWARD",
                "panel_sha256":profile["panel"],"checkpoint_sha256":digest(raw),"prepared_sha256":profile["prepared_sha256"],
                "training_sha256":profile["training_sha256"],"cold_sha256":profile["cold_sha256"],
                "o300_sha256":base.original["terminal"]["checkpoint_sha256"],"sender_sha256":target.revision,
                "receiver_gpu_uuid_sha256":digest(actual["uuid"].lower().removeprefix("gpu-").encode()),
                "sm":actual["sm"],"sender_device":str(target.model.base.center.device),"threads":torch.get_num_threads(),
                "torch":str(torch.__version__),"host_os":platform.system(),"host_arch":platform.machine(),
                "source":source,"issued_code_sha256":canonical(pins),"model_files_sha256":canonical(model_files),
                "actual_model_forwards":0,"receiver_maps_observed":0,"private_stdin_read":False}

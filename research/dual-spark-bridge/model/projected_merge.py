"""Observe the two admitted edge projections at Gemma's eager embedding merge."""
from dataclasses import asdict

import torch
from .live_look import canonical, digest
from .payload import require

BOI, IMAGE, EOI = 255999, 258880, 258882


def sentinels(tensor):
    words = tensor.detach().reshape(-1).view(torch.int16)
    return [int(words[i]) & 0xffff for i in (0, len(words)//2, len(words)-1)]


def control(uid, binding, edge, edge_pin, crops):
    return dict(client_uid=uid, nonce=binding.donor_nonce, edge=edge, edge_sha256=edge_pin,
                rows=[len(t) for _,t in crops], sentinels=[sentinels(t) for _,t in crops])


def expected_image_rows(plan, binding, ids):
    edge = plan["edge"]
    require(binding.layout == "event30" and edge["look"]["ref"] == asdict(binding.ref)
            and digest(canonical(edge)) == plan["edge_sha256"] and binding.donor_nonce == plan["nonce"]
            and len(edge["crops"]) == len(plan["rows"]) == len(plan["sentinels"]) == 2, "projected LOOK control")
    rows = []
    pos = binding.start
    for crop, n, words in zip(edge["crops"],plan["rows"],plan["sentinels"],strict=True):
        require(type(n) is int and 0 < n <= crop["max_soft_tokens"]
                and ids[pos:pos+n+2] == [BOI]+[IMAGE]*n+[EOI], "projected LOOK sentinels or extent")
        rows.append(dict(source_sha256=crop["source_sha256"],sha256=crop["payload_sha256"],
                         start=pos+1, end=pos+1+n, bytes=n*2816*2, shape=[n,2816],
                         dtype="torch.bfloat16", modality="prompt_embeds", sentinels=words, merged_sha256=crop["payload_sha256"]))
        pos += n+2
    require(pos == binding.end and not any(t in (BOI,IMAGE,EOI) for t in ids[:binding.start]+ids[pos:]),
            "unbound visual positions")
    return rows


def install_projected(session, p, plan):
    from pilot_worker import cpu, same, tensor_sha
    native = session.native_embed
    uid, nonce = p["client_uid"], p["nonce"]
    require(callable(native) and p["capture"] and uid and uid == plan["client_uid"]
            and nonce == plan["nonce"], "different projected capture")
    expected = expected_image_rows(plan,p["binding"],p["ids"])
    probe = p["probe"]

    def current():
        session.check_request(p)
        runner = p["runner"]
        scheduled = list(runner.input_batch.req_ids)
        require(len(scheduled) == 1 and (scheduled[0] == uid or scheduled[0].startswith(uid+"-")),
                "foreign scheduled projected LOOK")
        request = runner.requests[scheduled[0]]
        tags = request.sampling_params.extra_args or {}
        require(request.sampling_params.max_tokens == 1 and tags.get("gemma_pilot") == tags.get("native_kv_nonce") == nonce
                and list(request.prompt_token_ids) == p["ids"] and
                list(map(int,runner.query_start_loc.np[:2])) == [0,len(p["ids"])] and
                int(runner.input_batch.num_computed_tokens_cpu[0]) == 0, "foreign or partial projected prefill")
        return scheduled[0]

    def merge(input_ids, multimodal_embeddings=None, *, is_multimodal=None):
        worker_uid = current()
        ids = cpu(input_ids)
        require(ids.dtype in (torch.int32,torch.int64) and ids.tolist() == p["ids"] and isinstance(is_multimodal,torch.Tensor)
                and is_multimodal.dtype == torch.bool and torch.equal(cpu(is_multimodal), ids == IMAGE)
                and isinstance(multimodal_embeddings,(tuple,list)) and len(multimodal_embeddings) == 2,
                "projected LOOK merge inputs or mask")
        require(not {"encoded_image","pixels","patch_positions"}.intersection(probe.active["fields"]),
                "unexpected local tower for projected LOOK")
        receipts = []
        for image,row in zip(multimodal_embeddings,expected,strict=True):
            require(isinstance(image,torch.Tensor) and image.dtype == torch.bfloat16
                    and image.shape == (row["end"]-row["start"],2816), "edge projection dimensions or dtype")
            require(getattr(image,"modality",None) == "prompt_embeds", "foreign merger modality")
            actual = dict(source_sha256=row["source_sha256"], start=row["start"], end=row["end"],
                          sha256=tensor_sha(image), bytes=image.numel()*image.element_size(),
                          dtype=str(image.dtype), modality=image.modality, shape=list(image.shape), sentinels=sentinels(image))
            require(all(row[k] == v for k,v in actual.items()), "actual merger input differs from admitted edge projection")
            receipts.append(actual)
        out = native(input_ids,multimodal_embeddings=multimodal_embeddings,is_multimodal=is_multimodal)
        require(out.dtype == torch.bfloat16 and out.shape == (len(ids),2816), "projected merge output extent")
        for image,row in zip(multimodal_embeddings,receipts,strict=True):
            merged = out[row["start"]:row["end"]]
            row["merged_sha256"] = tensor_sha(merged)
            require(same(merged,image) and row["merged_sha256"] == row["sha256"],
                    "projection did not reach its merged rows")
        # PilotObserver.forward independently hashes the actual forward's inputs_embeds.
        with session.control:
            require(current() == worker_uid, "projected request changed during merge")
            probe.record("embed_ids",ids)
            probe.record("embeddings_sha256",tensor_sha(out))
            probe.record("projected_merge",dict(client_uid=uid,worker_uid=worker_uid,nonce=nonce,
                         edge_sha256=plan["edge_sha256"],images=receipts,origin="edge_projection"))
        return out

    original = probe.model.embed_input_ids
    probe.model.embed_input_ids = merge
    p["stack"].callback(setattr,probe.model,"embed_input_ids",original)

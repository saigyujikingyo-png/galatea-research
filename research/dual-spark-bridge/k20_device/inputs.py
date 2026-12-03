"""Open the registered, answer-free K20 panel and bind each B donor to its own text."""
from dataclasses import dataclass
import json
from pathlib import Path
import struct
from zipfile import ZipFile

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer
from ring_attention import Layout
from ring_inputs import PREFIX, TEMPLATE, TOKENIZER, canonical, checked, digest, ref_for

DEVICE = "d7f757ea9ff38e7db8f305ac81a861ad31a855eaec83631178399425a76c9e43"
BOOK = "ccce0d8f7e7936285e964d7aa855ef6672ff8e31c467e85c0d0828cfb0835bc9"
SCIENCE = "5dc5f5b511184db9ff3341dd2b65ab5f9b26806d27703869948d028cf9b27e05"
ATTENTION = "637ff4bb556b117d794f9bd24691d63c7479e90633167828e3314c34cb9ec89e"
PREFILL = "2d1f0c8c18533a4900be410e768e722acdaba536dff9ed1d5de95f3424ddcdf4"
ARMS = ("native_1", "native_2", "ring_0", "ring_1", "ring_16")
SAMPLE = dict(max_tokens=1, temperature=0, ignore_eos=False, stop_token_ids=[])
REV = "a19cfe00be84568a6867111c9a68c9c44fdcffe6"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def ids_sha(ids):
    return digest(struct.pack(f"<{len(ids)}I", *ids))


def uid(ticket, arm, ident):
    return digest(canonical([ticket, "A5", arm, ident]))[:32]


@dataclass(frozen=True)
class Donor:
    original: dict
    ref: object
    ids: tuple
    start: int
    end: int

    def source(self):
        return {k:self.original[k] for k in ("source_id", "version", "content_sha256")}


class Panel:
    def __init__(self, archive, tokenizer, science_manifest):
        from public_runner.book import verify_science

        # Check the external manifest and the seven modules that the station actually imports.
        checked(Path(science_manifest), SCIENCE)
        verify_science()
        archive = Path(archive)
        checked(archive, DEVICE)
        with ZipFile(archive) as z:
            require(sorted(z.namelist()) == ["INPUT.json", "inputs.jsonl", "ring.jsonl"], "wrong device members")
            self.meta = json.loads(z.read("INPUT.json"))
            prompts, ring = z.read("inputs.jsonl"), z.read("ring.jsonl")
        self.inputs = list(map(json.loads,prompts.splitlines()))
        sources = list(map(json.loads,ring.splitlines()))
        require(self.meta["arms"] == list(ARMS) and self.meta["revision"] == REV
                and self.meta["ordered_inputs_sha256"] == digest(prompts)
                and self.meta["ring_sources_sha256"] == digest(ring), "different input book")
        tokenizer = Path(tokenizer)
        require((self.meta["tokenizer_sha256"],self.meta["template_sha256"]) == (TOKENIZER,TEMPLATE), "tokenizer pins")
        tok = Tokenizer.from_buffer(checked(tokenizer/"tokenizer.json", TOKENIZER))
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
        template = env.from_string(checked(tokenizer/"chat_template.jinja", TEMPLATE).decode())
        require([r["index"] for r in self.inputs] == list(range(1,21)), "question order")
        for r in self.inputs:
            ids = tok.encode(r["rendered"], add_special_tokens=False).ids
            require(ids == r["input_ids"] and ids_sha(ids) == r["input_ids_sha256"] and len(ids) == r["tokens"]
                    and digest(r["rendered"].encode()) == r["rendered_sha256"], "physical A prompt differs")
        require([s["source_id"] for s in sources] == self.meta["ring_source_order"]
                and len(set(self.meta["ring_source_order"])) == 16, "source order")
        self.donors = []
        for s in sources:
            require(digest(s["content"].encode()) == s["content_sha256"] and s["version"] == 1, "source changed")
            text = template.render(messages=[{"role":"user", "content":s["content"]}], bos_token="<bos>",
                                   enable_thinking=False, add_generation_prompt=False)
            ids = tuple(tok.encode(text, add_special_tokens=False).ids)
            require(ids[:4] == (*PREFIX,107) and ids[-2:] == (106,107), "source turn delimiters")
            self.donors.append(Donor(s, ref_for(s["source_id"]), ids, len(PREFIX), len(ids)-2))
        require(len({d.ids for d in self.donors}) == 16, "duplicate donor input")
        self.tokenizer = tok

    def layout(self, question, count):
        require(count in (0,1,16), "unregistered occupancy")
        sources = [(d.ref, d.start, d.end) for d in self.donors[:count]]
        layout = Layout.ordered(len(question["input_ids"]), sources, prefix=len(PREFIX))
        require(layout.question_start + layout.local_tokens - layout.prefix <= 1024, "logical context exceeds profile")
        return layout

    def budget(self):
        spans = [d.end-d.start for d in self.donors]
        return dict(A_single_token=100, B_source_capture=16, A_ready=16, A_retract=16, updates=0,
                    A_physical_prefill_tokens=len(ARMS)*sum(q["tokens"] for q in self.inputs),
                    A_occupancy_inspections=len(ARMS)*len(self.donors), A_withdrawal_inspections=2*len(self.donors),
                    event_frames=16, ready_frames=16, retraction_frames=16, retracted_frames=16,
                    B_physical_prefill_tokens=sum(len(d.ids) for d in self.donors), B_spans=spans,
                    event30_tensor_bytes=sum(spans)*(5*2*512 + 25*8*256)*2*2, receiver_source_uses=20*(1+16),
                    maximum_A_logical_tokens=max(q["tokens"] for q in self.inputs)+sum(spans),
                    native_vocabulary_elements=100*262144,
                    native_output_bytes_bf16_or_fp32=[100*262144*2,100*262144*4])

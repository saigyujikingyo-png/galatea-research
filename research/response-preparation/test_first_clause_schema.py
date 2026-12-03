"""Validate the Node-exported corpus with JSON Schema and the actual auto backend.

CPU grammar membership only: no LLM, model tokenizer, generation, GPU tensor,
network, or fallback to a hand-written validator. Run under the owned outer
runner. Missing dependencies/API/route evidence produce FAILED/nonzero; they
never count as an expected rejection. JSON Schema is not the full Core codec.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def pin(path: str | Path) -> dict:
    p = Path(path).resolve(strict=True)
    raw = p.read_bytes()
    return {"path": str(p), "bytes": len(raw), "sha256": digest(raw)}


class ByteTokenizer:
    """A lossless synthetic vocabulary, not the service model's tokenizer."""
    eos_token_id = 256
    bos_token_id = None
    tokens = [bytes([value]) for value in range(256)] + [b"<eos>"]
    special_token_ids = [256]

    def __call__(self, value):
        return list(value if isinstance(value, bytes) else value.encode("utf-8"))


def native_checker(schema: dict, selected: str, config, detail: dict):
    if selected == "guidance":
        import llguidance as llg
        from vllm.v1.structured_output.backend_guidance import serialize_guidance_grammar
        from vllm.v1.structured_output.backend_types import StructuredOutputOptions

        # Use the installed vLLM serializer with the same effective config.
        grammar = serialize_guidance_grammar(
            StructuredOutputOptions.JSON, schema,
            disable_any_whitespace=config.disable_any_whitespace,
            disable_additional_properties=config.disable_additional_properties,
        )
        tokenizer = llg.LLTokenizer(llg.TokenizerWrapper(ByteTokenizer()), slices=[])
        base = llg.LLMatcher(tokenizer, grammar)
        if base.is_error():
            raise RuntimeError("GUIDANCE_COMPILE: " + base.get_error())
        detail["grammarSha256"] = digest(grammar.encode("utf-8"))
        detail["grammarWarnings"] = base.get_grammar_warnings()

        def accepts(raw: bytes):
            tokens = tokenizer.tokenize_bytes(raw, parse_special=False)
            if tokenizer.decode_bytes(tokens) != raw:
                raise RuntimeError("SYNTHETIC_TOKENIZER_NOT_LOSSLESS")
            matcher = base.deep_copy()
            consumed = matcher.try_consume_tokens(tokens)
            # A normal prefix rejection may return fewer tokens; an error state
            # may mean a native/resource failure and must not pass a negative case.
            if matcher.is_error():
                raise RuntimeError("GUIDANCE_MATCHER: " + matcher.get_error())
            accepting = matcher.is_accepting()
            accepted = consumed == len(tokens) and accepting
            return accepted, {"consumedTokens": consumed, "totalTokens": len(tokens),
                              "isAccepting": accepting, "isError": False, "error": None}
        return accepts
    if selected == "xgrammar":
        import xgrammar as xgr

        info = xgr.TokenizerInfo(ByteTokenizer.tokens, xgr.VocabType.RAW,
                                 stop_token_ids=[ByteTokenizer.eos_token_id])
        compiler = xgr.GrammarCompiler(info, max_threads=1, cache_enabled=False)
        grammar = compiler.compile_json_schema(
            schema, any_whitespace=not config.disable_any_whitespace,
            separators=(",", ":") if config.disable_any_whitespace else None,
        )

        def accepts(raw: bytes):
            matcher = xgr.GrammarMatcher(grammar)
            consumed = matcher.accept_string(raw)
            complete = matcher.is_completed()
            return consumed and complete, {"allBytesAccepted": consumed, "isCompleted": complete}
        return accepts
    raise RuntimeError("UNSUPPORTED_ACTUAL_BACKEND: " + str(selected))


def validate(args, result: dict) -> None:
    raw = args.corpus.read_bytes()
    result["corpusSha256"] = digest(raw)
    if result["corpusSha256"] != args.corpus_sha256:
        raise RuntimeError("CORPUS_SHA256")
    corpus = json.loads(raw)
    if corpus.get("kind") != "first-clause-schema-corpus-v1" or corpus.get("version") != 1:
        raise RuntimeError("CORPUS_KIND")
    rows, schemas = corpus["cases"], corpus["schemas"]
    if len(rows) != 66 or len({row["id"] for row in rows}) != 66 or set(schemas) != {"ordinary", "visual"}:
        raise RuntimeError("CORPUS_SCOPE")
    for row in rows:
        if type(row["expected"]) is not bool or type(row["visual"]) is not bool or not isinstance(row["raw"], str):
            raise RuntimeError("CORPUS_CASE")
    result["caseCount"] = len(rows)
    result["corpusSourcePins"] = corpus["sourcePins"]
    result["cases"] = [{"id": row["id"], "visual": row["visual"], "expected": row["expected"],
        "rawSha256": digest(row["raw"].encode("utf-8")), "jsonschemaAccepted": None,
        "nativeAccepted": None, "selectedBackend": None} for row in rows]
    result["versions"]["jsonschema"] = importlib.metadata.version("jsonschema")
    from jsonschema import Draft202012Validator

    result["phases"]["jsonschema"] = "FAILED"  # Schema checking is now attempted.
    validators = {}
    for name, schema in schemas.items():
        Draft202012Validator.check_schema(schema)
        validators[name] = Draft202012Validator(schema)
    for row, outcome in zip(rows, result["cases"]):
        name = "visual" if row["visual"] else "ordinary"
        outcome["jsonschemaAccepted"] = validators[name].is_valid(json.loads(row["raw"]))
    result["phases"]["jsonschema"] = "PASS" if all(
        row["jsonschemaAccepted"] == row["expected"] for row in result["cases"]) else "FAILED"

    # Call the actual installed selector; do not approximate auto with two feature predicates.
    for package in ("vllm", "xgrammar", "llguidance", "transformers", "tokenizers"):
        result["versions"][package] = importlib.metadata.version(package)
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast
    from vllm.config import StructuredOutputsConfig
    from vllm.sampling_params import SamplingParams, StructuredOutputsParams

    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(
        WordLevel({"[UNK]": 0, "[EOS]": 1}, unk_token="[UNK]")),
        unk_token="[UNK]", eos_token="[EOS]")
    result["autoTokenizerClass"] = type(tokenizer).__module__ + "." + type(tokenizer).__name__
    for name in ("vllm.sampling_params", "vllm.v1.structured_output.backend_xgrammar",
                 "vllm.v1.structured_output.backend_guidance"):
        module = importlib.import_module(name)
        result["sourcePins"][name] = pin(module.__file__)
    result["phases"]["native"] = "FAILED"  # Route/compilation/membership are now attempted.
    for name, schema in schemas.items():
        config = StructuredOutputsConfig(backend="auto")
        params = SamplingParams(structured_outputs=StructuredOutputsParams(json=schema))
        params._validate_structured_outputs(SimpleNamespace(is_diffusion=False), config, tokenizer)
        selected = params.structured_outputs._backend
        detail = {"selectedBackend": selected,
                  "backendWasAuto": params.structured_outputs._backend_was_auto,
                  "schemaSha256": digest(json.dumps(schema, ensure_ascii=False, separators=(",", ":")).encode("utf-8")),
                  "disableAnyWhitespace": config.disable_any_whitespace,
                  "disableAdditionalProperties": config.disable_additional_properties}
        result["schemas"][name] = detail
        if detail["backendWasAuto"] is not True:
            raise RuntimeError("AUTO_ROUTE_NOT_OBSERVED")
        accepts = native_checker(schema, selected, config, detail)
        for row, outcome in zip(rows, result["cases"]):
            if ("visual" if row["visual"] else "ordinary") != name:
                continue
            outcome["selectedBackend"] = selected
            outcome["nativeAccepted"], outcome["nativeDetails"] = accepts(row["raw"].encode("utf-8"))
    result["phases"]["native"] = "PASS" if all(
        row["nativeAccepted"] == row["expected"] for row in result["cases"]) else "FAILED"
    result["allPassed"] = all(value == "PASS" for value in result["phases"].values())
    result["status"] = "PASS" if result["allPassed"] else "FAILED"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--corpus-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.output.is_absolute() or args.output.exists():
        parser.error("--output must be a fresh absolute file")
    result = {"kind": "first-clause-schema-validation-v1", "status": "FAILED", "allPassed": False,
              "caseCount": 0, "corpusSha256": None, "cases": [], "schemas": {}, "versions": {},
              "sourcePins": {"validatorScript": pin(__file__)},
              "phases": {"jsonschema": "NOT_RUN", "native": "NOT_RUN"}, "nativeError": None,
              "scope": "synthetic tokenizer / CPU grammar membership; not model generation or all Core wire rules"}
    try:
        validate(args, result)
    except Exception as error:
        result["nativeError"] = {"type": type(error).__name__, "message": str(error)}
        traceback.print_exc()
    finally:
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    print(json.dumps({"status": result["status"], "allPassed": result["allPassed"],
                      "caseCount": result["caseCount"], "phases": result["phases"]}))
    return 0 if result["allPassed"] else 1


if __name__ == "__main__":
    sys.exit(main())

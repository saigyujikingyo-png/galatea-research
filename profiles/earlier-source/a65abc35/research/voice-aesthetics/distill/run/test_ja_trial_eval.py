"""Run the registered CLI on synthetic panels and checkpoints. No GPU, playback or network access."""

import contextlib
import functools
import hashlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

import ja_trial_eval as trial
import test_ja_language_render as tiny


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(trial.historical.json_bytes(value))


def cli(action, **options):
    argv = [action]
    for key, val in options.items():
        if val is None or val is False:
            continue
        argv.append("--" + key.replace("_", "-"))
        if val is not True:
            argv.append(str(val))
    with contextlib.redirect_stdout(io.StringIO()):
        return trial.main(argv)


def recognize(opts):
    rows = []
    for job in trial.historical.lg.read_jsonl(opts.items):
        arm = job["job_id"].split("/")[0]
        # Fixed synthetic recognizer errors exercise the scoring and tie-break without using Whisper.
        text = "雨です" if arm.startswith(("epoch8", "full-ja", "full-auto")) else job["text"]
        rows.append(
            dict(job_id=job["job_id"], engine="whisper", language="ja", transcript=text, seconds=job["seconds"])
        )
    opts.out.write_bytes(b"".join(trial.historical.json_bytes(v) for v in rows))


def load_trial(model, directory, master, files):
    runtime, generate = tiny.tiny_loader(model, directory, master, files)
    if directory.name.startswith("checkpoint-epoch-"):
        core = generate.args[0]
        core.load_state_dict(load_file(str(directory / "model.safetensors")), strict=True)
    return runtime, generate


class Trial:
    def __init__(self, root):
        self.root = root
        self.data = root / "fixture"
        tiny.inputs(self.data)
        self.assets = self.data / "assets.json"
        self.base = self.data / "base"
        self.master = self.data / "master.wav"
        self.epoch8 = self.data / "epoch8"
        self.old = self.data
        self.old_score = root / "old-score.json"
        self.known = self.data / "panel.json"
        self.fresh = root / "fresh.json"
        self.fit_dir = root / "fit"
        self.plan = root / "plan.json"
        self.terms = trial.render_base.VA / "tools/ja_terms.json"
        base_config = {"tts_model_type": "base", "talker_config": {}}
        assets = trial.read(self.assets)
        put(self.base / "config.json", base_config)
        assets["base"]["files"]["config.json"] = trial.sha(self.base / "config.json")
        put(self.assets, assets)
        fresh = {
            "schema": "galatea.ja-language-panel.v1",
            "items": [
                {"id": "new-01", "seed": 18, "text": "花の色は何色ですか。"},
                {"id": "new-02", "seed": 65, "text": "星を二つ数えました。"},
                {"id": "new-03", "seed": 73, "text": "朝のお茶を飲みます。"},
            ],
        }
        put(self.fresh, fresh)
        selected_source = hashlib.sha256(b"synthetic training index").hexdigest()
        source_dev = hashlib.sha256(b"synthetic dev index").hexdigest()
        order = hashlib.sha256(b"synthetic repeated order").hexdigest()
        self.train_plan = root / "training-plan.json"
        put(
            self.train_plan,
            {
                "arms": list(trial.ARMS),
                "real_languages": {"ja": 1, "zh": 2, "en": 1},
                "examples": 4,
                "epochs": 4,
                "updates_per_arm": 4,
                "known_panel_sha256": trial.sha(self.known),
                "source_train_sha256": selected_source,
                "source_dev_sha256": source_dev,
            },
        )
        self.proof = root / "screen.json"
        put(
            self.proof,
            {
                "count": 3,
                "panel_sha256": trial.sha(self.fresh),
                "original_train_sha256": selected_source,
                "original_dev_sha256": source_dev,
                "known_panel_sha256": trial.sha(self.known),
                "overlapping_ids": 0,
                "overlapping_normalized_texts": 0,
            },
        )
        put(
            self.train_plan,
            trial.read(self.train_plan)
            | {"holdout_proof_sha256": trial.sha(self.proof), "heldout_panel_sha256": trial.sha(self.fresh)},
        )
        arms = {}
        for index, arm in enumerate(trial.ARMS):
            loc = self.fit_dir / arm / "checkpoint-epoch-3"
            shutil.copytree(self.base, loc)
            config = trial.read(self.base / "config.json")
            config["tts_model_type"] = "custom_voice"
            config["talker_config"] = {
                "spk_id": {trial.render_base.SPEAKER: 3000},
                "spk_is_dialect": {trial.render_base.SPEAKER: False},
            }
            put(loc / "config.json", config)
            torch.manual_seed(777)
            core = tiny.TinyCore("epoch8")
            with torch.no_grad():
                core.talker.codec_head.weight[0, 0] = index
            save_file(
                {k: v.detach().contiguous().clone() for k, v in core.state_dict().items()},
                str(loc / "model.safetensors"),
            )
            model_sha = trial.sha(loc / "model.safetensors")
            # Identity-only synthetic sidecar. The native tiny renderer independently exercises its style adapter.
            (loc / "style_adapter.safetensors").write_bytes(("synthetic-" + arm).encode())
            style_sha = trial.sha(loc / "style_adapter.safetensors")
            put(
                loc / "style_adapter.json", {"checkpoint": {"model_sha256": model_sha}, "weights_sha256": style_sha}
            )
            counts = {
                f"{lang}/{'Japanese' if lang == 'ja' and arm.endswith('-ja') else 'Auto'}": 4 * n
                for lang, n in {"ja": 1, "zh": 2, "en": 1}.items()
            }
            rr = {"physical_prefixes": counts, "actual_examples": 16, "optimizer_steps": 4, "order_sha256": order}
            ck = {
                "dir": loc.name,
                "epoch": 3,
                "model_file": "model.safetensors",
                "model_sha256": model_sha,
                "style_adapter_sha256": style_sha,
                "trial_readback": rr,
            }
            if arm.startswith("lora-"):
                (loc / "ja_lora.safetensors").write_bytes(("synthetic-factors-" + arm).encode())
                ck["ja_lora_sha256"] = trial.sha(loc / "ja_lora.safetensors")
            receipt = loc.parent / "g6_run_receipt.json"
            put(
                receipt,
                {
                    "outcome": "completed",
                    "exit_code": 0,
                    "checkpoints": [{"epoch": i} for i in range(3)] + [ck],
                    "run": {"ja_trial": {"arm": arm, "train_sha256": selected_source}},
                },
            )
            arms[arm] = {
                "checkpoint": str(loc.resolve()),
                "checkpoint_sha256": model_sha,
                "style_sha256": style_sha,
                "receipt_sha256": trial.sha(receipt),
                "readback": rr,
            }
        put(
            self.fit_dir / "complete.json",
            {"plan_sha256": trial.sha(self.train_plan), "arms": arms, "elapsed_seconds": 1.0},
        )
        self.fit_sha = trial.sha(self.fit_dir / "complete.json")
        # These miniature historical sources are built only for this test; production accepts the immutable 39-case return.
        for m in ("base", "epoch8"):
            with contextlib.redirect_stdout(io.StringIO()):
                tiny.run_cli(self.data, m)
        with patch.object(trial.historical.lg.qc_ja, "cmd_asr", recognize):
            trial.historical.transcribe(
                self.known, self.assets, self.old / "renders", self.data / "whisper", self.old / "asr", "cpu"
            )
        old = trial.historical.score(self.known, self.assets, self.old / "renders", self.old / "asr", self.terms)
        put(self.old_score, old)
        ret = self.old / "RETURN_READY.json"
        put(
            ret,
            {
                "schema": "galatea.ja-language-return.v1",
                "panel_size": 3,
                "expected_utterances": 12,
                "render_sha256": {a: s["render_sha256"] for a, s in old["renders"].items()},
                "asr_receipt_sha256": trial.sha(self.old / "asr/receipt.json"),
            },
        )
        self.freeze = dict(
            train_plan=self.train_plan,
            train_sha=trial.sha(self.train_plan),
            known=self.known,
            known_sha=trial.sha(self.known),
            fresh=self.fresh,
            fresh_sha=trial.sha(self.fresh),
            proof=self.proof,
            proof_sha=trial.sha(self.proof),
            assets=self.assets,
            assets_sha=trial.sha(self.assets),
            old_score_sha=trial.sha(self.old_score),
            old_return_sha=trial.sha(ret),
            cpu_fixture=True,
            out=self.plan,
        )
        self.plan_sha = cli("plan", **self.freeze)["plan_sha256"]
        self.common = dict(plan=self.plan, plan_sha=self.plan_sha, fit_sha=self.fit_sha)
        self.selection = {}

    def render_options(self, phase):
        base = self.common | dict(
            phase=phase,
            panel=self.known if phase == "known" else self.fresh,
            assets=self.assets,
            fit_dir=self.fit_dir,
        )
        return base if phase == "known" else base | self.selection

    def render_phase(self, phase, voices):
        options = self.render_options(phase)
        renders = self.root / phase / "renders"
        with patch.object(trial, "render", functools.partial(trial.render, loader=load_trial)):
            for arm in voices:
                opts = dict(
                    model=arm,
                    language="Japanese",
                    base=self.base,
                    master=self.master,
                    epoch8=self.epoch8,
                    out=renders,
                )
                cli("render", **options, **opts)
                check = cli("render", **options, **opts)
                assert check["disposition"] == "verified_existing"
        return renders

    def grade_phase(self, phase, voices):
        loc = self.root / phase
        renders = self.render_phase(phase, voices)
        opts = self.render_options(phase)
        asr = loc / "asr"
        with patch.object(trial.historical.lg.qc_ja, "cmd_asr", recognize):
            cli("transcribe", **opts, renders=renders, asr_model=self.data / "whisper", device="cpu", out=asr)
        history = dict(known=self.known, history=self.old, old_score=self.old_score) if phase == "known" else {}
        hidden = loc / "judge"
        keys = loc / "private/key.json"
        artifact = cli(
            "blind",
            **opts,
            renders=renders,
            asr_dir=asr,
            asr_sha=trial.sha(asr / "receipt.json"),
            key=keys,
            out=hidden,
            **history,
        )
        masked = (hidden / "manifest.json").read_text(encoding="utf-8")
        assert all(x not in masked for x in (*trial.ARMS, "epoch8", "base-japanese"))
        report = loc / "blind-score.json"
        score_opts = dict(
            blind_root=hidden,
            plan_sha=self.plan_sha,
            manifest_sha=artifact["blind_manifest_sha256"],
            panel=opts["panel"],
            terms=self.terms,
            out=report,
        )
        score = cli("score", **score_opts)
        assert score["items"] == 3 * len(voices) + (12 if phase == "known" else 0)
        decision_opts = self.common | dict(
            phase=phase,
            blind_root=hidden,
            key=keys,
            manifest_sha=artifact["blind_manifest_sha256"],
            key_sha=trial.sha(keys),
            judge=report,
            judge_sha=score["score_sha256"],
            out=loc / "decision.json",
        )
        if phase == "known":
            decision_opts["old_score"] = self.old_score
        else:
            decision_opts.update(self.selection)
        result = cli("select", **decision_opts)
        return result, score_opts, decision_opts


def exercise(root):
    t = Trial(root)
    known, _, known_opts = t.grade_phase("known", trial.ARMS)
    assert known["selected"] == "lora-auto"
    t.selection = {"selection": known_opts["out"], "selection_sha": known["sha256"]}
    fresh, score_opts, decision_opts = t.grade_phase("fresh", ("lora-auto", "base", "epoch8"))
    res = trial.read(decision_opts["out"])
    assert res["reading_gate_met"] and res["bootstrap"]["unit"] == "paired_sentence"
    assert res["contrasts"]["base"]["raw"]["ci90"] == [0, 0] and res["contrasts"]["epoch8"]["raw"]["ci90"][1] < 0
    digest = t.common | dict(
        blind_root=score_opts["blind_root"],
        manifest_sha=score_opts["manifest_sha"],
        key=decision_opts["key"],
        key_sha=decision_opts["key_sha"],
        assets=t.assets,
        master=t.master,
    )
    packet = cli(
        "listen", **digest, **t.selection, out=root / "listen", listen_key=root / "private-listening-key.json"
    )
    assert packet["audio_files"] == 10 and packet["routing"] == "NOT_ENABLED"
    historical_listen = cli(
        "listen",
        plan=t.plan,
        plan_sha=t.plan_sha,
        historical_only=True,
        assets=t.assets,
        master=t.master,
        known=t.known,
        history=t.old,
        old_score=t.old_score,
        old_score_sha=t.freeze["old_score_sha"],
        return_sha=t.freeze["old_return_sha"],
        out=root / "historical-listen",
        listen_key=root / "historical-key.json",
    )
    assert historical_listen["audio_files"] == 7
    checks = []

    def rejects(name, action, reason):
        try:
            action()
        except (ValueError, KeyError, FileNotFoundError) as exc:
            assert reason in str(exc), (name, str(exc))
            checks.append(name)
        else:
            raise AssertionError("accepted " + name)

    rejects(
        "fixture as registered",
        lambda: cli("plan", **(t.freeze | dict(cpu_fixture=False, out=root / "wrong-plan.json"))),
        "wrong frozen trial",
    )
    rejects(
        "new panel duplicate",
        lambda: cli("plan", **(t.freeze | dict(fresh=t.known, fresh_sha=trial.sha(t.known)))),
        "known/new overlap",
    )
    opts = t.render_options("fresh")
    rejects(
        "losing model on new sentences",
        lambda: cli(
            "render",
            **opts,
            model="full-ja",
            language="Japanese",
            base=t.base,
            master=t.master,
            epoch8=t.epoch8,
            out=root / "bad-render",
        ),
        "unselected model",
    )
    rejects(
        "fresh scoring with previous panel",
        lambda: cli("score", **(score_opts | dict(panel=t.known))),
        "digest differs",
    )
    rejects(
        "different blind score",
        lambda: cli("select", **(decision_opts | dict(judge_sha="0" * 64))),
        "digest differs",
    )
    plan = trial.read(t.plan)
    args = trial.parser().parse_args(
        [
            "render",
            "--plan",
            str(t.plan),
            "--plan-sha",
            t.plan_sha,
            "--phase",
            "known",
            "--model",
            "full-ja",
            "--language",
            "Japanese",
            "--fit-sha",
            t.fit_sha,
            "--fit-dir",
            str(t.fit_dir),
            "--panel",
            str(t.known),
            "--assets",
            str(t.assets),
            "--out",
            str(root),
        ]
    )
    wrong = trial.read(t.fit_dir / "complete.json")
    wrong["arms"]["full-ja"]["readback"]["optimizer_steps"] -= 1
    with patch.object(trial, "checked", wraps=trial.checked) as verify:
        verify.side_effect = (
            lambda path, expected: wrong if path == t.fit_dir / "complete.json" else trial.read(path)
        )
        rejects("changed optimizer step", lambda: trial.fit_record(args, plan), "wrong training endpoint")
    coverage = cli(
        "coverage",
        **(t.common | t.selection),
        phase="fresh",
        panel=t.fresh,
        renders=root / "missing",
        out=root / "incomplete.json",
    )
    assert not coverage["all_present_natural"] and all(
        x["missing_ids"] == ["new-01", "new-02", "new-03"] for x in coverage["arms"].values()
    )
    keys = trial.read(decision_opts["key"])["labels"]
    q = "lora-auto-japanese"
    target = keys[q]
    judge = trial.read(score_opts["out"])
    manifest = trial.read(score_opts["blind_root"] / "manifest.json")
    badrow = next(r for r in judge["rows"] if r["label"] == target)
    ident = badrow["id"]
    badrow["natural_eos"] = False
    badrow["cap_hit"] = True
    physical = next(r for r in manifest["rows"] if r["label"] == target and r["id"] == ident)
    physical["natural_eos"] = False
    physical["cap_hit"] = True
    alt = root / "non-natural"
    alt.mkdir()
    put(alt / "manifest.json", manifest)
    judge["manifest_sha256"] = trial.sha(alt / "manifest.json")
    judge["aggregates"][target] = trial.summary([r for r in judge["rows"] if r["label"] == target])
    put(alt / "score.json", judge)
    alternate = decision_opts | dict(
        blind_root=alt,
        manifest_sha=judge["manifest_sha256"],
        judge=alt / "score.json",
        judge_sha=trial.sha(alt / "score.json"),
        out=alt / "decision.json",
    )
    rejects(
        "changed end flag with original private export key",
        lambda: cli("select", **alternate),
        "blinded rows differ",
    )
    # A distinct synthetic original return with that same non-natural row must block recommendation.
    altkey = trial.read(decision_opts["key"])
    altkey["rows_sha256"] = trial.historical.sha(trial.historical.json_bytes(manifest["rows"]))
    put(alt / "key.json", altkey)
    manifest["key_sha256"] = trial.sha(alt / "key.json")
    put(alt / "manifest.json", manifest)
    judge["manifest_sha256"] = trial.sha(alt / "manifest.json")
    judge["key_sha256"] = manifest["key_sha256"]
    put(alt / "score.json", judge)
    cli(
        "select",
        **(
            alternate
            | dict(
                key=alt / "key.json",
                key_sha=manifest["key_sha256"],
                manifest_sha=judge["manifest_sha256"],
                judge_sha=trial.sha(alt / "score.json"),
            )
        ),
    )
    neg = trial.read(alt / "decision.json")
    assert neg["non_natural_ids"][q] == [ident] and not neg["recommended"]
    # Change one physical WAV after publication. An unchanged manifest must not authorize the modified samples.
    wav = score_opts["blind_root"] / manifest["rows"][0]["file"]
    data = wav.read_bytes()
    try:
        wav.write_bytes(data + b"X")
        rejects("mutated physical audio", lambda: cli("score", **score_opts), "different original wave")
    finally:
        wav.write_bytes(data)
    assert not any("full-ja" in p.name for p in (root / "listen").iterdir())
    return {
        "scope": "synthetic_cpu",
        "recognizer": "synthetic differential transcripts",
        "tts": "native tiny BF16 with surrogate digital decoder",
        "known": known,
        "confirmation": fresh,
        "judge_analyzer": trial.read(score_opts["out"])["analyzer"],
        "rejections": checks,
        "missing_items_reported": 3,
        "non_natural_recommendation": neg["recommended"],
        "listening": packet,
        "original_synthetic_render_count": 12,
        "new_fit_diagnostic_render_count": 12,
        "new_confirmation_render_count": 9,
        "official_utterances_executed": 0,
    }


class TrialControl(unittest.TestCase):
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(exercise(Path(root))["official_utterances_executed"], 0)

    def test_frozen_ties(self):
        counts = {s: {"raw_edits": 0, "source_units": 100} for s in trial.ARMS}
        self.assertEqual(trial.choose(counts), "lora-auto")
        counts["lora-auto"]["raw_edits"] = 1
        self.assertEqual(trial.choose(counts), "lora-ja")
        counts["lora-ja"]["raw_edits"] = 1
        self.assertEqual(trial.choose(counts), "full-auto")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--example"]:
        out = Path(sys.argv[2])
        out.mkdir(parents=True, exist_ok=False)
        result = exercise(out)
        put(out / "verification.json", result)
        print(json.dumps(result, ensure_ascii=False))
    else:
        unittest.main(verbosity=2)

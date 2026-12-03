"""Prepare the registered generated scene for the two-Spark public live turn."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

from PIL import Image

from look_frame import features, look_pair
from model.look_resident import engine_options
from model.registration import FILES_SHA256
from event_index import loaded_weight_digest
from station.materials import canonical, load


def prepare(bundle, projection_reference, out):
    """Derive both visual ranges with the CP1 encoder used by the original edge receipt."""
    frozen = json.loads(Path(projection_reference).read_bytes())
    sky = Image.new("RGB", (320, 180), "#9db3cf")
    sky.paste("#482318", (150, 20, 240, 100))
    sky.paste("#3b936f", (201, 30, 223, 53))
    encoded = BytesIO()
    sky.save(encoded, "JPEG")
    original = encoded.getvalue()
    gaze = {"x": 0.7, "y": 0.3, "zoom": 2}
    pair = look_pair(original, gaze)
    values, known = features(pair, gaze)
    crops = []
    images = {"scene.jpg": original}
    for name, budget, view in zip(("coarse", "detail"), (70, 140), frozen["views"], strict=True):
        data = pair[name]
        with Image.open(BytesIO(data)) as image:
            width, height = image.size
        sha = hashlib.sha256(data).hexdigest()
        if (sha, width, height, budget) != (view["source_sha256"], view["width"], view["height"], view["max_soft_tokens"]):
            raise ValueError("registered CP1 view differs from the original public input")
        images[name + ".jpg"] = data
        crops.append(dict(name=name, file=name + ".jpg", source_sha256=sha, bytes=len(data),
                          width=width, height=height, max_soft_tokens=budget, rows=view["rows"]))

    reg = load(bundle)
    body, journal = "galatea-public-live-body", "galatea-public-live-journal-01"
    root = hashlib.sha256(json.dumps(["PERCEPTUAL_JOURNAL_V1", journal, body], separators=(",", ":")).encode()).hexdigest()
    book = dict(
        kind="public-live-look/1", ticket="native-kv-live-ab-w01-r01",
        body_id=body, journal_id=journal, conversation_session="public-live-conversation-01",
        request_id="public-live-turn-01", consent_revision=1,
        ref=dict(source_id="public-live-scene", event_id="public-scene-01", version=1, epoch=1),
        hearing_source=dict(source_id="public-live-utterance", revision=1),
        hearing=dict(content="请说说你在画面里注意到了什么。", lang="zh", track_id="public-synthetic-utterance"),
        scene=dict(file="scene.jpg", sha256=hashlib.sha256(original).hexdigest(), bytes=len(original),
                   width=320, height=180, features=values, known=known, crop=pair["crop"], views=crops,
                   gaze=gaze, source="synthetic", source_epoch="public-generated-scene-01", sample_seq=1),
        journal_root=root, weight_digest=loaded_weight_digest(FILES_SHA256, ()),
        live_look=dict(budgets=[70,140], profile=frozen["profile"],
                       engine_options_sha256=hashlib.sha256(canonical(engine_options(reg.options))).hexdigest()),
        register=dict(input_book_sha256=reg.registration["input_book_sha256"],
                      model_sha256=reg.registration["model_sha256"],
                      registration_sha256=hashlib.sha256(canonical(reg.registration)).hexdigest()),
        requests=dict(B={"capture":1}, A={"turn":1, "max_tokens":96}),
        edge_projection_reference_sha256=hashlib.sha256(Path(projection_reference).read_bytes()).hexdigest())
    if book["edge_projection_reference_sha256"] != "d840af8aa45190a849848c99a79aff5fdb6a6e0948ba058f43f1cd812ca25acf":
        raise ValueError("different public projection reference")
    out.mkdir(mode=0o700)
    for name, data in images.items():
        with (out / name).open("xb") as stream:
            stream.write(data)
    with (out / "public-live-book.json").open("xb") as stream:
        stream.write(canonical(book))
    return book


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-bundle", type=Path, required=True)
    parser.add_argument("--projection-reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.base_bundle, args.projection_reference, args.out)

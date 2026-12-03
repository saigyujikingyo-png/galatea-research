"""Two contextual letter prompts and their signed semantic/physical correspondence."""
import hashlib

from fixed_o300_records import require

ORDERS = ("original", "reversed")
CONDITIONS = ("matched", "swapped")
WIRES = ("O", "S", "real")


def utf8_sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stem_order(stem, options):
    first, second = [stem.find(x) for x in options]
    if max(first, second) < 0:
        return "none"
    if min(first, second) < 0:
        return "one"
    if first == second:
        return "same_start"
    return "original_first" if first < second else "original_second"


def presentations(tokenizer, raw, case):
    import torch
    from campaign_cache import render
    from campaign_model import current_boundary
    from pilot_inputs import CHOICES, IMAGE, ids_sha
    from pilot_worker import tensor_sha

    options = raw["options"]
    truth = [member["target"] for member in raw["members"]]
    events = [member["event"] for member in raw["members"]]
    require(len(options) == 2 and all(isinstance(v, str) and v and "\n" not in v for v in options)
            and options[0] != options[1], "two distinct single-line answer contents required")
    require(raw["pair"] == case["pair"] and list(case["events"]) == events
            and sorted(truth) == [0, 1] and list(case["targets"]) == truth, "member or original answer changed")
    trace = case["question_trace"]
    require(trace["kind"] == "question" and trace["event"] is None and trace["uid"]
            and trace["rgb_sha256"] is None, "registered question is not blind")
    views = {}
    ids_by_order = {}
    for order, mapping in zip(ORDERS, ((0, 1), (1, 0)), strict=True):
        shown = [options[i] for i in mapping]
        body = raw["left"] + "\nA. " + shown[0] + "\nB. " + shown[1] + "\n请只答 A 或 B。"
        prompt = render(tokenizer, "question", body, case["pair"], pair=case["pair"])
        lexical = list(prompt.lexical)
        ids = torch.tensor([lexical], dtype=torch.long)
        require(IMAGE not in lexical, "image in blind receiver")
        for label, token in zip("AB", CHOICES, strict=True):
            extension = tokenizer(prompt.rendered + label, add_special_tokens=False).input_ids
            require(extension == lexical + [token], "contextual candidate is not one registered letter")
        boundary = current_boundary(tokenizer, prompt.rendered, lexical)
        if order == "original":
            require(torch.equal(ids, case["ids"].cpu()) and ids_sha(lexical) == trace["lexical_sha256"]
                    == trace["expanded_ids_sha256"] and len(lexical) == trace["tokens"]
                    and boundary == case["boundary"] and trace["last_position"] == len(lexical)-1,
                    "original prompt does not reproduce the registered physical IDs and boundary")
        choices = [{"letter": label, "token": token, "original_content_index": i,
                    "text": options[i], "text_sha256": utf8_sha(options[i])}
                   for label, token, i in zip("AB", CHOICES, mapping, strict=True)]
        views[order] = {"ids": lexical, "input_ids_sha256": tensor_sha(ids), "lexical_sha256": ids_sha(lexical),
                        "rendered_sha256": utf8_sha(prompt.rendered), "boundary": boundary,
                        "last_position": len(lexical)-1, "last_token": lexical[-1],
                        "options": choices, "expected_letters": [mapping.index(t) for t in truth]}
        ids_by_order[order] = ids
    require(not torch.equal(ids_by_order["original"], ids_by_order["reversed"])
            and views["original"]["boundary"] == views["reversed"]["boundary"],
            "option reversal produced unchanged tokens or changed the current turn boundary")
    evidence = {"pair": raw["pair"], "kind": raw["kind"], "family": raw["family"],
                "historical_question_uid": trace["uid"], "stem":raw["left"], "stem_sha256": utf8_sha(raw["left"]),
                "stem_option_order": stem_order(raw["left"],options), "events": events,
                "original_truth": truth, "gold_text": [options[t] for t in truth], "orders": views}
    return evidence, ids_by_order

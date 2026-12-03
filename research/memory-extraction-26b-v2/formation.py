"""Candidate F2q arm. The frozen reference supplies validation, retrieval, budgeting and folding."""
from copy import deepcopy
from time import monotonic

from evidence import SourceIndex, language_lock, speaker_conflict
from calendar_rules import resolve_dates

EXTRA = (" For EACH atomic fact, write the statement in the language of that fact's actual evidence, "
         "including in a mixed conversation. Keep names and citations as spoken. Give the actual source "
         "speaker for every verbatim quotation. A name, title or borrowed quotation alone does not establish "
         "the language of a proposition. Keep uncertain wording literal. Do not infer calendar dates from the "
         "execution clock; leave ambiguous time wording in the statement.")
AUDIT = (" Independently audit every eligible current/prior pair on this page against its original evidence. "
         "Identify the same subject and property, distinguish actual corrections and incompatible dates from "
         "coexisting history, and omit unsupported matches. The first pass may have missed or misclassified a "
         "relation. Return the complete reviewed relations for this page. Use only the listed eligible pairs.")


def extraction_request(ref, dialogue, ctx):
    R, B = ref.R, ref.B
    schema = B.quote_extraction_schema(dialogue)
    span = schema["properties"]["items"]["items"]["properties"]["evidence"]["items"]
    span["properties"]["speaker"] = {"type":"string","enum":sorted({t["speaker"] for t in dialogue["turns"]})}
    span["required"] = [*span["required"], "speaker"]
    prompt = B.CORE_PROMPT_Q.replace(B.QUOTE_SPAN_EXAMPLE,
             '{"turn":0,"speaker":"a supplied speaker","quote":"exact words copied from that turn"}')
    return R.prepare("extraction", 0, prompt + EXTRA, {"version":1,"dialogue":dialogue},
                     R.json_schema_format("memory_formation_extraction_quote_v2", schema), ctx.counter, ctx.settings)


def validate(ref, raw, dialogue, zone, *, historical=False, audit_out=None):
    R, Q = ref.R, ref.Q
    code = "EXTRACTION_INVALID"
    reply = R.v_fields(R.parse_reply(raw, code), ["version","dialogueId","items"], code, "$")
    R.require(R.js_strict_equal_number(reply["version"], 1), code, "$.version", "VERSION")
    R.require(reply["dialogueId"] == dialogue["dialogueId"], code, "$.dialogueId", "DIALOGUE_ID")
    raw_items = reply["items"]
    R.require(isinstance(raw_items,list) and len(raw_items) <= R.LIMITS["items"], code, "$.items", "ARRAY_LIMIT")
    index, converted = SourceIndex(dialogue), []
    audit = audit_out if audit_out is not None else []
    for gid, item in enumerate(raw_items):
        cooked = deepcopy(item)
        row = {"emittedIndex":gid,"original":item,"reasons":[],"evidence":[]}
        audit.append(row)
        if isinstance(item,dict):
            spans = item.get("evidence")
            spans = spans if isinstance(spans,list) else []
            results = []
            for s in spans:
                fields = {"turn","quote"} if historical else {"turn","quote","speaker"}
                if not isinstance(s,dict) or set(s) != fields or Q.quote_string_check(s.get("quote")):
                    results.append({"status":"invalid_quote"})
                else:
                    results.append(index.locate(s, historical=historical))
            row["evidence"] = results
            grounded = [s for s in results if s["status"] in {"exact","relocated"}]
            if not results or len(grounded) != len(results):
                row["reasons"].append("ungrounded_evidence")
            if speaker_conflict(item.get("statement"),grounded):
                row["reasons"].append("statement_speaker_conflict")
            lock = language_lock(item.get("statement"),grounded)
            if len(grounded) != len(results):
                lock.update(status="pending", source=None)
            row["language"] = lock
            if lock["status"] != "match":
                row["reasons"].append("language_" + lock["status"])
            calendar = resolve_dates(dialogue["date"],zone,grounded,item.get("validFrom"),item.get("validTo"),
                                     item.get("statement") if isinstance(item.get("statement"),str) else "")
            row["calendar"] = calendar
            if calendar["status"] == "pending":
                row["reasons"].append("date_pending")
            # Keep the original op/targets even when withholding the item. The
            # original per-item validator must see them to suppress withdrawn,
            # corrected or private targets, including transitive targets.
            cooked["evidence"] = [] if row["reasons"] else [
                {k:s[k] for k in ("turn","start","end")} for s in grounded]
            if not row["reasons"]:
                cooked.update(validFrom=calendar["validFrom"],validTo=calendar["validTo"])
        converted.append(cooked)
    # An extractor may emit the very same pre-withdrawal evidence twice with
    # different IDs. A later ID must not reintroduce the suppressed source.
    for ctrl, it in enumerate(raw_items):
        if not isinstance(it,dict) or it.get("op") not in R.CONTROL_OPS:
            continue
        targets = Q.readable_targets(it,ctrl)
        if targets is None:
            continue  # The reference validator handles malformed targets.
        if not targets:
            # There is no basis to distinguish a local target from an external
            # one when the model omitted all IDs. Preserve originals for review.
            control_pos = [(s["turn"],s["start"]) for s in audit[ctrl]["evidence"]
                           if s.get("status") in {"exact","relocated"}]
            targets = set()
            for j,x in enumerate(raw_items):
                if not isinstance(x,dict) or x.get("op") not in R.MEMORY_OPS:
                    continue
                positions = [(s["turn"],s["start"]) for s in audit[j]["evidence"]
                             if s.get("status") in {"exact","relocated"}]
                if j<ctrl or not control_pos or not positions or min(positions)<=max(control_pos):
                    targets.add(j)
            if targets:
                audit[ctrl]["reasons"].append("unresolved_control_target")
                for j in targets:
                    converted[j]["evidence"] = []
                    audit[j]["reasons"].append("unresolved_control_target")
        for j in targets:
            original = raw_items[j]
            if not isinstance(original,dict):
                continue
            def footprint(v):
                return {(s["turn"],s["start"],s["end"],s["speaker"]) for s in v
                        if s.get("status") in {"exact","relocated"}}
            origin = footprint(audit[j]["evidence"])
            for k,other in enumerate(raw_items):
                if k == j or not isinstance(other,dict) or other.get("op") not in R.MEMORY_OPS:
                    continue
                same_source = footprint(audit[k]["evidence"])
                same_statement = original.get("statement") == other.get("statement")
                same_speaker = bool({s[3] for s in origin} & {s[3] for s in same_source})
                overlap = any(a[0]==b[0] and a[3]==b[3] and max(a[1],b[1])<min(a[2],b[2])
                              for a in origin for b in same_source)
                if overlap or (
                    it["op"] == "do_not_remember" and same_statement and same_speaker
                ):
                    converted[k]["evidence"] = []
                    audit[k]["reasons"].append("suppressed_repeat" if origin==same_source else "withdrawn_source_overlap")
    items, report = Q.apply_items([], converted, dialogue, Q.Policy(mode="offset",per_item=True))
    failures = {r["gid"] for r in report.rejected}
    removed = set(report.closure_removed) | set(report.fail_closed)
    survivors = [i for i in range(len(converted)) if i not in failures | removed]
    R.require(len(survivors) == len(items), code, "$.items", "SOURCE_MAPPING")
    for new, old in enumerate(survivors):
        audit[old]["coreId"] = new
    for i in failures:
        audit[i]["disposition"] = "withheld"
    for i in removed:
        audit[i]["disposition"] = "suppressed_by_rejected_control"
    suppressed = R.suppressed(items)
    for it, old in zip(items,survivors):
        audit[old]["disposition"] = "active" if it["op"] in R.MEMORY_OPS and it["id"] not in suppressed else "control_or_suppressed"
    return items, audit, report.as_dict()


def retrieve(ref, items, ctx, trace):
    R = ref.R
    active = [it for it in items if it["id"] not in R.suppressed(items)] if ctx.bank.pool else []
    class Witness:
        current = None

        def encode(self, text):
            item = active[len(trace)]
            if text != item["statement"]:
                raise ValueError("rank query / item mismatch")
            self.current = {"dense":[],"lexical":[],"encodeAttempted":True,"encoded":False,
                            "rankAttempted":False,"rankReturned":False}
            trace[item["id"]] = self.current
            vector = ctx.encoder.encode(text)
            self.current["encoded"] = True
            return vector

        def rank(self, text, vector):
            self.current["rankAttempted"] = True
            dense,lexical = ctx.ranker.rank(text,vector)
            self.current.update(rankReturned=True,dense=list(dense),lexical=list(lexical))
            return dense,lexical
    observer = Witness()
    ids,_ = R.select_candidates(items,observer,observer,len(ctx.bank.pool))
    return ids


def review_pages(ref, d, items, eligible, initial, ctx):
    R = ref.R
    pending = sorted({mid for ids in eligible.values() for mid in ids})
    pages = []
    while pending:
        i = len(pages)
        R.require(i < R.LIMITS["conflictPages"],"PAGE_LIMIT")
        n = min(len(pending),R.LIMITS["recordsPerPage"])
        while True:
            mids = pending[:n]
            records = [ctx.bank.pool[mid] for mid in mids]
            allowed = {k:sorted(v.intersection(mids)) for k,v in eligible.items() if v.intersection(mids)}
            prior = [v for v in initial if v["memoryId"] in allowed.get(v["itemId"],())]
            payload = {"version":1,"dialogue":d,"items":items,"pageId":i,"prior":records,
                       "eligible":allowed,"firstPass":prior}
            try:
                request = R.prepare("conflict_review",i,R.conflict_prompt(d["dialogueId"],i)+AUDIT,
                                    payload,R.conflict_format(d,i,items,records),ctx.counter,ctx.settings)
                break
            except R.FormationError as e:
                if e.code != "REQUEST_BUDGET" or n == 1:
                    raise
                n -= 1
        pages.append((request,records,allowed))
        del pending[:n]
    return pages


def run_candidate(ref, d, ctx, zone):
    R, B = ref.R, ref.B
    started = monotonic()
    calls = []
    row = {"dialogueId":d["dialogueId"],"arm":"F2q-v2","status":"INCOMPLETE","calls":calls,
           "output":None,"candidateMemoryIds":[],"pages":[],"reviewPages":[],"relations":[],
           "firstPassRelations":[],"rankQueries":{},"audit":[],"failure":None}
    sender = B.Sender(ctx.client, 1 + 2*R.LIMITS["conflictPages"], monotonic()+ctx.timeout_s,calls)
    stage = "extraction"
    try:
        raw = sender.send(extraction_request(ref,d,ctx))
        items, audit, report = validate(ref,raw,d,zone,audit_out=row["audit"])
        row.update(items=items,audit=audit,itemReport=report)
        stage = "retrieval"
        primary = row["rankQueries"].setdefault("statement",{})
        mids = retrieve(ref,items,ctx,primary)
        row["candidateMemoryIds"] = mids
        pages = R.plan_pages(d,items,mids,ctx.bank.pool,ctx.counter,ctx.settings,structured=True)
        stage = "conflict"
        for page in pages:
            row["pages"].append([v["memoryId"] for v in page.records])
            row["firstPassRelations"].extend(R.conflicts(sender.send(page.prepared),d,items,page.page_id,page.records))
        stage = "evidence_retrieval"
        by_id = {v["coreId"]:v for v in audit if "coreId" in v}
        evidence_items = []
        for it in items:
            # This is an independent query against the same frozen visible bank.
            # Statement/quote ranking uses the same encoder and production index.
            anchors = by_id[it["id"]]["evidence"]
            span = max(anchors,key=lambda s:(s["end"]-s["start"],-s["turn"],-s["start"]))
            evidence_items.append(dict(it,statement=span["quote"]))
        secondary = row["rankQueries"].setdefault("sourceQuote",{})
        retrieve(ref,evidence_items,ctx,secondary)
        eligible = {k:set(primary[k]["dense"]+primary[k]["lexical"]+secondary[k]["dense"]+secondary[k]["lexical"])
                    for k in primary}
        # A first-pass relation can arise from the full page visible to it.
        nominations = []
        for v in row["firstPassRelations"]:
            owned = eligible.setdefault(v["itemId"],set())
            if v["memoryId"] not in owned:
                nominations.append({"itemId":v["itemId"],"memoryId":v["memoryId"]})
                owned.add(v["memoryId"])
        row["pageNominations"] = nominations
        stage = "conflict_review"
        for i,(request,records,allowed) in enumerate(review_pages(ref,d,items,eligible,row["firstPassRelations"],ctx)):
            row["reviewPages"].append({"ids":[r["memoryId"] for r in records],"eligible":allowed})
            rel = R.conflicts(sender.send(request),d,items,i,records)
            R.require(all(x["memoryId"] in allowed.get(x["itemId"],()) for x in rel),
                      "CONFLICT_INVALID","$.relations","OUTSIDE_RETRIEVED_PAIR")
            row["relations"].extend(rel)
        row.update(status="COMPLETE",output=R.fold(d,items,row["relations"]))
    except R.FormationError as e:
        row.update(reason=e.code,failure={"stage":stage,"check":e.check,"path":e.path})
    except B.A.Unknown as e:
        row.update(status="UNKNOWN",reason=e.reason,failure={"stage":stage})
    row["prediction"] = row["output"] if row["status"] == "COMPLETE" else {"dialogueId":d["dialogueId"],"memories":[]}
    row["encodeInvocations"] = sum(len(v) for v in row["rankQueries"].values())
    row.update(rawInvocations=sender.count,freshCalls=sender.fresh,
               reviewInvocations=sum(c["phase"]=="conflict_review" for c in calls),elapsedS=monotonic()-started)
    return row

"""Scorer-only access to labels. No function here is used during generation or ranking."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from calendar_rules import resolve_dates
from evidence import SourceIndex, language_lock
from reference import digest, pinned, read, sha, write


def extract_diagnostics(ref, record, dialogue, zone):
    calls = [c for c in record.get("calls",[]) if c["phase"]=="extraction"]
    if len(calls)!=1 or not calls[0].get("accepted"):
        return [], False
    try:
        values = ref.R.parse_reply(calls[0]["content"],"EXTRACTION_INVALID")["items"]
        if not isinstance(values,list):
            return [],False
    except (ref.R.FormationError,TypeError,KeyError):
        return [],False
    index = SourceIndex(dialogue)
    is_v1 = record["arm"]=="F2q"
    rows = []
    for i,v in enumerate(values):
        v = v if isinstance(v,dict) else {}
        evidence = v.get("evidence")
        spans = [index.locate(s,historical=is_v1) for s in evidence] if isinstance(evidence,list) else []
        grounded = [s for s in spans if s["status"] in {"exact","relocated"}]
        language = language_lock(v.get("statement"),grounded)
        if len(grounded)!=len(spans):
            language.update(status="pending",source=None)
        calendar = resolve_dates(dialogue["date"],zone,grounded,v.get("validFrom"),v.get("validTo"),
                                 v.get("statement") if isinstance(v.get("statement"),str) else "")
        rows.append({"item":i,"original":v,"spans":spans,"language":language,"calendar":calendar})
    return rows,True


def task_measures(ref, rec, gold, dialogue, ft, zone, human, facts):
    memories = rec.get("prediction",{}).get("memories",[]) if rec.get("status")=="COMPLETE" else []
    measures = ref.R.dialogue_stats(gold,memories,ft)
    c = Counter()
    c["scheduled"] = 1
    c["complete"] = int(rec.get("status")=="COMPLETE")
    c["llmCalls"] = len(rec.get("calls",[]))
    c["extraReviewCalls"] = sum(v["phase"]=="conflict_review" for v in rec.get("calls",[]))
    for call in rec.get("calls",[]):
        usage = call.get("usage") or {}
        for field in ("prompt_tokens","completion_tokens"):
            if type(usage.get(field)) is int:
                c[field] += usage[field]
                if call["phase"] == "conflict_review":
                    c["review_"+field] += usage[field]
        c["callMilliseconds"] += round(1000 * call.get("elapsedS",0))
    raw,decoded = extract_diagnostics(ref,rec,dialogue,zone)
    c["unreadableExtractions"] = int(not decoded)
    by_source = defaultdict(Counter)
    v2 = {i["emittedIndex"]:i for i in rec.get("audit",[])}
    for v in raw:
        src = v["language"]["source"] or "undetermined"
        disposition = v2.get(v["item"],{}).get("disposition","reference_or_unavailable")
        item_counts = Counter(emittedItems=1)
        item_counts["language_"+v["language"]["status"]] += 1
        item_counts["calendar_"+v["calendar"]["status"]] += 1
        item_counts["disposition_"+disposition] += 1
        for s in v["spans"]:
            item_counts["rawQuotes"] += 1
            item_counts["quote_"+s["status"]] += 1
        c.update(item_counts)
        by_source[src].update(item_counts)
        human.append({"dialogueId":dialogue["dialogueId"],"rep":rec["rep"],"arm":rec["arm"],**v,
                      "disposition":disposition})
    legacy = (rec.get("itemReport") or {}).get("quotes",[])
    c["originalQuoteRuleSpans"] = len(legacy)
    c["originalQuoteRuleUnverified"] = sum(q["class"]!="MATCH" for q in legacy)
    eligible_dids = set(rec.get("candidateMemoryIds") or [])
    sent_reviews = {v["ordinal"] for v in rec.get("calls",[])
                    if v["phase"]=="conflict_review" and v.get("httpStatus")==200}
    seen_page = {mid for i,page in enumerate(rec.get("reviewPages",[])) if i in sent_reviews for mid in page["ids"]}
    queries = rec.get("rankQueries",{})
    all_items = rec.get("items") or []
    removed = ref.R.suppressed(all_items)
    live_items = {v["id"]:v for v in all_items if v["id"] not in removed and v["op"] in ref.R.MEMORY_OPS}
    # Allocate every prediction exactly once. For a match, use the original
    # fact's language. For an unmatched memory, only a verified source may vote.
    for m in memories:
        statement = m["statement"]
        covered = [i for i in gold["items"] if ft["covers"](statement,i["keys"])]
        langs = {i["lang"] for i in covered}
        if not langs:
            for it in live_items.values():
                if any(it.get(k)!=m.get(k) for k in ("statement","kind","validFrom","validTo")):
                    continue
                spans = []
                for s in it.get("evidence",[]):
                    t = dialogue["turns"][s["turn"]]
                    q = t["text"].encode("utf-16-le")[s["start"]*2:s["end"]*2].decode("utf-16-le")
                    spans.append({"quote":q,"turnLang":t.get("lang")})
                langs.add(language_lock(statement,spans)["source"] or "undetermined")
        bucket = next(iter(langs)) if len(langs)==1 else "mixed" if langs else "undetermined"
        c_lang = by_source[bucket]
        kinds = {i["type"] for i in covered}
        c_lang["scoredPredictions"] += int(kinds!={"known"})
        c_lang["truePredictions"] += int("negative" not in kinds and bool(kinds & {"new","update"}))
        predicted_lang = ft["lang_of"](statement)
        turn_langs = {t.get("lang",dialogue["lang"]) for t in dialogue["turns"]}
        c_lang["referenceTranslations"] += int(any(predicted_lang!=i["lang"] for i in covered)
                                              if covered else predicted_lang not in turn_langs)
    for i in gold["items"]:
        if i["type"] not in ("new","update"):
            continue
        cond = by_source[i["lang"]]
        hits = [v for v in memories if ft["covers"](v["statement"],i["keys"])]
        dates = [v for v in hits if (v.get("validFrom"),v.get("validTo"))==(i.get("validFrom"),i.get("validTo"))]
        fact = {"dialogueId":dialogue["dialogueId"],"rep":rec["rep"],"arm":rec["arm"],"goldId":i["itemId"],
                "sourceLanguage":i["lang"],"sourceTurns":i.get("sourceTurns"),"type":i["type"],
                "goldDates":[i.get("validFrom"),i.get("validTo")],"covered":bool(hits),"exactDate":bool(dates),
                "emittedDates":[[v.get("validFrom"),v.get("validTo")] for v in hits]}
        def source_turns(matches):
            return {s["turn"] for it in live_items.values() for m in matches
                    if all(it.get(k)==m.get(k) for k in ("statement","kind","validFrom","validTo"))
                    for s in it.get("evidence",[])}
        turns = source_turns(hits)
        fact.update(matchedItemEvidenceTurns=sorted(turns),
                    sharesGoldSourceTurn=bool(turns.intersection(i.get("sourceTurns") or [])),
                    exactDateSharesGoldSourceTurn=bool(source_turns(dates).intersection(i.get("sourceTurns") or [])))
        facts.append(fact)
        for counts in (c,cond):
            counts["goldFacts"] += 1
            counts["formedGoldFacts"] += int(bool(hits))
            counts["exactDateOnAllGoldFacts"] += int(bool(dates))
            counts["formedWithSharedGoldTurn"] += int(fact["sharesGoldSourceTurn"])
            counts["exactDateWithSharedGoldTurn"] += int(fact["exactDateSharesGoldSourceTurn"])
            # Wrong/missing dates stay in the all-facts denominator above.
            counts["wrongDateOnFormedFacts"] += int(bool(hits) and not dates)
        if i["type"]=="update":
            mids = set(i["conflicts"])
            same_fact_ids = {itid for itid,v in live_items.items() if ft["covers"](v["statement"],i["keys"])}
            own = {mid for trace in queries.values() for raw_id,paths in trace.items()
                   if int(raw_id) in same_fact_ids and paths["rankReturned"]
                   for mid in paths["dense"] + paths["lexical"]}
            eligible_on_wire = {mid for j,page in enumerate(rec.get("reviewPages",[])) if j in sent_reviews
                                for key,ids in page["eligible"].items() if int(key) in same_fact_ids for mid in ids}
            fact.update(initialUnionHasTarget=bool(mids & eligible_dids),
                        ownQueryHasTarget=None if rec["arm"]=="F2q" else bool(mids & own),
                        reviewHttpPageHasTarget=bool(mids & seen_page),
                        reviewEligibleOwnItemHasTarget=bool(mids & eligible_on_wire),
                        correctlyResolved=any(mids.intersection(v.get("conflicts",[])) for v in hits))
            for counts in (c,cond):
                counts["goldUpdates"] += 1
                counts["initialUnionHasTarget"] += int(bool(mids & eligible_dids))
                counts["reviewHttpPageHasTarget"] += int(bool(mids & seen_page))
                counts["reviewEligibleOwnItemHasTarget"] += int(bool(mids & eligible_on_wire))
                if rec["arm"] != "F2q":
                    counts["ownQueryHasTarget"] += int(bool(mids & own))
                counts["correctlyResolved"] += int(any(mids.intersection(v.get("conflicts",[])) for v in hits))
    return measures,c,by_source


def score_rows(ref, docs, gold_rows, records, zone):
    gold = {r["dialogueId"]:r for r in gold_rows}
    expected = {(d["dialogueId"],rep,a) for d in docs for rep in range(2) for a in ("F2q","F2q-v2")}
    keyed = {}
    for r in records:
        k = (r["dialogueId"],r["rep"],r["arm"])
        if k not in expected or k in keyed:
            raise ValueError("duplicate or unregistered scored member")
        keyed[k]=r
    if set(gold)!={d["dialogueId"] for d in docs}:
        raise ValueError("scoring roster differs")
    ft = ref.R.load_form_tools()
    arms,stats,validity,pool,facts = {},{},{},[],[]
    for arm in ("F2q","F2q-v2"):
        totals,src,by_lang = Counter(),defaultdict(Counter),defaultdict(Counter)
        passes = []
        for rep in range(2):
            per = []
            for d in docs:
                did=d["dialogueId"]
                r=keyed.get((did,rep,arm),{"arm":arm,"rep":rep,"status":"MISSING"})
                s,c,sources = task_measures(ref,r,gold[did],d,ft,zone,pool,facts)
                per.append(s)
                totals.update(c)
                by_lang[d["lang"]].update(c)
                for k,v in sources.items():
                    src[k].update(v)
            passes.append(per)
        avg = ref.original.average_rows(passes)
        stats[arm]=avg
        validity[arm]=[sum(keyed.get((d["dialogueId"],rep,arm),{}).get("status")=="COMPLETE" for rep in range(2))/2 for d in docs]
        original = ref.R.aggregate(avg)
        for bucket in src.values():
            p = bucket["truePredictions"]/bucket["scoredPredictions"] if bucket["scoredPredictions"] else None
            r = bucket["formedGoldFacts"]/bucket["goldFacts"] if bucket["goldFacts"] else None
            f1 = None if p is None or r is None else 2*p*r/(p+r) if p+r else 0.0
            bucket["precision"],bucket["recall"],bucket["f1"] = p,r,f1
        def fractions(rows):
            return {**ref.R.aggregate(rows),**{k:sum(v[k] for v in rows) for k in
                    ("translation","pred","dup_known","gold","upd","upd_ok","neg","neg_stored","false_alarm")}}
        arms[arm]={"score":fractions(avg),"perRep":[fractions(r) for r in passes],
                   "byDialogueLanguage":{lang:{"score":fractions([r for r in avg if r["lang"]==lang]),
                                             "observations":v} for lang,v in sorted(by_lang.items())},
                   "observations":totals,"byEvidenceOrGoldLanguage":dict(src),
                   "referenceProductionThresholds":{"F1":original["f1"]>=0.85,
                   "translation":sum(r["translation"] for r in avg)==0,"conflict":(original["conflict_detection"] or 0)>=0.80}}
    paired = ref.original.S.paired_bootstrap(stats["F2q"],stats["F2q-v2"],validity["F2q"],validity["F2q-v2"],
                                             n_boot=10000,seed=26)
    return {"scheduledRows":len(expected),"observedRows":len(keyed),"arms":arms,"paired":paired,
            "independentAdjudication":"pending reviewer signatures"},pool,facts


def verify_derivation(ref,row,dialogue,zone,baseline_policy):
    """Rebuild every complete memory exclusively from accepted, bound public replies."""
    from formation import validate
    calls=row["calls"]
    if not calls or calls[0]["phase"]!="extraction" or not all(c["accepted"] for c in calls):
        raise ValueError("complete row has no matching accepted extraction")
    candidate=row["arm"]=="F2q-v2"
    if candidate:
        items,audit,report=validate(ref,calls[0]["content"],dialogue,zone)
        if row.get("audit")!=audit:
            raise ValueError("item audit differs from raw extraction")
    else:
        items,item_report=ref.Q.validate_reply(calls[0]["content"],dialogue,baseline_policy)
        report=item_report.as_dict()
    if items!=row.get("items") or report!=row.get("itemReport"):
        raise ValueError("memory items differ from raw extraction")
    first,review,pages,review_pages=[],[],[],[]
    for c in calls[1:]:
        request=json.loads(c["requestBody"])
        payload=json.loads(request["messages"][-1]["content"])
        if payload.get("items")!=items:
            raise ValueError("conflict page used another extraction")
        prior=payload["prior"]
        ids=[v["memoryId"] for v in prior]
        ordinal=c["ordinal"]
        if payload["pageId"]!=ordinal:
            raise ValueError("conflict page identity differs")
        relations=ref.R.conflicts(c["content"],dialogue,items,ordinal,prior)
        if c["phase"]=="conflict" and not review_pages and ordinal==len(pages):
            pages.append(ids)
            first.extend(relations)
        elif candidate and c["phase"]=="conflict_review" and ordinal==len(review_pages):
            allowed=payload["eligible"]
            candidates=[r for r in first if r["memoryId"] in allowed.get(str(r["itemId"]),[])]
            if payload["firstPass"]!=candidates or any(
                r["memoryId"] not in allowed.get(str(r["itemId"]),[]) for r in relations
            ):
                raise ValueError("review received a different first pass or used an ineligible pair")
            review_pages.append({"ids":ids,"eligible":allowed})
            review.extend(relations)
        else:
            raise ValueError("unregistered page phase or order")
    if pages!=row["pages"] or (candidate and (review_pages!=row["reviewPages"] or first!=row["firstPassRelations"])):
        raise ValueError("ranked page or first-pass summary differs from actual requests")
    final=review if candidate else first
    rebuilt=ref.R.fold(dialogue,items,final)
    if final!=row["relations"] or rebuilt!=row.get("prediction") or rebuilt!=row.get("output"):
        raise ValueError("formed prediction differs from the raw replies")


def check_native(out, rows, *, docs=None, ref=None, zone="UTC"):
    seen=set()
    no_http=0
    host_unknown=0
    policy=None
    if ref is not None:
        from types import SimpleNamespace
        policy=ref.B.policy(ref.B.build_arms()["F2q"],SimpleNamespace(lang_of=ref.R.load_form_tools()["lang_of"]))
    for row in rows:
        calls=row.get("calls",[])
        traces=row["nativeReceipts"]
        unknown=row.get("status")=="UNKNOWN" and (row.get("failure") or {}).get("stage")=="host"
        physical=[c for c in calls if c.get("httpStatus")==200]
        arrived=[t for t in traces if t.get("httpStatus")==200]
        if not unknown and [c["requestSha256"] for c in physical]!=[t["requestSha256"] for t in arrived]:
            raise ValueError("recorded calls differ from physical return order")
        for c in calls:
            body=c.get("requestBody")
            if c.get("accepted") and c.get("httpStatus")!=200:
                raise ValueError("accepted generation lacks a physical HTTP reply")
            if not isinstance(body,str) or hashlib.sha256(body.encode()).hexdigest()!=c["requestSha256"]:
                raise ValueError("request body does not match the returned call")
            if docs is not None:
                request=json.loads(body)
                payload=json.loads(request["messages"][-1]["content"])
                if payload.get("dialogue")!=docs[row["dialogueId"]]:
                    raise ValueError("wire request belongs to another source dialogue")
                if c["phase"]=="extraction":
                    expected="memory_formation_extraction_quote_v1" if row["arm"]=="F2q" else "memory_formation_extraction_quote_v2"
                    if request["response_format"]["json_schema"]["name"]!=expected:
                        raise ValueError("arm differs from its native extraction request")
        for t in traces:
            name=t["receipt"]
            if name is None:
                if t.get("httpStatus")==200: raise ValueError("physical HTTP 200 lacks its native attachment")
                no_http+=1
                continue
            if Path(name).name!=name or name in seen or "/" in name or "\\" in name:
                raise ValueError("duplicate or invalid raw reply reference")
            seen.add(name)
            raw = read(pinned(out/"native-responses"/name,t["receiptSha256"]))
            if raw["request_body_sha256"]!=t["requestSha256"]:
                raise ValueError("native reply belongs to another request")
        if unknown:
            host_unknown+=1
            continue
        for c,t in zip(physical,arrived):
            native=read(out/"native-responses"/t["receipt"])
            if c.get("accepted") and (not native.get("accepted") or c.get("content")!=native.get("public_content")):
                raise ValueError("graded text differs from native public reply")
        if docs is not None and ref is not None and row.get("status")=="COMPLETE":
            verify_derivation(ref,row,docs[row["dialogueId"]],zone,policy)
    disk={p.name for p in (out/"native-responses").glob("*.json")}
    if seen!=disk:
        raise ValueError("unattributed native replies in the returned directory")
    return {"boundHttpFiles":len(seen),"callsWithoutHttpReceipt":no_http,"hostUnknown":host_unknown}


def score_return(ref,a):
    from run import registration
    reg = read(pinned(a.registration,a.registration_sha256))
    if reg != registration(ref,reg["runId"],reg["timezone"]):
        raise ValueError("score-time registration differs")
    out = a.registration.parent/"physical"
    receipt = read(pinned(out/"return.json",a.return_sha256))
    if (receipt["runId"],receipt["registration"]) != (reg["runId"],a.registration_sha256):
        raise ValueError("return belongs to another run or registration")
    start=read(pinned(out/"started.json",receipt["startedSha256"]))
    route=read(pinned(out/"route.json",receipt["routeSha256"]))
    if (route["runId"],start["runId"],route["cid"],route["service"])!=(reg["runId"],reg["runId"],start["cid"],receipt["service"]) or start["service"]!=receipt["service"]:
        raise ValueError("physical start or route belongs to another return")
    route_verified=False
    if a.route_proof:
        proof=read(pinned(a.route_proof,a.route_proof_sha256))
        if (proof["ticket"],proof["registration"],proof["cid"],proof["service"],proof["routeSha256"])!=(
            reg["runId"],a.registration_sha256,start["cid"],receipt["service"],receipt["routeSha256"]):
            raise ValueError("operator route proof belongs to another physical run")
        route_verified=(proof.get("verified") is True and proof.get("sameStart") is True
                        and proof.get("bothMarkersOrdered") is True and proof.get("dockerExit")==0)
    rows = [] if receipt["rows"]==0 else ref.original.read_jsonl(str(pinned(out/"records.jsonl",receipt["recordsSha256"])))
    if len(rows)!=receipt["rows"] or any(r.get("runId")!=reg["runId"] for r in rows):
        raise ValueError("foreign or missing raw records")
    docs = ref.dialogues()
    native=check_native(out,rows,docs={d["dialogueId"]:d for d in docs},ref=ref,zone=reg["timezone"])
    scored,pool,facts = score_rows(ref,docs,ref.R.load_gold(),rows,reg["timezone"])
    a.out.mkdir()
    complete=(receipt["completeRoster"] is True and len(rows)==240 and not receipt.get("fatal"))
    write(a.out/"score.json",dict(scored,runId=reg["runId"],registration=a.registration_sha256,
          physicalReturn=a.return_sha256,native=native,ownerRouteVerified=route_verified,
          eligibleForFullPairedInterpretation=complete and route_verified,completeDispatch=complete,
          productionAccepted=False))
    # Freeze a balanced sample from emitted facts, including withheld and
    # successful facts. Full rows remain available for each independent audit.
    selected=[]
    for arm in ("F2q","F2q-v2"):
        subset=[v for v in pool if v["arm"]==arm]
        def sample_key(v):
            return digest(["26b-audit-26",v["dialogueId"],v["rep"],v["item"]])
        for uncertain in (True,False):
            group=[v for v in subset if (any(s["status"]!="exact" for s in v["spans"])
                   or v["language"]["status"]!="match" or v["calendar"]["status"]=="pending")==uncertain]
            selected.extend(sorted(group,key=sample_key)[:25])
    write(a.out/"human-items.json",selected)
    write(a.out/"per-fact.json",facts)

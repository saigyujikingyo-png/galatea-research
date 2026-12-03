"""Run the actual reference CPU retriever on synthetic statements and persist the two origins."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from formation import run_candidate
from reference import Reference, quiet_children, write


class Counter:
    # A synthetic counter for a scripted model; never used by run.py run.
    def count(self,messages):
        return sum(len(m["content"]) for m in messages)//3


class SyntheticModel:
    def __init__(self,d):
        self.d = d
        self.requests=[]
    def complete(self,body,timeout):
        request=json.loads(body)
        p=json.loads(request["messages"][-1]["content"])
        self.requests.append(p)
        if "pageId" not in p:
            text=self.d["turns"][0]["text"]
            value={"version":1,"dialogueId":self.d["dialogueId"],"items":[{"id":0,"op":"assert","kind":"fact",
                "statement":"I have stopped drinking coffee.","validFrom":self.d["date"],"validTo":None,
                "evidence":[{"turn":0,"speaker":"partner","quote":text}],"targets":[]}]}
        else:
            value={"version":1,"dialogueId":self.d["dialogueId"],"pageId":p["pageId"],"relations":[]}
        return {"httpStatus":200,"accepted":True,"finishReason":"stop","content":json.dumps(value,ensure_ascii=False)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    quiet_children()
    ref=Reference(a.reference)
    d={"dialogueId":"synthetic-cpu-26b","date":"2027-01-08","lang":"en",
       "turns":[{"speaker":"partner","lang":"en","text":"I have given up coffee and I buy tea now."}]}
    client=SyntheticModel(d)
    ctx=ref.context(client,Counter())
    try:
        row=run_candidate(ref,d,ctx,"UTC")
        if not (row["status"]=="COMPLETE" and row["reviewInvocations"]>=1 and row["encodeInvocations"]==2
                and all(g[0]["rankReturned"] for g in row["rankQueries"].values())):
            raise RuntimeError(str(row.get("failure") or row["rankQueries"]))
        write(a.out,{"scope":"real frozen E5 CPU and Node Core index; scripted language model",
                     "modelGenerations":0,"scriptedCalls":len(client.requests),
                     "encoder":ctx.encoder.name,"ranker":ctx.ranker.name,"visibleBank":len(ctx.bank.pool),
                     "statementQuery":row["items"][0]["statement"],
                     "quoteQuery":d["turns"][0]["text"],"perItem":row["rankQueries"],
                     "actualFirstPages":row["pages"],"actualScriptedReviewPages":row["reviewPages"]})
    finally:
        ref.original.close_ranker(ctx.ranker)


if __name__=="__main__":
    main()

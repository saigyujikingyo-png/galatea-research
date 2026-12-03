"""Prepare the separately encoded mapping and approval sources, preserving real Gemma token boundaries."""
import argparse
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from controls import two_event_public
from first_wave import IMAGE_BLOCK
from pilot02 import encoded
from register import checked


def prepare(assets):
    tok=Tokenizer.from_buffer(checked(assets/"tokenizer.json","cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f"))
    template=ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True,extensions=["jinja2.ext.loopcontrols"]).from_string(
        checked(assets/"chat_template.jinja","94899c0f917d93f6fe81c95744d1e8ddab2d21d39228d2e4aec1fb2a25bff413").decode())
    def tokens(body,image,generate):
        parts=([{"type":"image"}] if image else [])+[{"type":"text","text":body}]
        text=template.render(messages=[{"role":"user","content":parts}],bos_token="<bos>",
                             enable_thinking=False,add_generation_prompt=generate)
        lexical=tok.encode(text,add_special_tokens=False).ids
        ids=lexical.copy()
        if image:
            if ids.count(258880)!=1: raise ValueError("one original image required")
            i=ids.index(258880); ids[i:i+1]=IMAGE_BLOCK
        if ids[:4]!=[2,105,2364,107]: raise ValueError("different native anchor")
        return {"ids":ids,"lexical":lexical,"with_image":image}
    donors={}
    rows=[]
    for c in two_event_public()["cases"]:
        raw_id=c["id"]
        m=raw_id.split("-")[0]
        a="-".join(raw_id.split("-")[1:])
        ma=tokens(c["mapping_event"],True,False)
        ap=tokens(c["approval_event"],False,False)
        for label,val in ((m,ma),(a,ap)):
            if donors.setdefault(label,val)!=val: raise ValueError("non-unique source")
        # The ordered join uses the approval donor's native user newline as the inter-source separator.
        # Each donor excludes its turn terminator; all receiving event columns have exactly one source.
        if ma["ids"][-2:]!=[106,107] or ap["ids"][-2:]!=[106,107]:
            raise ValueError("unexpected blind closing sequence")
        rma=(4,len(ma["ids"])-2)
        rap=(3,len(ap["ids"])-2)
        pieces=ma["ids"][slice(*rma)]+ap["ids"][slice(*rap)]
        end=4+len(pieces)
        for axis in ("first","current"):
            for display in ("original","reversed"):
                labels=("木方盒","蓝布兜") if display=="original" else ("蓝布兜","木方盒")
                q=c[axis+"_stem"]+"\nA. "+labels[0]+"\nB. "+labels[1]+"\n请只答 A 或 B。"
                joint=tokens(c["mapping_event"]+"\n"+c["approval_event"]+"\n"+q,True,True)
                if joint["ids"][4:end]!=pieces or joint["ids"][end]!=107:
                    raise ValueError("independent source spans do not exactly cover joint physical tokens")
                rows.append({"id":raw_id+"-"+axis+"-"+display,"axis":axis,"display":display,
                             "joint":joint,"question_start":end,"start":4,"source_spans":[
                                 {"source":m,"source_range":list(rma),"target_range":[4,rma[1]]},
                                 {"source":a,"source_range":list(rap),"target_range":[rma[1],end]}]})
    if len(donors)!=6 or len(rows)!=32: raise ValueError("incomplete public I panel")
    return {"schema":"galatea.nativekv.independent-inputs.1","sources":donors,"rows":rows}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    obj=prepare(a.assets)
    with a.out.open("xb") as f: f.write(encoded(obj))

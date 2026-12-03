"""Finite, asynchronous companion to a tool-intent readout.

The small LM scores *the exact next token* of valid request strings. The finite
prefix trie admits the terminal only at an approved full candidate. The value
always comes from the current retrieval cue / readable item catalogue; the
original Core grants and TTL are still checked when invoking the actual tool.
"""
import json
import torch


def constrained_choice(model, tokenizer, prompt, kind, options):
    if kind not in ("read","recall") or not 1 <= len(options) <= 32:
        raise ValueError("sidecar catalogue")
    texts={}
    for option in options:
        if not isinstance(option,str) or not option.strip() or len(option.encode())>256:
            raise ValueError("invalid value")
        body=json.dumps({"kind":kind,"value":option},ensure_ascii=False,separators=(",",":"))
        key=tuple(tokenizer.encode(body,add_special_tokens=False))
        if not key or key in texts or tokenizer.decode(key,skip_special_tokens=False,clean_up_tokenization_spaces=False)!=body:
            raise ValueError("irreversible tokenizer")
        texts[key]=option
    root={}
    terminal=-1
    for key,value in texts.items():
        node=root
        for token in key: node=node.setdefault(token,{})
        node[terminal]=value
    device=next(model.parameters()).device
    ids=tokenizer(prompt,return_tensors="pt").input_ids.to(device)
    past=None; node=root
    with torch.inference_mode():
        while True:
            # Multi-token runs with a single path need no sampling, but must still
            # be prefetched before a later branch so cache positions stay exact.
            forced=[]
            while terminal not in node and len(node)==1:
                token,node=next(iter(node.items()));forced.append(token)
            if terminal in node:
                if len(node)!=1:raise ValueError("non-prefix-free catalogue")
                return {"kind":kind,"value":node[terminal]}
            if forced: ids=torch.cat((ids,torch.tensor([forced],device=device)),dim=1)
            out=model(input_ids=ids,past_key_values=past,use_cache=True)
            past=out.past_key_values
            candidates=sorted(node); logits=out.logits[0,-1,candidates]
            selected=candidates[int(logits.argmax())]
            ids=torch.tensor([[selected]],device=device)
            node=node[selected]

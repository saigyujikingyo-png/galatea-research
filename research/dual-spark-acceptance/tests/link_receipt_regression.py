"""CPU-only reproduction of RegisteredLink's tx/rx fields and the upstream ready mark."""
import copy,sys
from pathlib import Path
sys.path.insert(0,str(Path(sys.argv[1])/"offline"))
from trace_link import join
from latency import sample

def envelope(kind,direction,mid,parent,sha):
    return dict(kind=kind,direction=direction,message_id=mid,in_reply_to=parent,session="s",source_id="src",
                event_id="e" if kind!="focus" else None,version=1 if kind!="focus" else None,epoch=3,
                expires_ms=240000,sha256=sha,sources=[])
records=[]
def record(node,kind,**parts):
    records.append(dict(node=node,record=kind,clock_id=node+"-boot",**parts))
def send(node,peer,h,n,posted,arrived,accepted,reply,readable):
    record(node,"tx_intent",header=h,body_bytes=n,frame_bytes=n+400)
    record(node,"tx_complete",message_id=h["message_id"],posted_ns=posted,done_ns=posted+15,native={"transport_ns":15})
    record(peer,"rx_arrived",header=h,body_bytes=n,frame_bytes=n+400,arrived_ns=arrived,native={"transport_ns":52})
    record(peer,"rx_accepted",message_id=h["message_id"],accepted_ns=accepted,reply_id=reply,device_readable=readable)
h="3"*64
focus=envelope("focus","A_TO_B","q",None,"1"*64)
event=envelope("event","B_TO_A","p","q",h)
ready=envelope("ready","A_TO_B","r","p",h)
send("A","B",focus,34,100,9200,9250,"p",False)
record("B","kv_ready",message_id="p",ready_ns=9300)
send("B","A",event,4003840,9350,225,240,"r",True)
send("A","B",ready,0,252,9540,9560,None,False)
trials=[]
for name in ["kv5","recall","cue"]:
    trials.append(dict(route=name,uid=name,initiator="B" if name=="kv5" else "A",peer="A" if name=="kv5" else "B",
        event_message_id="p",cue_message_id="q",payload_format="global_raw_bf16",payload_tokens=391,tensor_bytes=4003840,
        thermal="warm",mode="solo",status="ok",registered_as_event=False,reencoded=False,cached_event_id="e"))
out=join(trials,records)
assert [round(sample(x)*1e6) for x in out]==[260,140,125]
bad=copy.deepcopy(records)
next(x for x in bad if x["record"]=="rx_accepted" and x["node"]=="A" and x["message_id"]=="p")["device_readable"]=False
try: join(trials,bad)
except ValueError: pass
else: raise AssertionError("missing device fence accepted")
bad=copy.deepcopy(records); next(x for x in bad if x["record"]=="kv_ready")["clock_id"]="another-boot"
try: join(trials,bad)
except ValueError: pass
else: raise AssertionError("mixed clocks accepted")
print("synthetic link projections: kv5=260 ns, recall=140 ns, reverse cue=125 ns; two negative checks passed")

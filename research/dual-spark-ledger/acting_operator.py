"""Rebind the acting device operator. Reuse the already signed inputs and the existing exact Windows writer."""
import argparse
import copy
import io
import json
from pathlib import Path
import zipfile
from amend import checked_read, digest, encoded, record

THREAD="deployment-a8c25f6859b8"
OLD_THREAD="deployment-ebc25987700d"
AUTH="d6ab19d65c75a1314446ea85b4d272f2039eeccbbd17cfaba2b7ae342cad0654"
PRIOR={
 "native-kv-public-ab-w01-r02":"3e0160a7c8acfea35b4c499ba769764b69a3276acf5582a64451c0ff7cddee15",
 "native-kv-duplex-ab-w02-r02":"c13d5982cde47ed395cad5ac9779aa72ed5b066bbd3c776d36cd2840a8b728cf",
 "native-kv-expert-stock-b-w01-r01":"c3fbc22406b469e598e388c63d7eb7ba7c713872d463930ee334cf77daf6e687",
 "native-kv-expert-repair-b-w01-r01":"2e74d9d3274f646d472475be9426d80e8ff07cbeb3bd6dd2407c630b1653d121",
}
PREP="prepare-codex-operator-01"

def change_source(name,data):
    if name=="reference/diagnostic_entry.py" or not name.endswith(".py"):
        return data
    result=data
    for a,b in ((b'"Cedar"',b'"Codex"'),(b"'Cedar'",b"'Codex'"),
                (b"Sole launcher Cedar.",b"Sole launcher Codex."),
                (OLD_THREAD.encode(),THREAD.encode()),(b"prepare-codex-ledger-01",PREP.encode())):
        result=result.replace(a,b)
    if result!=data:
        compile(result,name,"exec")
    return result

def build(parent,authority,out):
    rel_bytes=(parent/"release.json").read_bytes()
    rel=json.loads(rel_bytes)
    tag=rel["ticket"]
    if PRIOR.get(tag)!=digest(rel_bytes):
        raise ValueError("different signed input")
    checked_read(authority,AUTH)
    expert=tag.startswith("native-kv-expert")
    issue_name="operator/ISSUE.json" if expert else "ISSUE.json"
    book_name="allocation.json" if tag.startswith("native-kv-public") else "wave-inputs.json"
    old=checked_read(parent/"ISSUE.json",rel["issue_sha256"])
    archive=checked_read(parent/rel["archive"],rel["archive_sha256"])
    sheet=checked_read(parent/"RUN.md",rel["run_sha256"])
    sheet=sheet.replace(b"Cedar",b"Codex").replace(OLD_THREAD.encode(),THREAD.encode()).replace(b"prepare-codex-ledger-01",PREP.encode())
    book=checked_read(parent/book_name,rel["input_book_sha256"])
    j=json.loads(old)
    if (j["launcher"],j["launcher_thread"],j["ledger_writer"])!=("Cedar",OLD_THREAD,"Codex"):
        raise ValueError("previous physical identity differs")
    j.update(launcher="Codex",launcher_thread=THREAD)
    for holder in ([j] if expert else j["nodes"].values()):
        if not holder["reservation_text"].endswith("Sole launcher Cedar. Ledger writer Codex."):
            raise ValueError("unexpected previous role binding")
        holder["reservation_text"]=holder["reservation_text"].replace("Sole launcher Cedar.","Sole launcher Codex.")
    files={};changes={}
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        infos=z.infolist()
        if z.testzip() or z.read(issue_name)!=old or len(infos)!=len(j["files"])+1:
            raise ValueError("damaged previous archive")
        for n,pin in j["files"].items():
            data=z.read(n)
            if record(data)!=pin:raise ValueError(n)
            files[n]=sheet if n=="physical/RUN.md" else change_source(n,data)
            if files[n]!=data:
                changes[n]={"before":pin,"after":record(files[n])}
    amendment=dict(revision="codex-operator-r01",authority_sha256=AUTH,previous_release_sha256=digest(rel_bytes),
                   previous_issue_sha256=digest(old),previous_archive_sha256=digest(archive),
                   launcher="Codex",launcher_thread=THREAD,ledger_writer="Codex",prepare_name=PREP,
                   builder_sha256=digest(Path(__file__).read_bytes()),changed_members=changes)
    j["operator_amendment"]=amendment
    j["files"]={n:record(b) for n,b in sorted(files.items())}
    if tag.startswith("native-kv-duplex"):
        history=j["sources"]
        for name,change in changes.items():
            inherited=history["inherited_members"].pop(name,None)
            prior=history["changed"].get(name)
            history["changed"][name]={"before":prior["before"] if prior else inherited,"after":change["after"]}
    files[issue_name]=encoded(j,expert)
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,"w") as z:
        for info in infos:z.writestr(copy.copy(info),files[info.filename])
    data=buffer.getvalue()
    rel.update(bytes=len(data),archive_sha256=digest(data),issue_sha256=digest(files[issue_name]),
               run_sha256=digest(sheet),operator_amendment_sha256=digest(encoded(amendment,expert)))
    contents={rel["archive"]:data,"ISSUE.json":files[issue_name],"release.json":encoded(rel,expert),
              book_name:book,"RUN.md":sheet}
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    for filename,b in contents.items():
        with (out/filename).open("xb") as f:f.write(b)
        checked_read(out/filename,digest(b))
    return {n:digest(b) for n,b in contents.items()}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for field in ("parent","authority","out"):p.add_argument("--"+field,type=Path,required=True)
    print(json.dumps(build(**vars(p.parse_args())),sort_keys=True))

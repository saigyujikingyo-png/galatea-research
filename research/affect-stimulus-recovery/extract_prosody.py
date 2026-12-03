"""Produce paired synthetic B12 observations from one mono dry speech WAV. CPU only."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import types
import wave

import numpy as np

PIN = "ff7377def2c8202aa24bbf00ffb537d8f708219a"
NAMES = ("rise", "original", "fall")
NOVEL = {"rise": "fall", "fall": "rise", "original": "rise"}
RATE = 16000
WIN = 512
REPEATS = 12
HOLD_MS = 700


def edge_module(repo, path):
    source = subprocess.check_output(["git", "-C", str(repo), "show", PIN + ":" + path])
    module = types.ModuleType(path.removesuffix(".py").replace("/", "."))
    exec(compile(source, PIN + "/" + path, "exec"), module.__dict__)
    return module, hashlib.sha256(source).hexdigest()


def read_wav(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) != (1, RATE, 2):
            raise ValueError("A mono 16 kHz, 16-bit PCM synthetic utterance is required")
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768


def pitch_shape(dry, ffmpeg, base, span):
    duration = len(dry) / RATE
    def ratio(position):
        return 2 ** ((base + span * (position - .5)) / 12)
    commands = ";".join(f"{duration*i/24:.6f} rubberband@curve pitch {ratio(i/24):.9f}" for i in range(1,25))
    filters = (f"asetnsamples=n=256:p=0,asendcmd=c='{commands}',"
               f"rubberband@curve=tempo=1:pitch={ratio(0):.9f}:formant=preserved")
    cmd = [ffmpeg,"-nostdin","-hide_banner","-loglevel","error","-threads","1","-filter_threads","1",
           "-f","f32le","-ar",str(RATE),"-ac","1","-i","pipe:0","-af",filters,"-f","f32le","pipe:1"]
    proc = subprocess.run(cmd, input=dry.astype("<f4").tobytes(), capture_output=True)
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode(errors="replace"))
    raw = np.frombuffer(proc.stdout, dtype="<f4")
    if len(raw) < len(dry)*.8 or not np.all(np.isfinite(raw)):
        raise ValueError("The pitch shifter returned a truncated or nonfinite utterance")
    return np.pad(raw, (0, max(0,len(dry)-len(raw))))[:len(dry)]


def active_frames(dry):
    frames = dry[:(len(dry)//WIN)*WIN].reshape(-1,WIN)
    rms = np.sqrt(np.mean(frames.astype(np.float64)**2,axis=1))
    return rms > .0063  # fixed dry-wave mask around -44 dBFS, common to every pitch treatment


def equal_level(pcm, mask, dbfs):
    active = pcm[:len(mask)*WIN].reshape(-1,WIN)[mask].astype(np.float64)
    rms = np.sqrt(np.mean(active**2))
    if rms == 0:
        raise ValueError("No acoustic support in the dry speech interval")
    scaled = pcm * (10**(dbfs/20)/rms)
    if float(np.max(np.abs(scaled))) > 1:
        raise ValueError("Requested level would clip a rendition")
    return scaled.astype(np.float32)


def observe(pcm, mask, onset, frontend, prosody):
    ear = frontend.Frontend(vad=False)
    frames = []
    for k, speech in enumerate(mask):
        data = ear.step(pcm[k*WIN:(k+1)*WIN])
        frames.append({"t":onset+k*prosody.DT, "p":1.0 if speech else 0.0,
                       "db":data["u_db"], "f0":data["u_f0"], "voiced":bool(data["u_voiced"]),
                       "own":False})
    return prosody.summarize(frames, [])


def emit(args):
    ear, ear_hash = edge_module(args.edge_repo, "brainstem/features.py")
    prosody, b_hash = edge_module(args.edge_repo, "prosody.py")
    bridge, bridge_hash = edge_module(args.edge_repo, "affect_features.py")
    versions = {"B12": "prosody-b/2:" + b_hash + ":plain"}
    dry = read_wav(args.dry_wav)
    mask = active_frames(dry)
    ms = len(mask) * 32
    spacing = max(2400, ms+200)
    root = Path(args.results)
    rng = random.Random(args.seed)
    prefix = root / ("prosody-" + str(args.seed))
    with Path(str(prefix)+"-inputs.ndjson").open("x",encoding="utf8",newline="\n") as inputs, \
         Path(str(prefix)+"-truth.ndjson").open("x",encoding="utf8",newline="\n") as truths:
        for i in range(args.count):
            span, base = rng.uniform(7,11), rng.uniform(-1.5,1.5)
            target = rng.uniform(-33,-24) if i%12!=11 else -68
            curves = {"rise":span, "fall":-span, "original":0}
            pcm = {n:equal_level(pitch_shape(dry,args.ffmpeg,base,curves[n]),mask,target) for n in NAMES}
            case = f"{args.seed}-{i}"
            order = list(NAMES)
            rng.shuffle(order)
            time, seq, observations, reference = ms+100, 0, [], []
            baseline = rng.uniform(-.68,.68)
            for main in order:
                for j,name in enumerate([main]*REPEATS+[NOVEL[main],main]):
                    if j==REPEATS+1:
                        time += 60_000
                    seq += 1
                    start = (time-ms)/1000
                    values,meta = observe(pcm[name],mask,start,ear,prosody)
                    source = {"body_id":"synthetic-body","session":case,"seq":2*seq-1}
                    producer = {"own_sound":False, "meta":meta, "values":values, "t_on":start, "t_off":time/1000,
                                "measurement":{"sourceEpoch":case,"sampleSeq":seq}}
                    packet = bridge.from_prosody(producer,source,versions)
                    packet.update({"body_id":"synthetic-body","session":case,"seq":2*seq})
                    observations.append({"atMs":time,"record":packet})
                    reference.append({"name":name,"usual":main,"phase":j,"atMs":time})
                    time += spacing
                time += 60_000
            inputs.write(json.dumps({"id":case,"baseline":baseline,"observations":observations},separators=(",",":"))+"\n")
            truths.write(json.dumps({"id":case,"references":reference,"spanSemitones":span,"transposition":base,
                                     "targetDb":target},separators=(",",":"))+"\n")
    metadata = {"seed":args.seed,"scenes":args.count,"observationsPerScene":3*(REPEATS+2),
                "dryWavSha256":hashlib.sha256(Path(args.dry_wav).read_bytes()).hexdigest(),"dryFrames":len(dry),
                "edgeCommit":PIN,"frontendSha256":ear_hash,"prosodySha256":b_hash,"bridgeSha256":bridge_hash,
                "ffmpeg":subprocess.check_output([args.ffmpeg,"-version"],text=True).splitlines()[0],
                "numpy":np.__version__,"holdMs":HOLD_MS,"spacingMs":spacing}
    with Path(str(prefix)+"-metadata.json").open("x",encoding="utf8") as out:
        json.dump(metadata,out,indent=2)
    print(json.dumps(metadata,ensure_ascii=False))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dry_wav")
    parser.add_argument("edge_repo")
    parser.add_argument("results")
    parser.add_argument("seed",type=int)
    parser.add_argument("--count",type=int,default=48)
    parser.add_argument("--ffmpeg",default="ffmpeg")
    emit(parser.parse_args())

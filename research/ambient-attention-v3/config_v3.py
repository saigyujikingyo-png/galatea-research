"""Single frozen numeric contract for the synthetic ambient study."""
import hashlib,json
from pathlib import Path
_PATH=Path(__file__).with_name("contract.json")
CONTRACT=json.loads(_PATH.read_text(encoding="utf8"))
CONTRACT_SHA=hashlib.sha256(_PATH.read_bytes()).hexdigest()
SR=CONTRACT["sampleRate"];FFT=CONTRACT["fftSamples"]
FRAMES=CONTRACT["shortFramesPerStep"];WINDOW=FFT*FRAMES;DT=WINDOW/SR
STEPS=CONTRACT["steps"];BINS=CONTRACT["melBins"]
CLASSES=tuple(CONTRACT["classes"]);C=len(CLASSES)
ARMS=tuple(CONTRACT["arms"]);D=CONTRACT["data"]
SPLITS={k:tuple(CONTRACT["sources"][k]) for k in ("train","dev")}

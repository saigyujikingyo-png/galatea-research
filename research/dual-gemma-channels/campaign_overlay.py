"""Load the pinned training-side Transformers wheel in a single campaign CLI process."""
from contextlib import contextmanager
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from pilot_inputs import file_sha, require


WHEEL = "transformers-5.22.2-py3-none-any.whl"
SHA256 = "829c2820aff91730b8ec45a4b8ff4be07f586a140b68a9073998b36fa35297dc"


@contextmanager
def training_transformers(wheel):
    require(wheel.name == WHEEL and file_sha(wheel) == SHA256, "unknown training Transformers wheel")
    require("transformers" not in sys.modules, "install the overlay before importing either model stack")
    with TemporaryDirectory(prefix="gemma-training-transformers-") as directory:
        with ZipFile(wheel) as source:
            source.extractall(directory)
        old_path = os.environ.get("PYTHONPATH")
        sys.path.insert(0, directory)
        os.environ["PYTHONPATH"] = os.pathsep.join(x for x in (directory, old_path) if x)
        try:
            import transformers
            require(transformers.__version__ == "5.22.2" and
                    Path(transformers.__file__).resolve().is_relative_to(Path(directory).resolve()),
                    "wrong active training Transformers")
            yield
        finally:
            sys.path.remove(directory)
            if old_path is None:
                os.environ.pop("PYTHONPATH", None)
            else:
                os.environ["PYTHONPATH"] = old_path

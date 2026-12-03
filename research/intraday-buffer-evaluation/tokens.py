"""Batch lengths of exact plain prompts, without control tokens or network requests."""
import json
import sys

if len(sys.argv) == 3:
    sys.path.insert(0, sys.argv[2])

from tokenizers import Tokenizer

tokenizer = Tokenizer.from_file(sys.argv[1])
for line in sys.stdin:
    values = json.loads(line)
    encoded = tokenizer.encode_batch(values, add_special_tokens=False)
    print(json.dumps([len(item.ids) for item in encoded]), flush=True)

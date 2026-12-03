"""New single-turn labels profile. Offline CPU, no weights, network, training or file output.

P = encode(official no-thinking generation prompt), T = encode(answer + im_end).
IDs are P || T, labels are -100 for P and the exact IDs of T. The historical
full-template trailing newline is not appended. Right padding is masked by
position, even though pad and the supervised EOS share ID 11.
"""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import socket
import sys

stage = 'REQUEST_READ'
POLICY = dict(version='CorpusMessagesTokenizer/0.1',
              model='nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4',
              revision='da5b2650a835292c678994a1fa3fb653250fb508',
              tokenizerSha256='d0432ad8b1c2984a2e2dca82e1933e3fd5628df6e95c51fba4c3ee9950dce299',
              templateSha256='1369e90b19976f99ce2070eb21ade8fcb4af640f008e14e82af5c5e89a9cc816',
              templatePolicy='SINGLE_USER_ASSISTANT_NO_REASONING/1',
              lossPolicy='PROMPT_IGNORED_ANSWER_AND_IM_END/1', addSpecialTokens=False,
              eosTokenId=11, padTokenId=11, maxTokens=16384, maxBatchRows=32,
              packing='OFF', truncation='REJECT', padding='RIGHT_TO_BATCH_LONGEST')


class Refused(Exception):
    pass


def require(condition):
    if not condition:
        raise Refused()


def closed(value, keys):
    require(isinstance(value, dict) and set(value) == set(keys))
    return value


def unique_pairs(items):
    out = {}
    for key, value in items:
        require(key not in out)
        out[key] = value
    return out


def blocked(*args, **kwargs):
    raise Refused()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def sha(value):
    return hashlib.sha256(value if isinstance(value, bytes) else value.encode('utf-8')).hexdigest()


def asset(root, name, expected, maximum):
    path = root / name
    require(path.is_file() and not path.is_symlink())
    stat = path.stat()
    require(stat.st_nlink == 1 and 0 < stat.st_size <= maximum)
    data = path.read_bytes()
    require(len(data) == stat.st_size and sha(data) == expected)
    return data


def run():
    global stage
    raw = sys.stdin.buffer.read(2097153)
    require(0 < len(raw) <= 2097152)
    stage = 'REQUEST_PARSE'
    request = closed(json.loads(raw.decode('utf-8'), object_pairs_hook=unique_pairs,
                                parse_float=blocked, parse_constant=blocked),
                     ['version', 'profile', 'profileDigest', 'rows'])
    stage = 'REQUEST_SCHEMA'
    require(request['version'] == 'CorpusMessagesTokenRequest/0.1')
    p = closed(request['profile'], [*POLICY, 'assetRoot', 'runtime'])
    require(all(type(p[k]) is type(v) and p[k] == v for k, v in POLICY.items()))
    require(sha(canonical(p)) == request['profileDigest'])
    rows = request['rows']
    require(isinstance(rows, list) and 1 <= len(rows) <= 32)
    seen = set()
    for item in rows:
        closed(item, ['rowDigest', 'row'])
        require(isinstance(item['rowDigest'], str) and re.fullmatch('[a-f0-9]{64}', item['rowDigest']))
        require(item['rowDigest'] not in seen)
        seen.add(item['rowDigest'])
        row = closed(item['row'], ['messages'])
        require(isinstance(row['messages'], list) and len(row['messages']) == 2)
        for message, role, bound in zip(row['messages'], ['user', 'assistant'], [2048, 8192]):
            closed(message, ['role', 'content'])
            value = message['content']
            require(message['role'] == role and isinstance(value, str) and value.strip())
            require(0 < len(value.encode('utf-8')) <= bound)
            require(not re.search(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]|<\|[^<>]*\|>|</?think>', value, re.I))
    stage = 'RUNTIME_VERSION'
    runtime = closed(p['runtime'], ['python', 'tokenizers', 'jinja2', 'markupsafe'])
    require(platform.python_version() == runtime['python'])
    for name in ['tokenizers', 'jinja2', 'markupsafe']:
        require(importlib.metadata.version(name) == runtime[name])
    stage = 'ROOT_CANONICALITY'
    root = Path(p['assetRoot'])
    require(root.is_absolute() and root.is_dir() and os.path.normcase(str(root.resolve())) == os.path.normcase(str(root)))
    require(all(not directory.is_symlink() for directory in [root, *root.parents]))
    stage = 'TOKENIZER_ASSET'
    tokenizer_bytes = asset(root, 'tokenizer.json', p['tokenizerSha256'], 33554432)
    stage = 'TEMPLATE_ASSET'
    template_bytes = asset(root, 'chat_template.jinja', p['templateSha256'], 65536)
    socket.socket.connect = blocked
    socket.create_connection = blocked
    stage = 'IMPORT_TOKENIZERS'
    from tokenizers import Tokenizer
    from jinja2 import StrictUndefined
    from jinja2.sandbox import SandboxedEnvironment
    stage = 'LOAD_TOKENIZER'
    tokenizer = Tokenizer.from_str(tokenizer_bytes.decode('utf-8'))
    require(tokenizer.truncation is None and tokenizer.padding is None)
    require(tokenizer.token_to_id('<|im_end|>') == 11)
    stage = 'COMPILE_TEMPLATE'
    env = SandboxedEnvironment(undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True)
    env.globals['raise_exception'] = blocked
    template = env.from_string(template_bytes.decode('utf-8'))
    encoded = []
    for item in rows:
        user, assistant = item['row']['messages']
        stage = 'RENDER_PROMPT'
        prompt = template.render(messages=[user], add_generation_prompt=True, enable_thinking=False,
                                 truncate_history_thinking=False, medium_effort=False, tools=[])
        require(0 < len(prompt.encode('utf-8')) <= 131072)
        stage = 'ENCODE_PROMPT'
        prefix = tokenizer.encode(prompt, add_special_tokens=False).ids
        stage = 'ENCODE_FULL'
        target = tokenizer.encode(assistant['content'] + '<|im_end|>', add_special_tokens=False).ids
        stage = 'TOKEN_BOUNDS'
        require(len(prefix) > 0 and len(target) > 1 and len(prefix) + len(target) <= 16384)
        require(target[-1] == 11 and target.count(11) == 1)
        encoded.append((item, prefix, target))
    width = max(len(prefix) + len(target) for _, prefix, target in encoded)
    output = []
    for item, prefix, target in encoded:
        full = len(prefix) + len(target)
        padding = width - full
        ids = prefix + target + [11] * padding
        labels = [-100] * len(prefix) + target + [-100] * padding
        attention = [1] * full + [0] * padding
        chunks = [dict(inputIds=ids[i:i+2048], labels=labels[i:i+2048], attentionMask=attention[i:i+2048])
                  for i in range(0, width, 2048)]
        output.append(dict(rowDigest=item['rowDigest'], messagesDigest=sha(canonical(item['row'])),
                           promptTokens=len(prefix), answerTokens=len(target), fullTokens=full,
                           paddingTokens=padding, chunks=chunks, inputIdsDigest=sha(canonical(ids)),
                           labelsDigest=sha(canonical(labels)), attentionMaskDigest=sha(canonical(attention))))
    stage = 'RESULT'
    return dict(version='CorpusMessagesTokens/0.1', profileDigest=request['profileDigest'], rows=output)


if __name__ == '__main__':
    try:
        print(canonical(run()))
    except Exception as error:
        code = 'VALIDATION_REJECTED' if isinstance(error, Refused) else 'FILE_NOT_FOUND' if isinstance(error, FileNotFoundError) else 'ACCESS_DENIED' if isinstance(error, PermissionError) else 'PACKAGE_NOT_FOUND' if isinstance(error, importlib.metadata.PackageNotFoundError) else 'UNKNOWN'
        print(canonical(dict(version='CorpusTokenizerFailure/0.2', stage=stage, code=code)))
        sys.exit(1)

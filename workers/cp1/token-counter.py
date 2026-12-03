"""One immutable official tokenizer/template, exact complete-message counts."""
import hashlib
import importlib.metadata
import json
import pathlib
import platform
import socket
import sys


def fail(*args, **kwargs):
    raise RuntimeError('COUNTER_REFUSED')


def read():
    # JSON-encoding the already encoded messages can double its byte count.
    transport_limit = 2 * 524288 + 256
    line = sys.stdin.buffer.readline(transport_limit + 1)
    if not line:
        return None
    assert len(line) <= transport_limit and line.endswith(b'\n')
    return json.loads(line.decode('utf-8'))


def emit(value):
    print(json.dumps(value), flush=True)


try:
    init = read()
    assert init is not None
    config = init['config']
    root = pathlib.Path(config['assetRoot'])
    assert root.is_absolute() and root.is_dir() and root.resolve() == root
    assert platform.python_version() == config['runtime']['python']
    for name in ('tokenizers', 'jinja2', 'markupsafe'):
        assert importlib.metadata.version(name) == config['runtime'][name]
    blobs = []
    for name, digest, maximum in [('tokenizer.json', init['tokenizerSha256'], 33554432),
                                  ('chat_template.jinja', init['templateSha256'], 65536)]:
        path = root / name
        assert path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= maximum
        data = path.read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest
        blobs.append(data)
    socket.socket.connect = fail
    socket.create_connection = fail
    from tokenizers import Tokenizer
    from jinja2 import StrictUndefined
    from jinja2.sandbox import SandboxedEnvironment
    tokenizer = Tokenizer.from_str(blobs[0].decode('utf-8'))
    assert tokenizer.truncation is None and tokenizer.padding is None
    env = SandboxedEnvironment(undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True)
    env.globals['raise_exception'] = fail
    template = env.from_string(blobs[1].decode('utf-8'))
    thinking = init['thinking']
    assert thinking in ('off', 'medium', 'high')
    max_miss_attempts = init['maxMissAttempts']
    assert max_miss_attempts is None or (type(max_miss_attempts) is int and 1 <= max_miss_attempts <= 4096)
    emit({'ready': True})
    count = 0
    while True:
        request = read()
        if request is None:
            break
        count += 1
        assert max_miss_attempts is None or count <= max_miss_attempts
        encoded = request['encoded']
        assert isinstance(encoded, str) and len(encoded.encode('utf-8')) <= 524288
        assert hashlib.sha256(encoded.encode('utf-8')).hexdigest() == request['messagesSha256']
        rendered = template.render(messages=json.loads(encoded), add_generation_prompt=True,
                                   enable_thinking=thinking != 'off', medium_effort=thinking == 'medium',
                                   truncate_history_thinking=False, tools=[])
        assert 0 < len(rendered.encode('utf-8')) <= 1048576
        tokens = len(tokenizer.encode(rendered, add_special_tokens=False).ids)
        assert 0 < tokens <= 1048576
        emit({'tokens': tokens, 'messagesSha256': request['messagesSha256']})
except BaseException:
    emit({'error': 'COUNTER_UNAVAILABLE'})
    sys.exit(2)

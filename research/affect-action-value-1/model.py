"""Joint n2 + option-value arithmetic; the original n2 remains the only encoder/GRU."""
from __future__ import annotations
import hashlib
import importlib.util
import json
import math
import struct
import sys
from pathlib import Path
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('_action_value_original_n2', HERE.parent/'affect-live-n2/model.py')
M = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = M
_spec.loader.exec_module(M)
OPTIONS = ('THINK', 'RECALL', 'SPEAK', 'ASK', 'ACT', 'REST', 'SILENT')
SUPPORTED = ('SPEAK', 'ASK', 'SILENT')
ARMS = ('P', 'I', 'MC')
FORMAT = 'cognitive-action-value-v1'
CHECKPOINT = 'affect-action-value-checkpoint-v1'
GOAL_SCHEMA = 'task-goal4-v1'
HALF_LIFE_MS = 60000


def require(condition, code):
    if not condition:
        raise ValueError(code)


def keys(obj, expected):
    require(isinstance(obj, dict) and set(obj) == set(expected), 'FIELDS')


def number(value, low=-math.inf, high=math.inf):
    require(type(value) in (int, float) and math.isfinite(value) and low <= value <= high, 'NUMBER')
    return value


def integer(value, low=0, high=2**53-1):
    require(type(value) is int and low <= value <= high, 'INTEGER')
    return value


def identifier(value):
    require(isinstance(value, str) and 0 < len(value.encode('utf-8')) <= 256 and '\0' not in value, 'IDENTIFIER')
    return value


def digest(value):
    require(isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value), 'DIGEST')
    return value


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def strict_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, 'DUPLICATE_JSON_KEY')
            result[key] = value
        return result
    def invalid(_):
        raise ValueError('NONFINITE_JSON')
    return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=unique, parse_constant=invalid)


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write('\n')


def goal_values(goal):
    keys(goal, ('id', 'revision', 'values'))
    identifier(goal['id']); integer(goal['revision'])
    v = goal['values']
    require(isinstance(v, list) and len(v) == 4 and type(v[0]) in (int, float) and v[0] in (-1, 1), 'GOAL')
    for value in v[1:]:
        number(value, 0, 1)
    return list(v)


def layout(hidden, bottleneck):
    integer(hidden, 1, 1024); integer(bottleneck, 1, 64)
    rows, offset = [], 0
    for name, shape in (('hidden.weight', [bottleneck, hidden+4]), ('hidden.bias', [bottleneck]),
                        ('out.weight', [7, bottleneck]), ('out.bias', [7])):
        length = math.prod(shape)
        rows.append({'name': name, 'shape': shape, 'offset': offset, 'length': length})
        offset += length
    return rows


class ValueHead(nn.Module):
    def __init__(self, hidden, bottleneck=16):
        super().__init__()
        layout(hidden, bottleneck)
        self.hidden_size, self.bottleneck = hidden, bottleneck
        self.hidden = nn.Linear(hidden+4, bottleneck)
        self.out = nn.Linear(bottleneck, 7)
        self.register_buffer('support', torch.tensor([float(o in SUPPORTED) for o in OPTIONS]))

    def forward(self, hidden, goals):
        return torch.tanh(self.out(torch.tanh(self.hidden(torch.cat((hidden, goals), dim=-1))))) * self.support


class ActionValueNetwork(nn.Module):
    def __init__(self, config, arm, tau_init_ms=30000.0, bottleneck=16):
        super().__init__()
        require(arm in ARMS, 'ARM')
        # Shared tensors are all created before the arm-specific head consumes RNG.
        self.backbone = M.LiveN2(config, tau_init_ms)
        self.arm, self.tau_init_ms, self.bottleneck = arm, tau_init_ms, bottleneck
        self.value = None if arm == 'P' else ValueHead(config['hidden'], bottleneck)

    def chunks(self, batch, chunk_points=256, counts=None, budget=None):
        b = self.backbone
        hidden = b.initial_hidden(batch['y'].shape[0])
        for begin in range(0, batch['y'].shape[1], chunk_points):
            predictions, values = [], []
            for at in range(begin, min(begin+chunk_points, batch['y'].shape[1])):
                if budget:
                    budget()
                for event, count in enumerate(batch['eventCounts'][at]):
                    if not count:
                        continue
                    groups = {name: (batch['groups'][name][:, at, event], batch['present'][name][:, at, event]) for name in b.group_dimensions}
                    hidden, _ = b.event_batch(hidden, groups, batch['eventDt'][:, at, event],
                                              batch['gap'][:, at, event], batch['eventValid'][:, at, event],
                                              **b.batch_write_timing(batch, at, event))
                    if counts is not None:
                        counts['eventExposures'] += count
                        for name in b.group_dimensions:
                            counts['groupExposures'][name] += batch['groupCounts'][name][at][event]
                hidden = b.decay(hidden, batch['pointDt'][:, at])
                predictions.append(b.heads(hidden[-1]))
                if self.value is not None:
                    values.append(self.value(hidden[-1], batch['goals'][:, at]))
                if counts is not None:
                    counts['pointExposures'] += batch['pointCounts'][at]
            yield begin, torch.stack(predictions, 1), (torch.stack(values, 1) if values else None)
            hidden = tuple(h.detach() for h in hidden)


def parameter_pin(model):
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        values = tensor.detach().cpu().reshape(-1).tolist()
        h.update(name.encode()); h.update(str(list(tensor.shape)).encode())
        h.update(struct.pack('<'+'f'*len(values), *values))
    return h.hexdigest()


def save_checkpoint(path, model, seed, updates):
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    with Path(path).open('xb') as f:
        torch.save({'format': CHECKPOINT, 'config': model.backbone.config, 'arm': model.arm,
                    'tauInitMs': model.tau_init_ms, 'bottleneck': model.bottleneck,
                    'seed': seed, 'updates': updates, 'stateDict': state}, f)


def load_checkpoint(path, expected_sha, device='cpu'):
    require(sha256(path) == digest(expected_sha), 'CHECKPOINT_HASH')
    data = torch.load(path, map_location='cpu', weights_only=True)
    keys(data, ('format','config','arm','tauInitMs','bottleneck','seed','updates','stateDict'))
    require(data['format'] == CHECKPOINT, 'CHECKPOINT_FORMAT')
    integer(data['seed'], 0, 2**32-1); integer(data['updates'])
    model = ActionValueNetwork(data['config'], data['arm'], data['tauInitMs'], data['bottleneck'])
    model.load_state_dict(data['stateDict'], strict=True)
    require(all(bool(torch.isfinite(v).all()) for v in model.state_dict().values()), 'CHECKPOINT_NONFINITE')
    if model.value is not None:
        require(model.value.support.tolist() == [float(o in SUPPORTED) for o in OPTIONS], 'VALUE_SUPPORT')
    return model.to(device).eval(), data


def export_checkpoint(directory, path, expected_sha, expected_parameters):
    # All nonlinear export transforms (notably tau) use this persisted CPU selection.
    model, checkpoint = load_checkpoint(path, expected_sha, 'cpu')
    require(parameter_pin(model) == digest(expected_parameters), 'CHECKPOINT_PARAMETERS')
    directory = Path(directory); directory.mkdir(exist_ok=False)
    with torch.no_grad():
        backbone = M.export_native(directory/'backbone', model.backbone)
    value = None
    if model.value is not None:
        destination = directory/'value'; destination.mkdir()
        values = []
        state = dict(model.value.named_parameters())
        for row in layout(model.backbone.hidden, model.bottleneck):
            tensor = state[row['name']]
            require(list(tensor.shape) == row['shape'] and bool(torch.isfinite(tensor).all()), 'VALUE_TENSOR')
            values.extend(tensor.detach().cpu().reshape(-1).tolist())
        raw = struct.pack('<'+'f'*len(values), *values)
        require(all(math.isfinite(v) for v in struct.unpack('<'+'f'*len(values), raw)), 'VALUE_F32')
        weights_sha = hashlib.sha256(raw).hexdigest()
        manifest = {'format': FORMAT, 'hidden': model.backbone.hidden, 'bottleneck': model.bottleneck,
                    'goalSchema': GOAL_SCHEMA, 'target': 'immediate' if model.arm == 'I' else 'monte-carlo',
                    'halfLifeMs': HALF_LIFE_MS, 'targetScale': 1, 'supportedOptions': list(SUPPORTED),
                    'backbone': {'format': backbone['format'], 'manifestSha256': backbone['manifestSha256'],
                                 'weightsSha256': backbone['weightsSha256']}, 'weightsSha256': weights_sha}
        with (destination/'weights.f32').open('xb') as f:
            f.write(raw)
        write_json(destination/'manifest.json', manifest)
        value = {'manifestSha256': sha256(destination/'manifest.json'), 'weightsSha256': weights_sha, 'bytes': len(raw)}
    result = {'format': 'affect-action-value-bundle-v1', 'arm': model.arm, 'seed': checkpoint['seed'],
              'updates': checkpoint['updates'], 'checkpointSha256': expected_sha,
              'selectedParameterSha256': expected_parameters, 'backbone': backbone, 'value': value}
    write_json(directory/'bundle.json', result)
    return {**result, 'bundleSha256': sha256(directory/'bundle.json')}


def load_bundle(directory, expected_sha, dtype=torch.float64):
    directory = Path(directory)
    require(sha256(directory/'bundle.json') == digest(expected_sha), 'BUNDLE_HASH')
    bundle = strict_json(directory/'bundle.json')
    keys(bundle, ('format','arm','seed','updates','checkpointSha256','selectedParameterSha256','backbone','value'))
    require(bundle['format'] == 'affect-action-value-bundle-v1' and bundle['arm'] in ARMS, 'BUNDLE_FORMAT')
    b = bundle['backbone']; p = directory/'backbone'
    require(sha256(p/'manifest.json') == digest(b['manifestSha256']), 'BACKBONE_MANIFEST_HASH')
    bm = strict_json(p/'manifest.json')
    backbone = M.load_native(bm, (p/'weights.f32').read_bytes(), b['weightsSha256'], dtype)
    value = None
    require((bundle['value'] is None) == (bundle['arm'] == 'P'), 'BUNDLE_ARM')
    if bundle['value'] is not None:
        v = bundle['value']; p = directory/'value'
        require(sha256(p/'manifest.json') == digest(v['manifestSha256']), 'VALUE_MANIFEST_HASH')
        vm = strict_json(p/'manifest.json'); raw = (p/'weights.f32').read_bytes()
        keys(vm, ('format','hidden','bottleneck','goalSchema','target','halfLifeMs','targetScale','supportedOptions','backbone','weightsSha256'))
        require(vm['format'] == FORMAT and vm['goalSchema'] == GOAL_SCHEMA and vm['halfLifeMs'] == HALF_LIFE_MS
                and vm['targetScale'] == 1 and vm['supportedOptions'] == list(SUPPORTED)
                and vm['hidden'] == backbone.hidden
                and vm['target'] == ('immediate' if bundle['arm'] == 'I' else 'monte-carlo'), 'VALUE_MANIFEST')
        require(vm['backbone'] == {'format': bm['format'], 'manifestSha256': b['manifestSha256'],
                                  'weightsSha256': b['weightsSha256']}, 'VALUE_BACKBONE')
        require(hashlib.sha256(raw).hexdigest() == digest(vm['weightsSha256']) == v['weightsSha256'], 'VALUE_HASH')
        rows = layout(vm['hidden'], vm['bottleneck'])
        require(len(raw) == 4*sum(row['length'] for row in rows), 'VALUE_LENGTH')
        flat = struct.unpack('<'+'f'*(len(raw)//4), raw)
        require(all(math.isfinite(x) for x in flat), 'VALUE_NONFINITE')
        value = ValueHead(vm['hidden'], vm['bottleneck']).to(dtype=dtype)
        state = dict(value.named_parameters())
        with torch.no_grad():
            for row in rows:
                state[row['name']].copy_(torch.tensor(flat[row['offset']:row['offset']+row['length']], dtype=dtype).reshape(row['shape']))
        value.requires_grad_(False); value.eval()
    return backbone, value, bundle


def forward_records(backbone, value, start_ms, events, points):
    """Read only explicit causal cuts. Labels and future goals are not accepted by this API."""
    session, cut, output = backbone.start(start_ms), 0, []
    with torch.no_grad():
        for point in points:
            keys(point, ('atMs','eventCut','goal'))
            next_cut = integer(point['eventCut'], cut, len(events))
            at = number(point['atMs'], session.at_ms)
            require(next_cut == len(events) or events[next_cut]['arrivalMs'] >= at, 'HIDDEN_PAST_EVENT')
            session, readout, _ = backbone.read(session, at, events[cut:next_cut]); cut = next_cut
            q = None
            if point['goal'] is not None and value is not None:
                g = torch.tensor([goal_values(point['goal'])], dtype=session.hidden[-1].dtype, device=session.hidden[-1].device)
                q = value(session.hidden[-1], g)[0].tolist()
            output.append({'atMs': at, 'hidden': [h[0].tolist() for h in session.hidden],
                           'predictions': readout['probabilities'][0].tolist(), 'utilities': q})
    return output

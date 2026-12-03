"""Candidate-conditioned dual value on canonical n2; no optimizer or Host policy."""
from __future__ import annotations
import hashlib
import importlib.util
import math
from pathlib import Path
import struct
import sys
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('_physiology_value_original', HERE.parent/'affect-action-value-1/model.py')
A = importlib.util.module_from_spec(spec); sys.modules[spec.name] = A; spec.loader.exec_module(A)
M = A.M
FORMAT = 'cognitive-action-value-v2'
CONTINUATION_PROFILE = 'future-goals-20m-v1'
ACT_KINDS = ('READ_MAIL', 'RETAIN_OTHER', 'ENTER_SLEEP')
AVAILABLE_ACT_PROFILE = 'available-act-kind-v1'
CANDIDATE_PROFILES = ('act-kind-v1', 'act-kind-collapsed-v1', AVAILABLE_ACT_PROFILE)
TASK_TARGET = {'kind':'same-goal-monte-carlo','halfLifeMs':60000,'targetScale':1}
PHYSIOLOGY_TARGET = {'kind':'continuous-physiology-v1','halfLifeMs':1200000,'horizonMs':2400000,'targetScale':2}
FATIGUE_TARGET = {**PHYSIOLOGY_TARGET, 'kind':'continuous-physiology-fatigue-v1'}
PHYSIOLOGY_TARGET_KINDS = (PHYSIOLOGY_TARGET['kind'], FATIGUE_TARGET['kind'])


def tensor_layout(hidden, bottleneck, continuation_profile=None):
    A.integer(hidden, 1, 1024); A.integer(bottleneck, 1, 64)
    A.require(continuation_profile in (None,CONTINUATION_PROFILE), 'CONTINUATION_PROFILE')
    outputs = 2 if continuation_profile is None else 3
    rows, offset = [], 0
    for name, shape in (('hidden.weight',[bottleneck,hidden+15]),('hidden.bias',[bottleneck]),
                        ('out.weight',[outputs,bottleneck]),('out.bias',[outputs])):
        length = math.prod(shape)
        rows.append({'name':name,'shape':shape,'offset':offset,'length':length}); offset += length
    return rows


def context_features(goal, candidate, profile, *, candidates=None):
    A.require(profile in CANDIDATE_PROFILES, 'CANDIDATE_PROFILE')
    A.keys(candidate, ('option','act'))
    option, act = candidate['option'], candidate['act']
    A.require(option in A.OPTIONS and (act in ACT_KINDS if option == 'ACT' else act is None), 'CANDIDATE')
    if profile == AVAILABLE_ACT_PROFILE:
        # A full current set is mandatory; never infer it from the candidate being scored.
        A.require(isinstance(candidates,list) and len(candidates) <= 7, 'CANDIDATES')
        captured, seen = [], set()
        for row in candidates:
            A.keys(row, ('option','act')); key, kind = row['option'], row['act']
            A.require(key in A.OPTIONS and key not in seen
                      and (kind in ACT_KINDS if key == 'ACT' else kind is None), 'CANDIDATES')
            seen.add(key); captured.append({'option':key,'act':kind})
        A.require(any(row == candidate for row in captured), 'CANDIDATE_NOT_AVAILABLE')
        act = next((row['act'] for row in captured if row['option'] == 'ACT'),None)
    return ([0.0]*4 if goal is None else A.goal_values(goal))+[float(goal is not None)]+[
        float(o == option) for o in A.OPTIONS]+[float(profile in ('act-kind-v1',AVAILABLE_ACT_PROFILE) and k == act) for k in ACT_KINDS]


class DualValueHead(nn.Module):
    def __init__(self, hidden, bottleneck=16, candidate_profile='act-kind-v1', continuation_profile=None,
                 *, physiology_target_kind=PHYSIOLOGY_TARGET['kind']):
        super().__init__()
        tensor_layout(hidden, bottleneck, continuation_profile); A.require(candidate_profile in CANDIDATE_PROFILES, 'CANDIDATE_PROFILE')
        self.hidden_size, self.bottleneck, self.candidate_profile = hidden, bottleneck, candidate_profile
        self.continuation_profile = continuation_profile
        A.require(physiology_target_kind in PHYSIOLOGY_TARGET_KINDS, 'PHYSIOLOGY_TARGET_KIND')
        self.physiology_target_kind = physiology_target_kind
        self.hidden = nn.Linear(hidden+15, bottleneck); self.out = nn.Linear(bottleneck, 2 if continuation_profile is None else 3)

    def forward(self, hidden, context):
        """context=[goal4,goalKnown,option7,act3]; null goal masks only the task output."""
        A.require(hidden.shape[:-1] == context.shape[:-1] and hidden.shape[-1] == self.hidden_size
                  and context.shape[-1] == 15, 'VALUE_SHAPE')
        if self.candidate_profile == 'act-kind-collapsed-v1':
            context = torch.cat((context[..., :12], torch.zeros_like(context[..., 12:])), dim=-1)
        values = torch.tanh(self.out(torch.tanh(self.hidden(torch.cat((hidden, context), dim=-1)))))
        if self.continuation_profile is not None:
            return torch.stack((values[..., 0]*context[..., 4], values[..., 1], values[..., 2]), dim=-1)
        return torch.stack((values[..., 0]*context[..., 4], values[..., 1]), dim=-1)


class PhysiologyActionValueNetwork(nn.Module):
    def __init__(self, config, bottleneck=16, candidate_profile='act-kind-v1', tau_init_ms=30000.0, continuation_profile=None,
                 *, physiology_target_kind=PHYSIOLOGY_TARGET['kind']):
        super().__init__()
        A.require(config.get('physiologyProfile') == M.PHYSIOLOGY_PROFILE, 'PHYSIOLOGY_BACKBONE')
        self.backbone = M.LiveN2(config, tau_init_ms)
        self.value = DualValueHead(config['hidden'], bottleneck, candidate_profile, continuation_profile,
                                   physiology_target_kind=physiology_target_kind)

    def forward_records(self, start_ms, events, points):
        """Differentiable causal cuts. Targets are not inputs; caller owns loss/batching.

        One point contains only {atMs,eventCut,context}. Returned rows retain the
        autograd graph; this method neither detaches nor steps an optimizer.
        """
        session, cut, rows = self.backbone.start(start_ms), 0, []
        param = next(self.parameters())
        for point in points:
            A.keys(point, ('atMs','eventCut','context'))
            at = A.number(point['atMs'], session.at_ms)
            next_cut = A.integer(point['eventCut'], cut, len(events))
            A.require(next_cut == len(events) or events[next_cut]['arrivalMs'] >= at, 'HIDDEN_PAST_EVENT')
            context = point['context']; A.keys(context, ('goal','candidates'))
            candidates = context['candidates']
            A.require(isinstance(candidates,list) and 0 < len(candidates) <= 7, 'CANDIDATES')
            x = [context_features(context['goal'], c, self.value.candidate_profile, candidates=candidates) for c in candidates]
            A.require(len({c['option'] for c in candidates}) == len(candidates), 'CANDIDATES')
            session, output, _ = self.backbone.read(session, at, events[cut:next_cut]); cut = next_cut
            values = self.value(session.hidden[-1].expand(len(x),-1),
                                torch.tensor(x,dtype=param.dtype,device=param.device))
            rows.append({'atMs':at,'hidden':session.hidden,'readout':output,'values':values})
        return rows


def _options(value, nonempty=False):
    A.require(isinstance(value,list) and len(value) <= 7, 'SUPPORTED_OPTIONS')
    A.require([o for o in A.OPTIONS if o in value] == value and (not nonempty or value), 'SUPPORTED_OPTIONS')


def validate_manifest(manifest):
    A.require(isinstance(manifest,dict), 'VALUE_MANIFEST')
    has_continuation = 'continuationTaskProfile' in manifest
    A.require(not has_continuation or manifest['continuationTaskProfile'] == CONTINUATION_PROFILE, 'CONTINUATION_PROFILE')
    A.keys(manifest, ('format','hidden','bottleneck','goalSchema','candidateProfile','taskTarget',
        'physiologyTarget','supportedTaskOptions','supportedPhysiologyOptions','backbone','weightsSha256')
        + (('continuationTaskProfile','supportedContinuationOptions') if has_continuation else ()))
    A.require(manifest['format'] == FORMAT and manifest['goalSchema'] == A.GOAL_SCHEMA
              and manifest['candidateProfile'] in CANDIDATE_PROFILES, 'VALUE_FORMAT')
    A.require(manifest['taskTarget'] == TASK_TARGET and manifest['physiologyTarget'] in (PHYSIOLOGY_TARGET,FATIGUE_TARGET), 'VALUE_TARGET')
    for target in ('taskTarget', 'physiologyTarget'):
        for key, value in manifest[target].items():
            if key != 'kind': A.number(value)
    tensor_layout(manifest['hidden'],manifest['bottleneck'],manifest.get('continuationTaskProfile'))
    _options(manifest['supportedTaskOptions']); _options(manifest['supportedPhysiologyOptions'],True)
    if has_continuation:_options(manifest['supportedContinuationOptions'],True)
    b = manifest['backbone']; A.keys(b, ('format','physiologyProfile','manifestSha256','weightsSha256'))
    A.require(b['format'] in (M.FORMAT,M.PRIOR_FORMAT) and b['physiologyProfile'] == M.PHYSIOLOGY_PROFILE, 'BACKBONE')
    A.digest(b['manifestSha256']); A.digest(b['weightsSha256']); A.digest(manifest['weightsSha256'])
    return manifest


def native_bytes(head):
    values, state = [], head.state_dict()
    for row in tensor_layout(head.hidden_size,head.bottleneck,head.continuation_profile):
        tensor = state[row['name']]
        A.require(list(tensor.shape) == row['shape'] and bool(torch.isfinite(tensor).all()), 'VALUE_TENSOR')
        values.extend(tensor.detach().cpu().reshape(-1).tolist())
    data = struct.pack('<'+'f'*len(values),*values)
    A.require(all(math.isfinite(x) for x in struct.unpack('<'+'f'*len(values),data)), 'VALUE_F32')
    return data


def export_value(directory, head, backbone, supported_task, supported_physiology, supported_continuation=None):
    A.require((head.continuation_profile is None) == (supported_continuation is None), 'CONTINUATION_SUPPORT')
    directory = Path(directory); directory.mkdir(exist_ok=False)
    data = native_bytes(head)
    manifest = validate_manifest({'format':FORMAT,'hidden':head.hidden_size,'bottleneck':head.bottleneck,
        'goalSchema':A.GOAL_SCHEMA,'candidateProfile':head.candidate_profile,'taskTarget':dict(TASK_TARGET),
        'physiologyTarget':{**PHYSIOLOGY_TARGET,'kind':head.physiology_target_kind},'supportedTaskOptions':list(supported_task),
        'supportedPhysiologyOptions':list(supported_physiology),'backbone':dict(backbone),
        'weightsSha256':hashlib.sha256(data).hexdigest(),
        **({} if head.continuation_profile is None else {'continuationTaskProfile':head.continuation_profile,
            'supportedContinuationOptions':list(supported_continuation)})})
    (directory/'weights.f32').write_bytes(data); A.write_json(directory/'manifest.json',manifest)
    return {'manifestSha256':A.sha256(directory/'manifest.json'),'weightsSha256':manifest['weightsSha256'],'bytes':len(data)}


def load_value(manifest, data, expected_sha256, dtype=torch.float64):
    validate_manifest(manifest)
    A.require(manifest['weightsSha256'] == A.digest(expected_sha256)
              and hashlib.sha256(data).hexdigest() == expected_sha256, 'VALUE_HASH')
    layout = tensor_layout(manifest['hidden'],manifest['bottleneck'],manifest.get('continuationTaskProfile'))
    A.require(len(data) == 4*sum(r['length'] for r in layout), 'VALUE_BYTES')
    flat = struct.unpack('<'+'f'*(len(data)//4),data); A.require(all(math.isfinite(x) for x in flat), 'VALUE_NONFINITE')
    head = DualValueHead(manifest['hidden'],manifest['bottleneck'],manifest['candidateProfile'],manifest.get('continuationTaskProfile'),
                        physiology_target_kind=manifest['physiologyTarget']['kind']).to(dtype=dtype)
    with torch.no_grad():
        for row in layout:
            head.state_dict()[row['name']].copy_(torch.tensor(flat[row['offset']:row['offset']+row['length']],dtype=dtype).reshape(row['shape']))
    return head.eval()


def read_values(head, manifest, hidden_read, context):
    validate_manifest(manifest); A.keys(hidden_read, ('atMs','weightsSha256','topHidden'))
    A.require((head.hidden_size,head.bottleneck,head.candidate_profile,head.continuation_profile,head.physiology_target_kind) ==
              (manifest['hidden'],manifest['bottleneck'],manifest['candidateProfile'],manifest.get('continuationTaskProfile'),manifest['physiologyTarget']['kind']), 'VALUE_MODEL')
    A.number(hidden_read['atMs'],0)
    A.require(hidden_read['weightsSha256'] == manifest['backbone']['weightsSha256'], 'VALUE_BACKBONE')
    hidden = hidden_read['topHidden']; A.require(isinstance(hidden,list) and len(hidden) == head.hidden_size, 'VALUE_HIDDEN')
    for x in hidden: A.number(x)
    A.keys(context, ('goal','candidates'))
    if context['goal'] is not None: A.goal_values(context['goal'])
    rows = context['candidates']; A.require(isinstance(rows,list) and len(rows) <= 7, 'CANDIDATES')
    features = [context_features(context['goal'],row,manifest['candidateProfile'],candidates=rows) for row in rows]
    A.require(len({r['option'] for r in rows}) == len(rows), 'CANDIDATES')
    task,physiology,combined = ({o:0.0 for o in A.OPTIONS} for _ in range(3)); param = next(head.parameters())
    continuation = None if head.continuation_profile is None else {o:0.0 for o in A.OPTIONS}
    for row,x in zip(rows,features,strict=True):
        value = head(torch.tensor([hidden],dtype=param.dtype,device=param.device),
                     torch.tensor([x],dtype=param.dtype,device=param.device))[0]
        A.require(bool(torch.isfinite(value).all()), 'VALUE_NONFINITE')
        option = row['option']
        if context['goal'] is not None and option in manifest['supportedTaskOptions']: task[option] = float(value[0].detach())
        if option in manifest['supportedPhysiologyOptions']: physiology[option] = float(value[1].detach())
        if continuation is not None and option in manifest['supportedContinuationOptions']: continuation[option] = float(value[2].detach())
        pair = task[option]+physiology[option]
        combined[option] = max(-1.0,min(1.0,pair if continuation is None else pair+continuation[option]))
    return {'task':None if context['goal'] is None else task,'physiology':physiology,
            **({} if continuation is None else {'continuation':continuation}),'combined':combined}

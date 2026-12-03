"""Observed returns; no action-name reward and no invented zero-cost future."""
from __future__ import annotations
import importlib.util
import math
from pathlib import Path
import sys

HORIZON_MS, HALF_LIFE_MS, TARGET_SCALE = 2400000, 1200000, 2
PHYSIOLOGY_KIND = 'continuous-physiology-v1'
FATIGUE_KIND = 'continuous-physiology-fatigue-v1'
FATIGUE_WEIGHT = 1


def require(ok, code):
    if not ok: raise ValueError(code)


def number(x, lo=0, hi=math.inf):
    require(type(x) in (int,float) and math.isfinite(x) and lo <= x <= hi, 'PHYSIOLOGY_TARGET_NUMBER')
    return x


def physiology_target(value, *, kind=PHYSIOLOGY_KIND):
    """Hold each original observation interval at its recorded mean for discounting.

    All integrals use milliseconds. Activity includes sleep-time work.
    Only explicit FATIGUE_KIND adds the original owner residual-F integral;
    missing F on a covered interval masks this target, never assumes zero.
    episode_end means the actual frozen scenario end, not a task or sleep boundary.
    Its shorter horizon must be qualified separately, never called full coverage.
    """
    require(kind in (PHYSIOLOGY_KIND,FATIGUE_KIND), 'PHYSIOLOGY_TARGET_KIND')
    with_fatigue = kind == FATIGUE_KIND
    require(isinstance(value,dict) and set(value) == {'asOfMs','throughMs','termination','segments'}, 'PHYSIOLOGY_TARGET_FIELDS')
    start = number(value['asOfMs']); end = number(value['throughMs'],start,start+HORIZON_MS)
    require(value['termination'] in ('horizon','episode_end','censored'), 'PHYSIOLOGY_TARGET_TERMINATION')
    require(value['termination'] != 'horizon' or end-start == HORIZON_MS, 'PHYSIOLOGY_TARGET_HORIZON')
    require(isinstance(value['segments'],list), 'PHYSIOLOGY_TARGET_SEGMENTS')
    at,total,known,refs = start,0.0,True,set(); area,duty = 0.0,0.0; rate = math.log(2)/HALF_LIFE_MS
    fatigue_area = 0.0
    for row in value['segments']:
        fields = {'recordRef','fromMs','toMs','status','awakePressureIntegralMs','activityDutyIntegralMs'}
        if with_fatigue: fields.add('fatigueIntegralMs')
        require(isinstance(row,dict) and set(row) == fields, 'PHYSIOLOGY_TARGET_INTERVAL')
        ref = row['recordRef']; require(isinstance(ref,str) and ref and ref not in refs, 'PHYSIOLOGY_TARGET_REF'); refs.add(ref)
        require(number(row['fromMs'],start,end) == at, 'PHYSIOLOGY_TARGET_COVERAGE')
        stop = number(row['toMs'],at,end); dt = stop-at; require(dt > 0, 'PHYSIOLOGY_TARGET_DURATION')
        require(row['status'] in ('known','unknown','censored'), 'PHYSIOLOGY_TARGET_STATUS')
        if row['status'] == 'known':
            p = number(row['awakePressureIntegralMs'],0,dt); d = number(row['activityDutyIntegralMs'],0,dt)
            discount = math.exp(-rate*(at-start)) * (-math.expm1(-rate*dt))/(rate*dt)
            total += (p+d)*discount/HORIZON_MS/TARGET_SCALE; area += p; duty += d
            if with_fatigue:
                if row['fatigueIntegralMs'] is None: known = False
                else:
                    f = number(row['fatigueIntegralMs'],0,dt); fatigue_area += f
                    total += FATIGUE_WEIGHT*f*discount/HORIZON_MS/TARGET_SCALE
        else:
            require(row['awakePressureIntegralMs'] is None and row['activityDutyIntegralMs'] is None, 'PHYSIOLOGY_TARGET_UNKNOWN')
            if with_fatigue: require(row['fatigueIntegralMs'] is None, 'PHYSIOLOGY_TARGET_UNKNOWN')
            known = False
        at = stop
    require(at == end, 'PHYSIOLOGY_TARGET_COVERAGE'); require(end > start, 'PHYSIOLOGY_TARGET_DURATION')
    status = 'censored' if value['termination'] == 'censored' else 'known' if known else 'unknown'
    require(0 <= total <= 1+1e-12, 'PHYSIOLOGY_TARGET_RANGE')
    return {'status':status,'value':-total if status == 'known' else None,'coverageMs':end-start,
        'fullHorizon':end-start == HORIZON_MS,'termination':value['termination'],
        'knownAwakePressureIntegralMs':area,'knownActivityDutyIntegralMs':duty,
        **({'kind':kind,'fatigueWeight':FATIGUE_WEIGHT,'knownFatigueIntegralMs':fatigue_area} if with_fatigue else {})}


def task_targets(scene):
    """Delegate original same-revision mathematics. A null goal has no task target."""
    path = Path(__file__).resolve().parent.parent/'affect-action-value-1/train.py'
    name = '_physiology_value_original_task_targets'; module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name,path)
        module = importlib.util.module_from_spec(spec); sys.modules[name] = module; spec.loader.exec_module(module)
    result,at = [],0; decisions = scene['decisions']
    while at < len(decisions):
        if decisions[at]['goal'] is None:
            result.append({'I':None,'MC':None}); at += 1; continue
        end = at+1
        while end < len(decisions) and decisions[end]['goal'] is not None: end += 1
        result.extend(module.value_targets({**scene,'decisions':decisions[at:end]})); at = end
    return result


CONTINUATION_PROFILE = 'future-goals-20m-v1'
CONTINUATION_DENOMINATOR = 3


def continuation_task_target(value):
    """Post-capture future-goal completion, separate from current-goal utility/cost.

    A real observed miss is zero, still in the fixed denominator. Missing evidence
    masks the whole head. Record bindings and complete world coverage are checked
    by the caller; neither a planned action nor silence is a terminal observation.
    """
    require(isinstance(value,dict) and set(value)=={'asOfMs','throughMs','coverageStatus','currentGoal','tasks'}, 'CONTINUATION_FIELDS')
    start=number(value['asOfMs']);end=number(value['throughMs'],start,start+HORIZON_MS)
    require(end>start and value['coverageStatus'] in ('known','unknown','censored'), 'CONTINUATION_COVERAGE')
    def identity(goal):
        require(isinstance(goal,dict) and set(goal)=={'id','revision'}, 'CONTINUATION_GOAL')
        require(isinstance(goal['id'],str) and goal['id'] and type(goal['revision']) is int and goal['revision']>=0, 'CONTINUATION_GOAL')
        return goal['id'],goal['revision']
    current=None if value['currentGoal'] is None else identity(value['currentGoal'])
    tasks=value['tasks'];require(isinstance(tasks,list) and len(tasks)<=4, 'CONTINUATION_TASKS')
    refs=set();goals=set();included=[];excluded=[];known=True;total=0.0
    for row in tasks:
        require(isinstance(row,dict) and set(row)=={'goal','releaseRef','releasedAtMs','terminalRef','terminalAtMs','status'}, 'CONTINUATION_TASK_FIELDS')
        key=identity(row['goal']);require(key not in goals,'CONTINUATION_DUPLICATE_GOAL');goals.add(key)
        release=number(row['releasedAtMs'],0,end)
        for field in ('releaseRef','terminalRef'):
            ref=row[field]
            if field=='terminalRef' and ref is None:continue
            require(isinstance(ref,str) and ref and ref not in refs,'CONTINUATION_REF');refs.add(ref)
        require(row['status'] in ('achieved','not-achieved','unknown','censored'),'CONTINUATION_STATUS')
        terminal=row['terminalAtMs']
        require((terminal is None)==(row['terminalRef'] is None),'CONTINUATION_TERMINAL_REF')
        if terminal is not None: number(terminal,release,end)
        if row['status'] in ('achieved','not-achieved'):require(terminal is not None,'CONTINUATION_TERMINAL_MISSING')
        if key==current:
            require(release<=start,'CONTINUATION_CURRENT_RELEASE');excluded.append(dict(row['goal']));continue
        require(release>start,'CONTINUATION_NOT_AFTER_CAPTURE')
        valid=row['status'] in ('achieved','not-achieved')
        if not valid:known=False
        discount=2**(-(terminal-start)/HALF_LIFE_MS) if terminal is not None else None
        contribution=(discount*int(row['status']=='achieved')/CONTINUATION_DENOMINATOR) if valid else None
        if contribution is not None:total+=contribution
        included.append({**row,'discount':discount,'contribution':contribution})
    require(len(included)<=CONTINUATION_DENOMINATOR,'CONTINUATION_TASK_LIMIT')
    full=end-start==HORIZON_MS
    status=('censored' if value['coverageStatus']=='censored' or not full else
            'known' if value['coverageStatus']=='known' and known and len(included)==CONTINUATION_DENOMINATOR else 'unknown')
    require(0<=total<=1,'CONTINUATION_RANGE')
    return {'profile':CONTINUATION_PROFILE,'status':status,'value':total if status=='known' else None,
            'coverageMs':end-start,'fullHorizon':full,'denominator':CONTINUATION_DENOMINATOR,
            'includedTasks':len(included),'excludedCurrentTasks':excluded,'evidence':included}

import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdtempSync, mkdirSync, readFileSync, realpathSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { isAbsolute, join, relative, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { mapAffectOutputTarget } from '../src/affect-output-dynamics.ts';

const root = realpathSync(fileURLToPath(new URL('../', import.meta.url)));
const experiment = join(root, 'research/affect-dynamics-20261105/experiment.py');
const python = process.env.AFFECT_DYNAMICS_PYTHON ?? 'python';
const bridge = String.raw`
import contextlib, copy, hashlib, importlib.util, io, json, pathlib, random, sys, time
request = json.loads(sys.stdin.buffer.read().decode("utf-8"))
directory = pathlib.Path(sys.argv[1]).parent
sys.path.insert(0, str(directory))
import data
operation = request["operation"]
if operation == "data":
    train, dev = data.dataset("train"), data.dataset("dev")
    repeat = data.dataset("train")
    pairs = data.history_rows()
    denied = False
    try: data.dataset("sealed")
    except ValueError: denied = True
    rows = train + dev
    means = [v for row in rows for y in row["targets"] for v in y]
    observations = [e for row in rows for e in row["events"]]
    result = {"trainRows": len(train), "devRows": len(dev), "events": sorted(set(len(row["events"]) for row in rows)),
        "familiesDisjoint": not ({r["family"] for r in train} & {r["family"] for r in dev}),
        "repeatIdentical": train == repeat, "sealedRefused": denied,
        "boundedTargets": min(means) >= 0 and max(means) <= 1,
        "maskedValuesZero": all(v == 0 for e in observations for v, known in zip(e["values"], e["mask"]) if not known),
        "binaryObservations": sorted(set(e["values"][i] for e in observations for i in data.BINARY if e["mask"][i])),
        "fractionalBinaryTargets": all(0 < y[i] < 1 for row in rows for y in row["targets"] for i in data.BINARY),
        "historyInputsEqual": all(pairs[i]["events"][-1] == pairs[i+1]["events"][-1] for i in range(0, len(pairs), 2)),
        "historyTargetGaps": [pairs[i+1]["targets"][-1][1] - pairs[i]["targets"][-1][1] for i in range(0, len(pairs), 2)],
        "target": data.target((.2,.4,.6,.8), (.9,.1,.7), (10,100,50,20)),
        "advanced": data.advance((.2,.4,.6,.8), (.9,.1,.7), (10,100,50,20), 15),
        "endpointTargets": [row["targets"][-1][:2] for row in data.endpoint_rows()[:2]],
        "bodySwitches": sum(row["events"][i]["mask"][:2] != row["events"][i-1]["mask"][:2]
                            for row in rows for i in range(1,len(row["events"]))) }
elif operation == "mapping":
    result = [data.raw7(v["prediction"], v["mask"]) for v in request["cases"]]
else:
    import experiment as e
    import torch
    e.configure("cpu", 123)
    temp = pathlib.Path(request["directory"])
    initial = e.snapshot(e.LeakyGRU(8))
    if operation == "aggregation":
        rows = data.dataset("dev")
        packed = e.pack(rows, torch.device("cpu"))
        packed["y"] = torch.zeros((24,96,16), dtype=torch.float64)
        packed["qy"] = torch.zeros((24,3,3,16), dtype=torch.float64)
        packed["dt"].fill_(1000.)
        pair_counts = []
        for offset in (0,32,64):
            event_pairs = sum(row["events"][i-1]["mask"] == row["events"][i]["mask"]
                              for row in rows for i in range(offset+1,offset+32))
            pair_counts.append(event_pairs + 3*len(rows))
        scores = {}
        for name, amplitudes in (("A",(.1,.1,.1)),("B",(0.,0.,(.024)**.5))):
            prediction = torch.zeros_like(packed["y"])
            quiet = torch.zeros_like(packed["qy"])
            for block, amplitude in enumerate(amplitudes):
                prediction[:,block*32+1:(block+1)*32:2] = amplitude
                # Event differences have magnitude a; quiet differences a,a,3a,
                # so the 1/14/45s time-scaled square is a^2 for every admitted pair.
                quiet[:,block,1] = amplitude
                quiet[:,block,2] = 4*amplitude
            scores[name] = e.objective_metrics(prediction,quiet,packed)["delta"]
        result = {"pairCounts":pair_counts,"scalarCounts":[16*n for n in pair_counts],
                  "scores":scores,"cudaInitialized":torch.cuda.is_initialized()}
    elif operation == "numerics":
        fixture = temp / "synthetic-model"
        manifest = e.export_model(fixture, e.LeakyGRU(8), initial)
        old, _ = e.load_model(fixture, manifest["weightsSha256"])
        loaded_frozen = all(not p.requires_grad for p in old.parameters())
        old.requires_grad_(True)
        x = torch.zeros((2,48)); h = torch.full((2,8), .75); dt = torch.tensor([5000.,12000.])
        old_y, _ = old.step(x,h,dt,event=False)
        old_y.square().mean().backward()
        restored = e.training_start(initial, "B")
        new_y, _ = restored.step(x,h,dt,event=False)
        new_y.square().mean().backward()
        rows = [data.trajectory(1000,0,8)]
        packed = e.pack(rows, torch.device("cpu"))
        altered = copy.deepcopy(rows)
        altered[0]["targets"] = [[.99]*16 for _ in rows[0]["targets"]]
        altered[0]["quietTargets"] = [[[.99]*16]*3]
        other = e.pack(altered, torch.device("cpu"))
        p, q = e.rollout(restored,"B",packed)
        p2, q2 = e.rollout(restored,"B",other)
        future = copy.deepcopy(rows)
        future[0]["events"][-1]["values"][8] = 1 - future[0]["events"][-1]["values"][8]
        pf, _ = e.rollout(restored,"B",e.pack(future,torch.device("cpu")))
        y = torch.stack((torch.zeros(16),torch.ones(16))).unsqueeze(0)
        qy = torch.ones((1,3,16)); masks = torch.ones((1,2,16), dtype=torch.bool)
        zero = e.losses(torch.zeros_like(y),torch.zeros_like(qy),y,qy,torch.tensor([[0.,1000.]]),masks)
        long = e.losses(torch.zeros_like(y),torch.zeros_like(qy),y,qy,torch.tensor([[0.,60000.]]),masks)
        perfect = e.losses(y,qy,y,qy,torch.tensor([[0.,1000.]]),masks)
        result = {"loadedFrozen": loaded_frozen, "naiveTauGradientMissing": old.log_tau_offset.grad is None,
            "recoveredTauGradientMax": float(restored.log_tau_offset.grad.abs().max()),
            "importedTauCleared": restored.imported_tau_ms.numel() == 0,
            "initialMaxError": float((old_y-new_y).abs().max()), "labelChangesLeaveInputsEqual": torch.equal(packed["x"],other["x"]),
            "labelChangesLeavePredictionsEqual": torch.equal(p,p2) and torch.equal(q,q2),
            "labelsChangeLoss": e.objective_metrics(p,q,packed)["level"] != e.objective_metrics(p2,q2,other)["level"],
            "futureCannotChangePast": torch.equal(p[:,:-1],pf[:,:-1]),
            "zeroLevel": float(zero["level"]), "zeroDelta": float(zero["delta"]), "longDelta": float(long["delta"]),
            "perfectLosses": {k:float(v) for k,v in perfect.items()}, "cudaInitialized": torch.cuda.is_initialized()}
    elif operation == "train":
        run = temp / "miniature"; run.mkdir()
        frozen = {"epochs":1,"selectionEpochs":[1],"batchSize":2,"lr":.001,"deltaWeight":.25,"updatesPerArm":1}
        train = e.pack([data.trajectory(1000,0,32),data.trajectory(1001,1,32)], torch.device("cpu"))
        rows = [data.trajectory(1024,0,32),data.trajectory(1025,3,32)]
        dev = e.pack(rows, torch.device("cpu"))
        records, models = {}, {}
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            for arm in e.ARMS:
                records[arm], models[arm] = e.train_arm(run,frozen,torch.device("cpu"),arm,initial,train,dev,time.monotonic()+60)
        (run / "miniature.stdout.log").write_text(log.getvalue(),encoding="utf-8")
        parity = {}
        for arm in e.ARMS:
            reloaded,_ = e.load_model(run/arm, records[arm]["weightsSha256"])
            parity[arm] = max(float((a-b).abs().max()) for a,b in zip(e.rollout(models[arm],arm,dev),e.rollout(reloaded,arm,dev)))
        metrics = e.evaluate_all(run,models,rows,train["y"].mean((0,1)))
        response = data.response_rows(); rp = e.pack(response,torch.device("cpu"))
        lp,_ = e.cheap_control("lowpass-60s", (rp["y"],rp["qy"]), rp, train["y"].mean((0,1)))
        oracle_response = e.response_metrics(rp["y"],response)
        slow_response = e.response_metrics(lp,response)
        frozen_plan = e.plan("cpu", {name:"SYNTHETIC_UNUSED" for name in e.ORIGINAL})
        result = {"arms":records,"reloadMaxErrors":parity,"decision":e.acceptance(metrics),
            "frozenUpdates":frozen_plan["totalUpdates"],"frozenEpochs":frozen_plan["epochs"],
            "oracleObjective":metrics["oracle"]["objective"], "zeroResponse":metrics["zero"]["response"],
            "slowResponse":slow_response,"oracleResponse":oracle_response,
            "strata":list(metrics["B"]["raw7"]["adjacent"]),
            "quietTransitions":metrics["B"]["quietBranchRaw7"]["adjacent"]["same-mask"]["transitions"],
            "oracleRaw7Mse":metrics["oracle"]["raw7"]["mse"],"cudaInitialized":torch.cuda.is_initialized()}
    else: raise ValueError("UNKNOWN_TEST_OPERATION")
print(json.dumps(result,allow_nan=False))
`;

function fixture(t: TestContext) {
  const parent = realpathSync(tmpdir()), location = relative(root, parent);
  assert(location === '..' || location.startsWith('..' + sep) || isAbsolute(location));
  assert(!parent.split(/[/\\]/u).some(part => /^onedrive(?:\s|$)/iu.test(part)));
  const directory = mkdtempSync(join(parent, 'aff-dyn-mechanism-'));
  const temp = join(directory, 'temp'); mkdirSync(temp);
  writeFileSync(join(directory, 'INDEX.json'), JSON.stringify({ scope: 'DEVELOPER_H8_SYNTHETIC_NO_ORIGINAL_MODEL_NO_GPU' }));
  t.diagnostic('RETAINED_SYNTHETIC_TEST_DIRECTORY: ' + directory);
  return (operation: string, extra: Record<string, unknown> = {}): any => {
    const result = spawnSync(python, ['-I', '-B', '-c', bridge, experiment], {
      input: JSON.stringify({ operation, directory, ...extra }), encoding: 'utf8', windowsHide: true,
      env: { ...process.env, TEMP: temp, TMP: temp, TMPDIR: temp, CUDA_VISIBLE_DEVICES: '-1' },
      timeout: 60_000, maxBuffer: 8 * 1024 * 1024,
    });
    writeFileSync(join(directory, operation + '.stdout.log'), result.stdout ?? '');
    writeFileSync(join(directory, operation + '.stderr.log'), result.stderr ?? '');
    assert.equal(result.error, undefined); assert.equal(result.status, 0, result.stderr);
    return JSON.parse(result.stdout);
  };
}

test('new analytical labels are distinct from stochastic observations and family disjoint', t => {
  const r = fixture(t)('data');
  assert.equal(r.trainRows, 96); assert.equal(r.devRows, 24); assert.deepEqual(r.events, [96]);
  for (const key of ['familiesDisjoint', 'repeatIdentical', 'sealedRefused', 'boundedTargets', 'maskedValuesZero',
    'fractionalBinaryTargets', 'historyInputsEqual']) assert.equal(r[key], true, key);
  assert.deepEqual(r.binaryObservations, [0, 1]); assert(r.bodySwitches > 0);
  assert(r.historyTargetGaps.every((gap: number) => gap > 0.5));
  const state = [0.2, 0.4, 0.6, 0.8], drive = [0.9, 0.9, 0.1, 0.7], tau = [10, 100, 50, 20];
  const advanced = state.map((x, i) => drive[i]! + (x - drive[i]!) * Math.exp(-15 / tau[i]!));
  advanced.forEach((x, i) => assert(Math.abs(r.advanced[i] - x) < 1e-14));
  assert.equal(r.target[0], r.advanced[0]); assert.equal(r.target[1], r.advanced[1]);
  assert.equal(r.target[5], r.advanced[2]); assert(Math.abs(r.target[12] - (.1 + .8 * advanced[3]!)) < 1e-14);
  assert.deepEqual(r.endpointTargets, [[0, 0], [1, 1]]);
});

test('raw7 translation matches the pinned native v2 source for all Body mask combinations', t => {
  const source = readFileSync(join(root, 'src/affect-output-dynamics.ts'), 'utf8').replaceAll('\r\n', '\n');
  assert.equal(createHash('sha256').update(source).digest('hex'), '2d4f84edac23d5d4eb43db82d0c20c5e4a8825cdb5fd123c20f69f8040986e18');
  const cases = Array.from({ length: 24 }, (_, j) => ({
    prediction: Array.from({ length: 16 }, (_, i) => ((i * 31 + j * 17) % 101) / 100),
    mask: Array.from({ length: 16 }, (_, i) => i === 0 ? (j & 1) !== 0 : i === 1 ? (j & 2) !== 0 : j % 3 !== 0),
  }));
  const actual = fixture(t)('mapping', { cases }) as number[][];
  cases.forEach((item, index) => {
    const raw = item.prediction.map((v, i) => i === 5 || i === 11 ? 2 * v - 1 : v);
    const target = mapAffectOutputTarget(raw, item.mask);
    const expected = [...Object.values(target.modulation), ...Object.values(target.motives)];
    expected.forEach((v, i) => assert(Math.abs(actual[index]![i]! - v) < 1e-14));
  });
});

test('actual H8 autograd exposes frozen import tau, restores it, and prevents label leakage', t => {
  const r = fixture(t)('numerics');
  for (const key of ['loadedFrozen', 'naiveTauGradientMissing', 'importedTauCleared', 'labelChangesLeaveInputsEqual',
    'labelChangesLeavePredictionsEqual', 'labelsChangeLoss', 'futureCannotChangePast']) assert.equal(r[key], true, key);
  assert(r.recoveredTauGradientMax > 0); assert(r.initialMaxError <= 2e-6);
  assert.equal(r.cudaInitialized, false);
  assert.equal(r.zeroLevel, .625); assert.equal(r.zeroDelta, .25); assert.equal(r.longDelta, .015625);
  assert.deepEqual(r.perfectLosses, { level: 0, event: 0, quiet: 0, delta: 0 });
});

test('multi-block delta metric weights every scalar pair rather than each block', t => {
  const r = fixture(t)('aggregation');
  assert.deepEqual(r.pairCounts, [762, 738, 768]);
  assert.deepEqual(r.scalarCounts, [12192, 11808, 12288]);
  const expectedA = .01, expectedB = .024 * 768 / (762 + 738 + 768);
  // The frozen .8 gate must reject B; averaging its three block means gives .008 and accepts it.
  assert(.024 / 3 <= .8 * expectedA);
  assert(expectedB > .8 * expectedA);
  assert(Math.abs(r.scores.A - expectedA) < 1e-12);
  assert(Math.abs(r.scores.B - expectedB) < 1e-12);
  assert(r.scores.B > .8 * r.scores.A);
  assert.equal(r.cudaInitialized, false);
});

test('three miniature actual optimizer updates preserve arm scopes, exports and sluggish controls', t => {
  const r = fixture(t)('train');
  for (const arm of ['A', 'B', 'C']) {
    const record = r.arms[arm];
    assert.equal(record.parameterCount, 1544); assert.equal(record.trainableParameterCount, arm === 'C' ? 144 : 1544);
    assert.equal(record.updatesCompleted, 1); assert.equal(record.selectedEpoch, 1); assert.equal(record.selectedUpdates, 1);
    assert.equal(r.reloadMaxErrors[arm], 0);
    for (const [name, value] of Object.entries(record.delta) as [string, { changedElements: number }][]) {
      const changed = arm !== 'C' || name === 'weight_out' || name === 'bias_out';
      assert.equal(value.changedElements > 0, changed, arm + '/' + name);
    }
    assert.equal(record.gradients.log_tau_offset.trainable, arm !== 'C');
    assert.equal(record.gradients.log_tau_offset.nonzero, arm !== 'C');
    assert.equal(record.initialWeightsSha256, r.arms.A.initialWeightsSha256);
  }
  assert.equal(r.cudaInitialized, false); assert.equal(r.oracleObjective.level, 0);
  // Arbitrary FP32 values can leave cancellation residue in (p_b-p_a)-(y_b-y_a).
  assert(r.oracleObjective.delta < 1e-14);
  assert(r.zeroResponse.every((v: { amplitudeRatio: number }) => v.amplitudeRatio === 0));
  assert(r.oracleResponse.every((v: { t50Seconds: number }) => v.t50Seconds === 0));
  assert(r.slowResponse.every((v: { t50Seconds: number | null }) => v.t50Seconds === null || v.t50Seconds > 5));
  assert.deepEqual(r.strata, ['all', 'same-mask', 'body-mask-switch', 'other-mask-switch']);
  assert.equal(r.quietTransitions, 6); assert.equal(r.oracleRaw7Mse, 0);
  assert.equal(r.frozenUpdates, 648); assert.equal(r.frozenEpochs, 12);
  assert.equal(r.decision.formalSealed, 'NOT_RUN');
});

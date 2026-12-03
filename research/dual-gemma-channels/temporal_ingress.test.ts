import assert from 'node:assert/strict';
import { encodeThalamus } from '../../src/thalamus-bus.ts';
import { createTemporalIngress } from './temporal_ingress.ts';
import { test } from 'node:test';
const edge = {iface:'edge-perception/0.5',kind:'affect_features',body_id:'body',session:'scene',seq:5,
              t_start:10,t_end:12,clock:'cam',sourceRef:{body_id:'body',session:'scene',seq:4},
              groups:{B12:{sourceVersion:'sensor',values:Array(12).fill(2),mask:Array.from({length:12},(_,i)=>i===0),
                           measurement:{sourceEpoch:'boot',sampleSeq:8}}}};
const options = {session:'scene',body:'body',featureClock:'cam',coreClock:'core-boot',busDomain:1n,busAdapters:{body:1},nowMs:()=>100,maxTransitMs:5};
const frame = {channel:'body',status:'fresh',clock_domain:1n,seq:5n,turn:3n,revision:1n,adapter:1,
               edge_elapsed_ms:2,values:new Float32Array(6).fill(.25)} as const;

test('Core normalizes raw Edge values and preserves absent groups and age uncertainty', () => {
  const input = createTemporalIngress(options);
  const normal = input.edge(edge, 12, 50)!;
  assert.deepEqual(normal.groups.map(g=>g.name), ['B12']);
  assert.deepEqual(normal.groups[0]!.values, [2,...Array(11).fill(0)]);
  assert.equal(normal.visibleNs,'100000000');
  assert.equal(normal.expiresNs,'138000000');
  assert.equal(input.edge(edge,null,50), null);
  assert.equal(input.edge(edge,50,50), null);
  assert.throws(()=>input.edge({...edge,session:'other'},0,50));
  const mixed = input.edge({...edge, groups:{...edge.groups, E64:{values:Array(64).fill(4),mask:Array(64).fill(true),sourceVersion:'measured'}}},12,50)!;
  assert.equal(mixed.event,normal.event);
  assert.notEqual(mixed.sourceSha256,normal.sourceSha256);
});
test('THL1 consumes only a fresh registered packet once with a bounded same-clock age', () => {
  const input=createTemporalIngress(options);
  const raw=encodeThalamus(frame);
  const normal=input.thalamus(raw,50)!;
  assert.equal(normal.source,'THL1/body');
  assert.equal(normal.expiresNs,'143000000');
  assert.equal(input.thalamus(raw,50),null);
  assert.equal(input.thalamus(encodeThalamus({...frame,seq:6n,status:'stale'}),50),null);
  assert.throws(()=>input.thalamus(encodeThalamus({...frame,clock_domain:2n,seq:7n}),50));
  const {maxTransitMs: _bound, ...withoutBound} = options;
  assert.equal(createTemporalIngress(withoutBound).thalamus(raw,50),null);
  const older=encodeThalamus({...frame,edge_elapsed_ms:60});
  assert.equal(createTemporalIngress(options).thalamus(older,50),null);
});

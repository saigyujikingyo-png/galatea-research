# Synthetic training artifact version contract

[training-artifact-version.ts](../src/training-artifact-version.ts) adds a bounded,
read-only G5 contract for a complete version unit: **frozen base digest + plastic
snapshot digest + current adapter digest**, with a separately pinned layout.
It implements declaration comparisons and revocation propagation, not a second
registry, journal, trainer, activation controller or scheduler.

This slice follows the plastic-layer proposal,
attention/Mamba candidate scope
and parallel synthetic-work request.
These are design inputs, not verified model/export or production receipts.
Both central roles now use `nvidia/Gemma-4-26B-A4B-NVFP4`. New complete-version
digests use the Gemma model ID. The caller still pins the base weights and the
plastic layout separately. The first-round frozen revision is
`a19cfe00be84568a6867111c9a68c9c44fdcffe6`. [Current central model decision](ADR-0003-callosal-model-selection.md)

For an archived Nemotron record, `historicalNemotronVersionDigest` reproduces
its original digest. The legacy native O3 recipe retains its registered
Nemotron model and 272-module coverage. The proposed Attention/Mamba BF16
layout belongs to that earlier model.

## Existing protection and this addition

Activation admission already compares Store
scope/runtime/source state and selected journal attempt, parent, reload and
evaluation declarations. TrainingJournal already owns
its event format and append/recovery semantics. Neither exposes a separately
bound base/layout/plastic snapshot/adapter version or an absorbed-adapter closure.
No existing Store, admission, journal, schema, package, workflow or host API is
modified by this addition.

The new contract has three content-addressed descriptors:

| Object | Digest commits to |
|---|---|
| Plastic snapshot | Domain/version, base, layout, weights digest, parent snapshot, absorbed adapter |
| Adapter snapshot | Domain/version, base, layout, weights digest, training snapshot, continued parent adapter |
| Complete version | Domain/version, official model ID, base, layout, plastic snapshot, nullable current adapter |

The exported `plasticSnapshotDigest`, `trainingAdapterSnapshotDigest` and
`trainingArtifactVersionDigest` hash fixed-order UTF-8 JSON tuples with SHA-256.
Their domain tags are permanently `synthetic-*`. Component digests identify
metadata **including** a weight digest; they are not raw weight-file digests.
Changing ancestry changes the component identity. Layout and base digests are
opaque caller-frozen identities, not locally verified official checkpoint hashes.
No files, tensors, parameter updates or evaluation metrics are inspected.

Every digest must be lowercase 64-character hexadecimal. `adapterDigest: null`
means explicitly no attached adapter; omission/undefined is invalid, not absence.
Each request requires `executionMode: SYNTHETIC_FIXTURE`, the pinned official
model ID, base/layout and an independently frozen `initialSnapshotDigest`.
The expected baseline/root must not be manufactured from the candidate under
review. Typed inputs are internal comparison data, not authenticated capabilities
or a general untrusted JSON endpoint.

## Pure inspection and dependency rules

`inspectTrainingArtifactVersion(request)` takes `operation: ACTIVATE | ROLLBACK`,
`target`, `current`, snapshot/adapter declarations and explicit component
revocations. Public object inputs first pass through the existing bounded
`copyJson` data-only copier before field reads or array methods. Accessors,
Proxies, methods/toJSON hooks, custom array properties and non-data prototypes
are rejected without invoking caller code. Its 262144-byte, 16384-node and
32-level aggregate limits apply in addition to the component limits. Arrays
are bounded to 128 snapshots, 128 adapters and 256 revocations. The graph is one
supplied base/layout family; duplicates,
malformed identities, unsupported baselines and known cross-bindings reject.

- Every snapshot/adapter descriptor must reproduce its claimed digest and match
  the frozen base/layout. A paired adapter must name the exact target snapshot.
- Only the independently pinned initial snapshot may have no parent/absorbed
  adapter. Each later snapshot requires both a parent snapshot and an absorbed
  adapter trained on that parent. This profile describes single-adapter
  absorption; arbitrary tensor editing and multi-parent merges are unsupported.
- Continued adapters require a parent adapter on the same snapshot. Rebinding
  an old adapter onto a changed snapshot is rejected, not treated as continued
  training. Reset after absorption uses explicit `adapterDigest: null`; later
  learning has a new adapter linked to the new snapshot.
- Missing components anywhere in the supplied closure leave `UNCONFIRMED /
  LINEAGE_INCOMPLETE`. Cycles and contradictory known links reject. A changed
  declaration cannot preserve its old digest or rename itself as the initial
  snapshot to erase ancestry.
- Revocations identify BASE, LAYOUT, SNAPSHOT or ADAPTER descriptor identities.
  Propagation follows dependency edges, including continued adapters and
  absorption, so unloading the adapter does not clean a snapshot that absorbed
  it. `revokedClosure` is a deterministic derived list, with no stored state.
  A known revoked target rejects even if another declaration is missing.
- `revocations: null` is unknown, not an empty revocation set. An explicit `[]`
  is only a caller declaration. Existing owners must bind source/permission
  withdrawals to the real affected components and supply complete current data.
  The function cannot discover outside descendants or authenticate a purported
  clean lineage, actual weight bytes, provenance or completeness.
- Rollback requires a declared current version and a target snapshot/adapter
  in its ancestor closure. A valid sibling is not a rollback ancestor. A
  contaminated ancestor is rejected. An unaffected earlier ancestor can remain
  reviewable while the current version is contaminated. Dropping only a revoked
  attached adapter is inspectable if its snapshot remains unaffected. Repeating
  the same version returns `NO_VERSION_CHANGE`.

`current: null` cannot establish an empty active pointer and leaves rollback
unconfirmed. No result compares an authoritative active pointer atomically,
changes a Store target, unregisters descendants, unloads a model, retries an
attempt or forgets learned data. Revocation metadata is not weight unlearning.
Recovery from contamination still needs a verified clean ancestor and new
training/evaluation under current permission.

Every report has `assurance: NOT_AUTHENTICATED`, `weights: NOT_VERIFIED` and
`activation: NOT_PERFORMED`. The strongest result is `REVIEWABLE_DECLARATIONS`
with `admission: UNCONFIRMED`. Hash agreement and synthetic PASS never prove a
valid, effective, safe or actually loaded weight update. Results and derived
lists are immutable; repeated inspection has no consumption or activation effect.

## Opt-in composition with existing admission

`inspectVersionedTrainingActivationAdmission(store, journal, admissionRequest,
versionRequest)` is an additional explicit entrypoint. It first copies both
inputs together into one bounded data-only envelope. The new comparison and
unchanged legacy inspector consume that detached request, so no accessor can
substitute another artifact between the two checks. The candidate manifest's
`sha256` must equal the complete version-unit digest. The same digest must
consequently appear in the
legacy ARTIFACT/reload/selected evaluation declarations. A raw adapter hash
cannot stand in for a complete version manifest.

A known legacy rejection is retained. A known version contradiction also rejects
when legacy evidence is unknown. Otherwise legacy UNKNOWN/unconfirmed results
remain unconfirmed, and unknown version evidence cannot be upgraded by legacy
PASS. Agreement returns the legacy report, whose admission is still unconfirmed.
This entrypoint accepts ACTIVATE inspection only: rollback planning is not a
bypass around the legacy ever-activated or UNKNOWN history checks.

Existing callers and artifact meanings remain unchanged. No old journal event
or artifact is rewritten or reinterpreted. In particular INTENT `modelDigest`
remains its existing generic declaration; it is not silently repurposed as a
base/snapshot link. New synthetic version users must explicitly choose and
record the complete manifest identity. A journal parent attempt is still not an
authenticated plastic ancestry link. Actual activation can still bypass these
inspectors via existing APIs; this slice does not claim production enforcement.

## Next owner integration and acceptance boundaries

The existing owning registry/journal must eventually bind these exact descriptors
to verified weight bytes, source closure, runner/evaluator receipts, permission
and deletion generations, and the actual current version. Activation/rollback
must recheck this binding at the owning commit boundary, with fencing,
idempotency, durable history and explicit unresolved UNKNOWN handling. A cached
inspection report is never an activation capability. No new ledger is proposed.

The remote `TrainAdapter` bridge remains unimplemented:

- `prepare`: freeze run/attempt, dataset/split/tokenizer/config, full input version,
  expected output kind and owner-approved resource/request identities.
- `run`: persist intent before submission; bind actual trainer/job identity and
  observations. A lost submission/ACK stays UNKNOWN until owner reconciliation;
  a new chat or adapter invocation cannot replay it.
- `cancel`: distinguish requested cancellation from observed physical settlement;
  rejected promises or exited helper processes do not prove GPU/model release.
- `checkpoint`: bind exact version ancestry, weights, optimizer, RNG and data
  position plus completed effects; continuation is a new explicitly bound
  attempt, not reconstruction from file existence.

Only the original experimenter operates the Spark trainer/devices. This slice
contains no SSH, owner configuration, remote command, real corpus, model/service
start or training. ModelOpt custom mixed-layout/QAT export compatibility is
`NOT_VERIFIED`; research must use official primary sources and the applicable
NVIDIA skill before any capability claim. No export behavior is inferred here.

Synthetic contract tests need no real model or parameter update. Weight validity
and absorption fidelity **need a real model**; learning/retention claims **need
learning or weight updates**; target loading, throughput and resource acceptance
**need native Spark evidence**. Typecheck and these tests grant none of those.

[Targeted tests](../test/training-artifact-version.test.ts) cover two synthetic
absorption generations, identity substitutions, wrong parent/snapshot binding,
metadata tampering, propagated revocation, clean/contaminated rollback, missing
lineage, unknown inputs, non-executed accessor/Proxy/array-method counterexamples,
and unchanged legacy failure/UNKNOWN behavior using RAM
Stores and new temporary journals. Nonauthor review and publication remain
separate Root-owned steps.

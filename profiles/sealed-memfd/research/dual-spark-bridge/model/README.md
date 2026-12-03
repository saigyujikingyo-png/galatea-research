# Dual-Spark Gemma model adapter

Add the parent of `model/` and the parent of `galatea_duplex/` to PYTHONPATH. On both workers also expose the registered science-r01 device directory and the signed kit/channels directory. The original image digest is `sha256:4ceb6c60eed291c1d179c35674bd8ece7acfd4f9abe8b9be83a6a4dcc3c70ea2`. The normal engine profile is eager Gemma4 multimodal TP1, revision `a19cfe00be84568a6867111c9a68c9c44fdcffe6`, NVFP4 experts, BF16 activations/KV, a single uncached full prefill, 1024-token limit, one generated token. The operator pins the image, model files and effective engine settings. Set worker_extension_cls to `model.worker.DuplexWorker` on both independently loaded engines. Run `await call_worker(engine,"attach",{})` once per worker and detach after quiescence.

## Event index and wire format

Import `Binding, encode_packet, decode_packet` from `model.payload`. The input book supplies the actual source, event version, epoch, distinct donor request nonce and receiver-coordinate span. A indexes a trusted registration separately from the received bytes. The payload has a four-byte big-endian manifest length, canonical sorted ASCII JSON, then contiguous little-endian BF16 segments. The descriptor is bounded at 32768 bytes and the entire body is bounded by the bridge MAX_BODY. Positions for the complete half-open interval are implicit and contiguous.

| Layout | Depth order | Segment order and shape per depth |
| --- | --- | --- |
| raw5 | 6, 12, 18, 24, 30 | raw shared pre-norm projection [tokens, 1024] |
| event30 | 1 to 30 | Post-RoPE K then post-norm V, each [tokens, 2, 512] at global layers and [tokens, 8, 256] at sliding layers |

`encode_packet(Binding(ref, donor_nonce, layout, start, end), ordered_segments)` accepts (depth, field, tensor) triples and returns the Root EventPacket. `decode_packet(binding, packet.payload, independent_sha256)` verifies the entire packet, ref, layout, coordinates and each canonical segment/offset/length/hash. The resulting CPU tensors have independent backing storage.

## Independent engine calls

1. B uses `model.engine.capture_event(engine_B,binding,ids_B,prompt_B,client_uid_B)`. Supply the registered expanded IDs, normal multimodal prompt, original source image and cache_salt matching binding.donor_nonce. The caller sets a fresh multimodal UUID for each uncached request. The event index associates the immutable packet with its authorized SourceRevision dependencies and optional expires_ns using the Root envelope fields. Do not derive the expected A registration from received bytes.
2. For a synchronous Root peer, create `port = EnginePort(engine_A, running_engine_loop)` and use `model.worker.RPCReceiver(port.rpc)`. Call it from an owner thread outside the engine loop. Register the trusted book separately with `port.rpc("register", {"binding": asdict(binding), "sha256": expected_digest, "until_ns": local_monotonic_deadline_ns})`. Use A's own host clock for this deadline. Root separately owns message expiry, selection, authorization and ledger.
3. Worker-local `model.runtime.NativeReceiver.stage(ref,payload)` performs the verified copy to A's actual CUDA device, records an event on its current stream and waits for completion. Root rechecks authorization and activates the opaque mount before its ready ACK. To retrieve a response through the same publication fence use `peer.with_mount(message_id, lambda h: port.run(consume_event,engine_A,h,ids_A,prompt_A,uid_A,nonce_A))`. Supply a fresh A nonce, client UID and salted prompt; both engines bind their effective scheduled input and actual token. A receipt lists the installed depth and suffix consumed at o_proj and the last row reaching post_attention_layernorm.
4. Discard staged and active handles through the peer. On event withdrawal also call `port.rpc("retract", {"ref": asdict(ref)})` to invalidate the worker registration. A new event version or epoch receives its own registration. Pending requests have a nonce-specific abort and no replay. Check authority again at publication if a result was held after consumption.

Both layouts use the signed native_attention.install_prefill. raw5 replays the five shared projections through the actual receiving layer norms and RoPE. event30 supplies all thirty post-transform K/V tensors. Original prefix output, causal suffix positions, the 1024 sliding mask, global mask and head geometry follow the signed implementation. Downstream checks use the actual model's attention, output projection and post-attention normalization modules. Diagnostic-two science and event-coordinate selection remain with their respective owners.

## Station capture, registration and return fields

At engine attach, `model_identity` contains the original ten file SHA-256 values, including both actual safetensors shards, byte count and monotonic read duration. Each host reads its own loaded model directory once with the signed pilot input verifier. `files_sha256` binds the sorted name-to-SHA map.

Capture each event with `capture_event(..., receipt={...})` using a caller-owned dictionary. On success this dictionary holds client_uid, worker_uid, nonce, argmax, payload_sha256, payload_bytes and capture cost counters. Produce the separate small control document with `model.registration.capture_manifest([(binding,packet), ...], B_attach["model_identity"])`. Root pins its SHA independently. On A, `receiver = RPCReceiver(port.rpc, layout="event30")` and `receiver.register_manifest(raw_manifest, expected_manifest_sha, local_until_ns)` atomically install all layouts in one worker call. Register a given batch once; a second receiver selecting raw5 uses the same worker registry. Individual register RPCs still accept a binding. Use `receiver.retract(ref)` for all layouts or `receiver.retract(ref,layout="raw5")` for the specific projection. A partial registration is never published.

The stage handle has a `ready_receipt` dictionary before activation. Match its ref, layout and payload_sha256 to the frame. It includes worker_pid, device, device_name, cuda_stream, cuda_event, cuda_event_complete, completed_monotonic_ns, completed_utc_ns, verified_monotonic_ns and the target readback SHA/extent for every layer segment. CUDA event IDs are process-local. The worker verifies actual target placement, waits for the event, rereads all placed bytes and registered positions, and rechecks expiry. The station reports CPU snapshot, full/segment hashing, decoded allocations, stage RPC round-trip, target copy, fence wait and readback separately. Source and target monotonic timing intervals are host-local.

`consume_event(...)` returns the same completed client_uid, worker_uid, nonce and argmax together with `native_logits` and `sampler_logits` as original contiguous bytes. Their `vocabulary` descriptors report dtype, shape, byteorder, elements, nbytes and sha256; sampler argmax is checked against the actual generated token. Native logits precede optional model suppression. The two tensors may differ. Station persists them under the request's fenced result. The prefill uses the existing one-token profile. All output frames of a request retain that client UID; the signed pilot's worker UID may have vLLM's suffix.

For focus_retract, save `receiver.inspect(ref)` before and after `receiver.retract(ref)`. The two receipts come from the same worker PID and include both registered layouts and every staged/active handle for that ref. Reusing either a removed handle or its revoked registration fails. A normal read closes only its own handle with `discard()` and can stage another read from the still registered event. For source withdrawal Root expands the frozen catalogue dependency graph and calls `retract(ref)` for each affected ref; that cascade covers every layout.

## Optional local receiver transport for A4

Use `stage_transport: "sealed_memfd"` in the new station ISSUE, or construct
`RPCReceiver(call, layout=layout, stage_transport="sealed_memfd")` for a custom
station. The default is `"pickle"`. The new source lock must include
`model/stage_ipc.py` in the model group, and the revised station, peer, worker,
payload and runtime files. The original package is a separate, frozen baseline.

Station and its TP1 worker share the Linux UID, PID and network namespaces. The
existing worker RPC establishes a persistent local SOCK_SEQPACKET channel.
Both peers check kernel SO_PEERCRED against the PID from that rendezvous. Each
received frame gets a fresh sealed memfd and transfer UUID. The small RPC binds
the bridge message ID, session, parent, source revisions, event version, layout,
extent and SHA to the descriptor pull. Only an outstanding matching offer can
supply the fd. Direct stage callers get a new request ID and local source digest
when the outer frame metadata is unavailable.

The worker checks all four file seals and actual size, maps the file once, and
checks the independent live registration, whole SHA and canonical per-segment
manifest. One blocking copy places the current body into a new aligned device
allocation. The individual BF16 views inherit that allocation. Positions,
CUDA event, per-segment target readback and the final authority checks run for
each stage. The worker echoes its new handle and the exact transfer metadata.
On a lost reply the station cancels that transfer by ID. If cleanup times out
on a busy TP1 dispatcher, the station closes the channel. This can reject
other unpublished stages sharing that channel. Activated mounts retain their
ordinary lease and revocation rules. A fresh request can establish a new
channel after disconnect. A station using the adapter directly calls
`receiver.close()` at teardown. `Business.close_peers()` and worker detach
cover the normal path.

The ready receipt contains `stage_request`, actual mapped bytes and file inode,
the number of worker mappings and the memfd body byte count. The RPC body count
excludes small control metadata. Cold channel setup has its own time field.

### CPU reproduction

Use an isolated external output root and point TEMP/TMP/TMPDIR there. The
reference source directory contains the original ZIP's `station`, `model` and
`galatea_duplex`. Copy `index/{bridge_index,event_index}.py` and
`physical/{duplex_contract,duplex_evidence}.py` from that ZIP into the
support directory. Place all four modules directly at its root.
The fixture uses synthetic BF16 contents at the original 385-token extents.
It runs the real Business, Peer, RPCReceiver and worker stage code. The test
control pipe uses pickle protocol 5 and the worker models device copies/readback
with fresh CPU tensors. It uses a CPU fence fixture and a donor container.

```bash
python -B tests/stage_cpu.py --source "$FROZEN" --support "$SUPPORT" \
  --mode original --warm 2 --samples 50 --out "$OUT/old.json"
python -B tests/stage_cpu.py --source "$CANDIDATE" --support "$SUPPORT" \
  --mode sealed_memfd --warm 2 --samples 50 --out "$OUT/new.json"
python -B tests/stage_cpu.py --source "$CANDIDATE" --support "$SUPPORT" \
  --mode sealed_memfd --checks --warm 0 --samples 1 --out "$OUT/faults.json"
```

For comparison use identical CPU affinity and one Torch thread, run the two
modes in ABBA order with fresh output names, and compute nearest-rank p95 per
layout and mode. The measured interval spans Peer.receive through ready ACK
creation on A. The target Spark provider, actual H2D/fence/readback and A↔B
latencies require a separate physical run.

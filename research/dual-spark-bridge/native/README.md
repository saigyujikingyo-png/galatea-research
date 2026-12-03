# Registered opaque-frame bridge (C ABI 1)

This directory owns only transport of an already complete, opaque frame. The
native library implements persistent, full-duplex **libibverbs RC SEND/RECV**
using explicit registered host buffers. It does not serialize tensors, interpret
frame contents, acknowledge GPU consumption, assign event versions, authenticate
leases, withdraw events, reconnect, or replay. Root owns those layers.

`verbs_rc` is the physical path. `tcp_cpu` must be explicitly selected for local
CPU testing; it is never an automatic fallback. It has `registered_path=0` and
`registered_bytes=0`. There is no RDMA-CM, UCX, GPU-direct claim, CUDA dependency,
or model operation. The installed verbs headers/library are the build authority;
connection transitions follow the public [rdma-core RC example](https://github.com/linux-rdma/rdma-core/blob/master/libibverbs/examples/rc_pingpong.c).
No existing `ibv_reg_mr`/`ucp_mem_map` implementation was present in the baseline
research sources.

## Build outside the checkout

Requires C++17, pthreads, CMake >=3.16, pkg-config and the **development** package
for libibverbs. The author compiled against the installed libibverbs 1.14.50.0;
`rdma_cma.h` is not needed. Build natively on each target architecture; an x86
library is not an aarch64 artifact.

```bash
# Set TEST_ROOT to a fresh, source-external, owner-approved test directory.
mkdir -p "$TEST_ROOT/tmp"
export TEMP="$TEST_ROOT/tmp" TMP="$TEST_ROOT/tmp" TMPDIR="$TEST_ROOT/tmp"
cmake -S research/dual-spark-bridge/native -B "$TEST_ROOT/build" \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build "$TEST_ROOT/build" -j2
```

Library: `build/libgalatea_roce.so`. Public C declarations: `roce_bridge.h`.
Python 3 binding: `roce_bridge.py`, standard library only. No downloads or hidden
configuration are needed. The library never changes NIC settings or memlock
limits. Each admitted physical runner must have enough locked-memory allowance
for **2 * configured max_frame + 64 bytes**, plus provider resources; registration
failure is an error, not permission to fall back to TCP.

## AArch64 candidate for the two Spark hosts

Cedar uses the same four checked files on A and B and a separate preparation root
on each host. `SRC` is the absolute path of this directory. `PINS` is the
absolute path of the four-file `runtime-source.sha256` from the reviewed source.
Use the existing native GNU compiler and host libibverbs development package.

```bash
set -euo pipefail
test "$(uname -m)" = aarch64
case "$(g++ -dumpmachine)" in aarch64*-linux-gnu*) ;; *) exit 1 ;; esac
(cd "$SRC" && sha256sum -c "$PINS")
mkdir -p "$PREP/tmp"
export LC_ALL=C TMPDIR="$PREP/tmp" TMP="$PREP/tmp" TEMP="$PREP/tmp"
{ uname -m; g++ -dumpmachine; g++ -dumpfullversion; ld --version; cmake --version
  pkg-config --modversion libibverbs
  pkg-config --variable=pcfiledir libibverbs
  pkg-config --cflags --libs libibverbs
} > "$PREP/toolchain.txt"
cmake -S "$SRC" -B "$PREP/build" -G 'Unix Makefiles' \
  -DCMAKE_CXX_COMPILER="$(command -v g++)" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_STANDARD=17 -DCMAKE_CXX_STANDARD_REQUIRED=ON -DCMAKE_CXX_EXTENSIONS=OFF \
  -DCMAKE_CXX_FLAGS= -DCMAKE_CXX_FLAGS_RELEASE='-O2 -g0 -DNDEBUG' \
  -DCMAKE_SHARED_LINKER_FLAGS= -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DGB_BUILD_MOCK_TEST=OFF
cmake --build "$PREP/build" --target galatea_roce --verbose -j2 > "$PREP/build.log"
SO="$PREP/build/libgalatea_roce.so"
```

For an import check on either host, set `SO` to the candidate's absolute path.
Run this in a fresh Python process. It resolves the C ABI through the production
binding and calls the thread-local error accessor. It opens zero endpoints.

```bash
set -euo pipefail
export LC_ALL=C
readelf -hWdV "$SO" > "$PREP/elf.txt"
ldd -r "$SO" > "$PREP/dependencies.txt" 2>&1
if grep -Eq 'not found|undefined symbol' "$PREP/dependencies.txt"; then exit 1; fi
python3 -I -B - "$SRC" "$SO" <<'PY_CHECK' | tee "$PREP/import.json"
import ctypes, hashlib, json, platform, struct, sys
from pathlib import Path
src, so = (Path(p).resolve() for p in sys.argv[1:])
raw = so.read_bytes()
if platform.machine() != "aarch64" or ctypes.sizeof(ctypes.c_void_p) != 8:
    raise SystemExit("expected a native AArch64 Python process")
if raw[:7] != b"\x7fELF\x02\x01\x01" or struct.unpack_from("<HH", raw, 16) != (3, 183):
    raise SystemExit("expected little-endian ELF64 ET_DYN / EM_AARCH64")
sys.path.insert(0, str(src))
import roce_bridge
lib = roce_bridge._library(so)
if lib.gb_last_error() != b"":
    raise SystemExit("unexpected initial bridge error")
print(json.dumps({"machine": platform.machine(), "abi": roce_bridge.ABI,
                  "elf_sha256": hashlib.sha256(raw).hexdigest(), "endpoints_opened": 0}))
PY_CHECK
```

Use a separate receipt directory for each candidate import. On the local x86
reference, direct dependencies included libibverbs.so.1 (IBVERBS_1.1),
libstdc++.so.6, libgcc_s.so.1, libc.so.6 and the x86 dynamic loader. Record the
target's own loader and transitive libraries from its ELF and `ldd -r` output.
Loading the adapter leaves RNIC enumeration and provider operation for Cedar's
physical test.

Retain each host's toolchain, compile commands, link log, ELF header and
versioned dependencies, and import receipt. The release build omits debug paths.
Compare the ELF SHA-256 from both imports. Cedar returns a single candidate to
Root with both receipts. If separate builds differ, keep both hashes, reconcile
the build inputs, and import the selected identical file on both hosts before
packaging it. Registered traffic and NIC/provider admission belong to the
subsequent physical run.

## Python integration contract

```python
from roce_bridge import Bridge

bridge = Bridge.open(
    "/absolute/build/libgalatea_roce.so",
    backend="verbs_rc", role="listen",       # peer uses "connect"
    local_ip=admitted_local_control_ip,       # explicit numeric IPv4; no wildcard
    peer_ip=admitted_peer_control_ip,
    control_port=admitted_control_port,       # same port on both; source is bound
    device=admitted_verbs_device, ib_port=1, gid_index=admitted_gid_index,
    max_frame=96 * 1024**2, timeout_ms=30000,
)

# Two independent threads: one send owner, one receive owner.
with bridge.tx_buffer() as tx:
    # Fill tx.view directly, or copy a prebuilt complete frame into it.
    # It is the persistent TX region, not an additional staging bytes object.
    tx.view[:len(frame)] = frame
    send_stats = tx.send(len(frame))

with bridge.recv() as received:
    consume_complete_frame(received.view)    # zero extra host copy, read-only view
    # If CPU->GPU consumption is asynchronous, wait for its stream/event here.
    # Releasing before the consumer finishes permits overwrite on the next frame.

# Convenience copying path, clearly counted separately:
copy_stats = bridge.send(complete_frame_bytes)

# After the application's upper-layer drain/ACK, or cancellation:
bridge.shutdown()                           # wakes active calls and notifies peer
# Join the caller's send/receive threads; release all tx/rx leases.
close_report = bridge.close()               # bounded wait, explicit release proof
```

`open()` is a single connect/accept attempt with one total monotonic deadline.
Start the listener first; a refused connection is returned, not retried. Both
peers must agree on backend and ABI and have opposite roles. Only the configured
peer IPv4 is accepted. TCP transfers the fixed QP/GID/PSN/MTU/capacity handshake
and READY barrier; physical frame headers **and payload** travel on the RC QP.
After READY, TCP is only a disconnect sentinel. Address selection, GID index/type,
RoCE routing and an active Ethernet port are explicit Cedar inputs; no device is
auto-selected. The direct-link path uses hop limit 1, pkey index 0 and SL 0.
The control handshake is not authentication or encryption.

The returned capacity is `min(local_max, peer_max)`, bounded at 128 MiB. Default
96 MiB accommodates 4 MB/4 MiB and 88 MB/88 MiB complete frames, including upper
framing if it fits the negotiated cap. Empty and oversized frames are rejected.
One connection supports repeated frames indefinitely up to uint64 sequence
exhaustion. Each direction has independent sequence and CQ state.

### Ownership and concurrency

- Exactly one outstanding TX lease/commit and one RX operation/view per endpoint.
  Their directions may run simultaneously. Extra owners get `GB_BUSY`.
- `tx_buffer()` borrows the persistent registered TX region. `TxBuffer.send()`
  holds it through all local send CQ completions, then releases it. Calling the
  context exit without sending cancels the lease. `send(data)` copies once into
  this region; a read-only non-bytes Python buffer also needs a separately
  reported Python staging copy.
- `recv()` returns only a fully delimited frame. `ReceivedFrame.close()` returns
  the RX region and reposts the next header receive. A held RX view backpressures
  the next frame. Drop every saved view, slice, array or tensor before committing
  TX or releasing RX. The binding drops its own Python reference and checks the
  lifetimes of both the exported view and its backing array. A live alias raises
  `BufferError` and retains the native lease. Drop the aliases and retry the same
  send/release. Only the borrowed object's `.view` attribute is cleared. The
  caller owns the lifetime of raw foreign pointers and asynchronous consumers.
  Let consumers finish before manually releasing any view they use.
- ctypes `CDLL` releases the GIL. `close()` first shuts down I/O, waits for active
  binding calls and refuses to free outstanding views (`GB_BUSY`). Release views
  and close the retained, already shutdown handle again. Partial teardown counts
  are available in `bridge.close_report` if a provider release fails. There is deliberately
  no unsafe finalizer freeing memory behind a live view.
- The C API caller must prevent new calls during `gb_close`, join its own API
  threads, and release tokens. `gb_shutdown` is safe during active send/recv.
  Provider teardown failure retains the handle/registrations; it does **not**
  certify clearance. An open failure that cannot destroy a provider resource
  deliberately retains its DMA ownership until process exit.

## Wire and completion behavior

HELLO is 80 bytes, network byte order: magic u64 at 0; ABI u32 at 8;
backend u32 at 12 (1=verbs RC, 2=TCP CPU); max_frame u64 at 16;
chunk u32 at 24; listen-role u32 at 28; QPN/PSN/LID/MTU u32 at
32/36/40/44; GID 16 bytes at 48; remaining bytes zero. Client sends `RDY1`,
server consumes it and replies `RDY1` after QP setup and header receive posting.

Frame header is 32 bytes: magic `0x4742524346523031` u64, ABI u32,
header length u32, monotonically increasing sequence u64, payload length u64.
One SEND carries this header. The opaque frame follows in <=1 MiB SEND messages,
in ordered send batches of <=16 WRs. After header validation all body receives
are preposted (up to 128); the RQ capacity is 129 and receive CQ capacity is 256,
while completions are drained in groups of <=16. This avoids RNR at body batch
boundaries. The header-to-body RNR timer is set to 10 microseconds (encoding 1).
Every SEND is signaled; both completion opcode
and WR ID are checked. Every receive checks the exact completion byte length.
The first header receive is preposted before READY. RX release posts the next
header, so a later sender cannot overwrite a still-owned frame.

There is one PD, three registered MRs (TX/RX/headers), one RC QP and separate
send/receive CQs per endpoint. The API polls completion queues with a deadline,
checks the TCP disconnect sentinel, and aborts the QP on timeout/error. RC's
infinite RNR setting cannot extend the application deadline. No explicit MR key
or remote write permission is shared; payload uses SEND/RECV, not RDMA WRITE.
Normal close destroys QP, CQs and MRs before PD/context/memory. The close report accumulates across partial-teardown retries and
counts successful `qp_destroyed`, `cqs_destroyed`, `mrs_deregistered`, and
`socket_closed`; a successful verbs close reports 1/2/3/1.

A timeout, disconnect, malformed header/sequence, CQ error, or partial posting
poisons **both** local directions and wakes the peer through socket shutdown.
Active calls stop within their configured deadlines/poll interval under normally
returning provider calls. A process disappearing closes its control socket;
the other peer's active CQ/receive wait terminates. Idle application processes
still belong to Root's host watchdog; this library is not a process supervisor.
There is no partial successful frame, automatic resume or reconnect. Any error
after a posting may have delivered bytes: Root must retain UNKNOWN rather than
resending the logical request. Codes are declared in the header; Python raises
`BridgeError.code`, and only local preflight validation/owner errors leave a
healthy connection reusable.

## Timing labels and physical acceptance

`Bridge.info` reports backend, registered_path, registered_bytes, capacity, actual
QP number, chunk and batch sizes. `gb_stats` contains sequence, payload bytes,
transport_ns, copy_bytes, copy_ns, registered_path and backend. The transport
interval starts after a copying send has filled TX and ends at its final local
CQ completion; receive includes waiting for the header and all body completions.
It excludes open/registration and does **not** imply peer application or GPU ACK.
A borrowed send has copy_bytes=0. Report open, packing/copy, transport, and GPU
consumption separately. Only actual `verbs_rc` runs on admitted NICs may supply
registered-path performance numbers. Simulated verbs and `tcp_cpu` measurements
must never be included in those numbers.

Cedar verifies the target build/library/provider, exact NIC/GID/port,
memlock, negotiated capacity, both-direction 4/88 MiB payload identity, actual
CQ completions, bounded peer failure/timeout, and 1/2/3/1 teardown. No target
Spark, NIC or GPU was touched by the author. Root still supplies the lease and
upper-frame/version/withdrawal/consumption protocol before any physical run.

## Reproducible CPU checks and peer tool

```bash
python3 -B research/dual-spark-bridge/native/test_bridge.py \
  --library "$TEST_ROOT/build/libgalatea_roce.so" --artifacts "$TEST_ROOT/cpu-new"
cmake -S research/dual-spark-bridge/native -B "$TEST_ROOT/build" -DGB_BUILD_MOCK_TEST=ON
cmake --build "$TEST_ROOT/build" -j2
"$TEST_ROOT/build/roce_verbs_mock"
```

The first suite selects only TCP loopback, tests simultaneous 4/88 MiB frames,
sequence/bounds/delimiter errors, lease lifetime, timeout and concurrent close.
Two separate CLI processes exchange direction-specific 4/88 MiB patterns using
127.0.0.1 and 127.0.0.2. The suite independently verifies both remote digests and
also checks an abrupt peer process exit. When CPU PyTorch is available, it checks
the lifetime of direct `torch.frombuffer` aliases on TX and RX.
The separate executable compiles the unchanged RC implementation against an
in-process fake verbs provider; it exercises registered-region lkeys, queued
WR/CQ transfers, bad WR ID/length/status, deadline, partial registration cleanup,
and failed QP destruction retaining ownership. It prints
`SIMULATED_VERBS_NO_DEVICE`, never hardware acceptance. Do not deploy this test
executable or treat its simulated registered flag as a physical measurement.

After a separate Root/Cedar physical admission, the simple peer tool is:

```bash
# Use the actual approved values on each peer, listener first; no wildcard bind.
python3 -B research/dual-spark-bridge/native/roce_bridge.py \
  --library /absolute/build/libgalatea_roce.so --backend verbs_rc \
  --role listen --local-ip "$LOCAL_IP" --peer-ip "$PEER_IP" \
  --control-port "$CONTROL_PORT" --device "$VERBS_DEVICE" --gid-index "$GID_INDEX" \
  --sizes 4194304,92274688
# Other peer: same command, role connect, swapped LOCAL_IP/PEER_IP, its own NIC/GID.
```

The peer tool has one sending thread and one receiving thread, emits payload
SHA-256 and separate timing fields, joins before teardown, and does not write
resource bookings or GPU ACKs. It is a transport smoke tool, not the full dual
brain experiment.

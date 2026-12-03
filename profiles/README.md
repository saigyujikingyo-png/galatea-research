# Source profiles

The main research directories contain the current implementation of each component at the checkpoint. These profiles preserve selected versions of components whose interfaces differed between experiments. Each directory contains source from the indicated revision. The hardware experiments used separately assembled, signed deployments.

| Profile | Source revision | Scope |
|---|---|---|
| [measured-bridge](measured-bridge/) | `abf82eb5` | Original dual-node wave, protocol and producer/consumer checks |
| [sealed-memfd](sealed-memfd/) | `4814c89f` | Sealed shared-buffer staging and timing instrumentation |
| [memfd-return](memfd-return/) | `73b4cfbe` | Later CPU return-path fixes for request ownership and cleanup |
| [event-windows](event-windows/) | `1ea7e170` | Receiver-side source grants and causal dependencies on a recompiled event |
| [public-questions](public-questions/) | `2e24d871` | Eager attention boundaries in the device-facing public runner |
| [capture-fences](capture-fences/) | `114f8c35` | Live single-request capture and return checks |

Each profile uses the module roots under its own `research/` directory. Site-specific hardware identity, authorization, receipts, private device configuration and model payloads are supplied separately. A local CPU check exercises its stated interface. It does not issue a device lease.

The release includes the original public program interfaces and first-party source patches. The current expert reader obtains each site's independent expected SHA-256 values and reservation text from the `GALATEA_READER_` environment settings exposed by `expert_current_issue.py`. The independent control source must be established before reading the measured return. The normal receipt, completeness and quality gates still apply. [Expert reader](../research/native-kv-diagnostic/expert_current_issue.py)

[Earlier research source](earlier-source/) groups additional software from eleven historical development lines by revision.

"""Physical contract for one diagnostic reservation on Spark B."""

TAG = "native-kv-diagnostic-b-w02-r01"
SCIENCE_TICKET = "native-kv-diagnostic-02"
RESERVE_BODY = "Native KV first-block diagnostic on public inputs. One cold and five warm ordinary forwards, one self-feed and one marker. Up to 8 single-token requests. Zero updates. Sole launcher Cedar. Ledger writer Claude."
WINDOW_MINUTES = 30
MINIMUM_START_SECONDS = 360
RETURN_RESERVE_SECONDS = 90
PREVIOUS_RELEASE = 2735
PREVIOUS_ROW = "3e6ee2551cf26c30e65655e200c0a623e30c87a93048d0419a24b97283907085"
ARM_MIN_REMAINING_SECONDS = {"trace_self": 120, "trace_marker": 120}
REQUEST_BUDGETS = {"trace_plain_cold": 1, "trace_plain_warm": 6, "trace_self": 7, "trace_marker": 8}
REQUEST_ARMS = ("trace_plain_cold",) + ("trace_plain_warm",) * 5 + ("trace_self", "trace_marker")

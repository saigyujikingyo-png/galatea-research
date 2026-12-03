#ifndef GALATEA_ROCE_BRIDGE_H
#define GALATEA_ROCE_BRIDGE_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define GB_ABI 1u
#define GB_VERBS_RC 1u
#define GB_TCP_CPU 2u
#define GB_MAX_FRAME (128ull * 1024 * 1024)
typedef struct gb_endpoint gb_endpoint;

enum gb_result {
    GB_OK = 0,
    GB_INVALID = 1,
    GB_TIMEOUT = 2,
    GB_CLOSED = 3,
    GB_BUSY = 4,
    GB_PROTOCOL = 5,
    GB_SYSTEM = 6,
    GB_VERBS = 7
};

typedef struct {
    uint32_t abi, backend, listen, timeout_ms;
    const char *local_ip, *peer_ip, *device;
    uint32_t control_port, ib_port, gid_index;
    uint64_t max_frame;
} gb_config;

typedef struct {
    uint64_t sequence, bytes, transport_ns, copy_bytes, copy_ns;
    uint32_t registered_path, backend;
} gb_stats;

typedef struct {
    uint64_t capacity, registered_bytes;
    uint32_t backend, registered_path, qp_number, chunk_bytes, batch_size;
} gb_info;

typedef struct {
    uint32_t qp_destroyed, cqs_destroyed, mrs_deregistered, socket_closed;
} gb_close_report;

/* All errors are per-calling-thread. Timeout/partial I/O closes the connection;
   no function reconnects or replays a frame. One send and one recv concurrently. */
#pragma GCC visibility push(default)
const char *gb_last_error(void);
int gb_open(const gb_config *, gb_endpoint **);
int gb_get_info(gb_endpoint *, gb_info *);
int gb_send_acquire(gb_endpoint *, void **data, uint64_t *capacity, uint64_t *token);
int gb_send_commit(gb_endpoint *, uint64_t token, uint64_t length, uint32_t timeout_ms, gb_stats *);
int gb_send_cancel(gb_endpoint *, uint64_t token);
int gb_send(gb_endpoint *, const void *, uint64_t length, uint32_t timeout_ms, gb_stats *);
int gb_recv(gb_endpoint *, uint32_t timeout_ms, const void **data, uint64_t *length,
            uint64_t *token, gb_stats *);
int gb_recv_release(gb_endpoint *, uint64_t token);
int gb_shutdown(gb_endpoint *);
/* Caller must prevent new API calls, join send/recv, and release borrowed views.
   BUSY leaves a shutdown handle alive. Failure never certifies physical clearance. */
int gb_close(gb_endpoint *, gb_close_report *);
#pragma GCC visibility pop
#ifdef __cplusplus
}
#endif
#endif

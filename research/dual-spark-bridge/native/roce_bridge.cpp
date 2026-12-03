#include "roce_bridge.h"
#include <infiniband/verbs.h>
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/random.h>
#include <sys/socket.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
constexpr uint32_t CHUNK = 1024 * 1024, BATCH = 16, HEADER = 32, HELLO = 80;
constexpr uint64_t MAGIC = 0x4742524346523031ull; // GBRCFR01, big endian
thread_local std::string last_error;

struct Error : std::runtime_error {
    int code;

    Error(int c, const std::string &s) : runtime_error(s), code(c) {}
};

void check(bool x, int c, const std::string &s) {
    if (!x)
        throw Error(c, s);
}

std::string syserr(const char *what) {
    return std::string(what) + ": " + std::strerror(errno);
}

void put32(unsigned char *p, uint32_t n) {
    for (int i = 3; i >= 0; --i) {
        p[i] = n & 255;
        n >>= 8;
    }
}

void put64(unsigned char *p, uint64_t n) {
    for (int i = 7; i >= 0; --i) {
        p[i] = n & 255;
        n >>= 8;
    }
}

uint32_t get32(const unsigned char *p) {
    uint32_t n = 0;
    for (int i = 0; i < 4; ++i)
        n = (n << 8) | p[i];
    return n;
}

uint64_t get64(const unsigned char *p) {
    uint64_t n = 0;
    for (int i = 0; i < 8; ++i)
        n = (n << 8) | p[i];
    return n;
}

uint64_t elapsed(Clock::time_point s) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - s).count();
}

struct Deadline {
    Clock::time_point at;

    explicit Deadline(uint32_t ms) : at(Clock::now() + std::chrono::milliseconds(ms)) {
        check(ms > 0 && ms <= 3600000, GB_INVALID, "timeout_ms must be 1..3600000");
    }

    void live() const {
        check(Clock::now() < at, GB_TIMEOUT,
              "operation deadline; partial frame is UNKNOWN, connection closed");
    }

    int ms() const {
        live();
        return std::max(
            1,
            int(std::chrono::duration_cast<std::chrono::milliseconds>(at - Clock::now()).count()));
    }
};

struct FD {
    int fd = -1;
    FD() = default;

    explicit FD(int n) : fd(n) {}

    ~FD() {
        if (fd >= 0)
            ::close(fd);
    }

    FD(const FD &) = delete;
    FD &operator=(const FD &) = delete;

    int release() {
        int n = fd;
        fd = -1;
        return n;
    }
};

void wait_fd(int fd, short events, const Deadline &d, const std::atomic<bool> &stopped) {
    for (;;) {
        check(!stopped.load(), GB_CLOSED, "connection shutdown");
        d.live();
        pollfd p{fd, events, 0};
        int n = ::poll(&p, 1, std::min(50, d.ms()));
        if (n < 0 && errno == EINTR)
            continue;
        check(n >= 0, GB_SYSTEM, syserr("poll"));
        check(!(p.revents & POLLNVAL), GB_CLOSED, "invalid socket");
        if (p.revents & events)
            return;
        check(!(p.revents & (POLLHUP | POLLERR)), GB_CLOSED, "peer disconnected");
    }
}

void io_all(int fd, void *p, size_t n, bool sending, const Deadline &d,
            const std::atomic<bool> &stop) {
    auto *b = static_cast<unsigned char *>(p);
    while (n) {
        wait_fd(fd, sending ? POLLOUT : POLLIN, d, stop);
        ssize_t got = sending ? ::send(fd, b, n, MSG_NOSIGNAL) : ::recv(fd, b, n, 0);
        if (got < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK))
            continue;
        check(got > 0, GB_CLOSED, got == 0 ? "peer EOF" : syserr("socket I/O"));
        b += got;
        n -= size_t(got);
    }
}

uint32_t ip(const char *s) {
    in_addr a{};
    check(s && ::inet_pton(AF_INET, s, &a) == 1 && a.s_addr != INADDR_ANY, GB_INVALID,
          "explicit numeric non-wildcard IPv4 address required");
    return a.s_addr;
}

int connect_control(const gb_config &c, const Deadline &d, const std::atomic<bool> &stop) {
    sockaddr_in local{}, peer{};
    local.sin_family = peer.sin_family = AF_INET;
    local.sin_addr.s_addr = ip(c.local_ip);
    peer.sin_addr.s_addr = ip(c.peer_ip);
    peer.sin_port = htons(c.control_port);
    FD s(::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0));
    check(s.fd >= 0, GB_SYSTEM, syserr("socket"));
    int one = 1;
    check(::setsockopt(s.fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one)) == 0, GB_SYSTEM,
          syserr("TCP_NODELAY"));
    if (c.listen) {
        check(::setsockopt(s.fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one)) == 0, GB_SYSTEM,
              syserr("SO_REUSEADDR"));
        local.sin_port = htons(c.control_port);
        check(::bind(s.fd, reinterpret_cast<sockaddr *>(&local), sizeof(local)) == 0, GB_SYSTEM,
              syserr("bind listener"));
        check(::listen(s.fd, 1) == 0, GB_SYSTEM, syserr("listen"));
        for (;;) {
            wait_fd(s.fd, POLLIN, d, stop);
            sockaddr_in actual{};
            socklen_t size = sizeof(actual);
            FD accepted(::accept4(s.fd, reinterpret_cast<sockaddr *>(&actual), &size,
                                  SOCK_NONBLOCK | SOCK_CLOEXEC));
            if (accepted.fd < 0 && (errno == EAGAIN || errno == EINTR))
                continue;
            check(accepted.fd >= 0, GB_SYSTEM, syserr("accept"));
            check(actual.sin_addr.s_addr == peer.sin_addr.s_addr, GB_PROTOCOL,
                  "unapproved peer IPv4; no second accept");
            check(::setsockopt(accepted.fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one)) == 0,
                  GB_SYSTEM, syserr("TCP_NODELAY"));
            return accepted.release();
        }
    }
    check(::bind(s.fd, reinterpret_cast<sockaddr *>(&local), sizeof(local)) == 0, GB_SYSTEM,
          syserr("bind client source"));
    int rc = ::connect(s.fd, reinterpret_cast<sockaddr *>(&peer), sizeof(peer));
    check(rc == 0 || errno == EINPROGRESS, GB_SYSTEM, syserr("connect (no retry)"));
    if (rc != 0) {
        wait_fd(s.fd, POLLOUT, d, stop);
        int err = 0;
        socklen_t len = sizeof(err);
        check(::getsockopt(s.fd, SOL_SOCKET, SO_ERROR, &err, &len) == 0, GB_SYSTEM,
              syserr("connect status"));
        check(err == 0, GB_SYSTEM, std::string("connect (no retry): ") + std::strerror(err));
    }
    return s.release();
}

struct Memory {
    unsigned char *tx = nullptr, *rx = nullptr, *headers = nullptr;
    uint64_t capacity;

    explicit Memory(uint64_t n) : capacity(n) {
        try {
            for (auto slot : {&tx, &rx})
                check(posix_memalign(reinterpret_cast<void **>(slot), 4096, n) == 0, GB_SYSTEM,
                      "allocate persistent frame buffer");
            check(posix_memalign(reinterpret_cast<void **>(&headers), 64, 64) == 0, GB_SYSTEM,
                  "allocate frame headers");
            std::memset(headers, 0, 64);
        } catch (...) {
            std::free(tx);
            std::free(rx);
            throw;
        }
    }

    ~Memory() {
        std::free(tx);
        std::free(rx);
        std::free(headers);
    }
};

struct Slice {
    unsigned char *p;
    uint32_t size;
    uint64_t id;
};

struct Wire {
    virtual ~Wire() = default;
    virtual void hello(unsigned char *) = 0;
    virtual void ready(const unsigned char *) = 0;
    virtual void prime() = 0;
    virtual void send(const std::vector<Slice> &, const Deadline &) = 0;
    virtual void recv(const std::vector<Slice> &, const Deadline &, bool) = 0;
    virtual void stop() noexcept = 0;
    virtual void close(gb_close_report &) = 0;

    virtual uint32_t qpn() const {
        return 0;
    }
};

struct TcpWire : Wire {
    int fd;
    std::atomic<bool> &stopped;

    TcpWire(int f, std::atomic<bool> &s) : fd(f), stopped(s) {}

    void hello(unsigned char *) override {}

    void ready(const unsigned char *) override {}

    void prime() override {}

    void send(const std::vector<Slice> &v, const Deadline &d) override {
        for (auto &s : v)
            io_all(fd, s.p, s.size, true, d, stopped);
    }

    void recv(const std::vector<Slice> &v, const Deadline &d, bool) override {
        for (auto &s : v)
            io_all(fd, s.p, s.size, false, d, stopped);
    }

    void stop() noexcept override {}

    void close(gb_close_report &) override {}
};

// Destruction order is QP -> CQs -> MRs -> PD -> device -> memory. A failed
// provider destroy must retain the registration/memory, never free DMA targets.
struct VerbsResources {
    ibv_context *ctx = nullptr;
    ibv_pd *pd = nullptr;
    ibv_cq *scq = nullptr, *rcq = nullptr;
    ibv_qp *qp = nullptr;
    ibv_mr *txmr = nullptr, *rxmr = nullptr, *hmr = nullptr;
    std::shared_ptr<Memory> memory;

    explicit VerbsResources(std::shared_ptr<Memory> m) : memory(std::move(m)) {}

    void close(gb_close_report &r) {
        if (qp) {
            check(ibv_destroy_qp(qp) == 0, GB_VERBS,
                  "ibv_destroy_qp failed; registrations retained");
            qp = nullptr;
            ++r.qp_destroyed;
        }
        for (auto slot : {&scq, &rcq})
            if (*slot) {
                check(ibv_destroy_cq(*slot) == 0, GB_VERBS, "ibv_destroy_cq failed");
                *slot = nullptr;
                ++r.cqs_destroyed;
            }
        for (auto slot : {&txmr, &rxmr, &hmr})
            if (*slot) {
                check(ibv_dereg_mr(*slot) == 0, GB_VERBS, "ibv_dereg_mr failed; memory retained");
                *slot = nullptr;
                ++r.mrs_deregistered;
            }
        if (pd) {
            check(ibv_dealloc_pd(pd) == 0, GB_VERBS, "ibv_dealloc_pd failed");
            pd = nullptr;
        }
        if (ctx) {
            check(ibv_close_device(ctx) == 0, GB_VERBS, "ibv_close_device failed");
            ctx = nullptr;
        }
    }
};

struct VerbsWire : Wire {
    std::unique_ptr<VerbsResources> r;
    int fd;
    std::atomic<bool> &stopped;
    gb_config c;
    ibv_port_attr port{};
    ibv_gid gid{};
    uint32_t psn = 0;
    std::mutex stop_mu;

    VerbsWire(int f, std::atomic<bool> &s, const gb_config &cfg, std::shared_ptr<Memory> m)
        : r(new VerbsResources(m)), fd(f), stopped(s), c(cfg) {
        try {
            int count = 0;
            ibv_device **list = ibv_get_device_list(&count);
            check(list, GB_VERBS, "ibv_get_device_list failed");
            for (int i = 0; i < count; ++i)
                if (c.device && std::strcmp(ibv_get_device_name(list[i]), c.device) == 0) {
                    r->ctx = ibv_open_device(list[i]);
                    break;
                }
            ibv_free_device_list(list);
            check(r->ctx, GB_VERBS, "explicit verbs device unavailable; no CPU fallback");
            check(ibv_query_port(r->ctx, c.ib_port, &port) == 0 && port.state == IBV_PORT_ACTIVE &&
                      port.link_layer == IBV_LINK_LAYER_ETHERNET,
                  GB_VERBS, "requested active Ethernet/RoCE port unavailable");
            check(port.max_msg_sz >= CHUNK, GB_VERBS,
                  "RoCE port cannot carry the fixed 1 MiB message size");
            check(c.gid_index < uint32_t(port.gid_tbl_len) &&
                      ibv_query_gid(r->ctx, c.ib_port, c.gid_index, &gid) == 0,
                  GB_VERBS, "requested GID unavailable");
            ibv_gid zero{};
            check(std::memcmp(&gid, &zero, sizeof(gid)) != 0, GB_VERBS, "zero GID");
            r->pd = ibv_alloc_pd(r->ctx);
            check(r->pd, GB_VERBS, "ibv_alloc_pd failed");
            r->txmr = ibv_reg_mr(r->pd, m->tx, m->capacity, IBV_ACCESS_LOCAL_WRITE);
            r->rxmr = ibv_reg_mr(r->pd, m->rx, m->capacity, IBV_ACCESS_LOCAL_WRITE);
            r->hmr = ibv_reg_mr(r->pd, m->headers, 64, IBV_ACCESS_LOCAL_WRITE);
            check(r->txmr && r->rxmr && r->hmr, GB_VERBS,
                  "ibv_reg_mr failed; check memlock, no fallback");
            r->scq = ibv_create_cq(r->ctx, 32, nullptr, nullptr, 0);
            r->rcq = ibv_create_cq(r->ctx, 256, nullptr, nullptr, 0);
            check(r->scq && r->rcq, GB_VERBS, "ibv_create_cq failed");
            ibv_qp_init_attr init{};
            init.send_cq = r->scq;
            init.recv_cq = r->rcq;
            init.qp_type = IBV_QPT_RC;
            init.cap.max_send_wr = BATCH;
            init.cap.max_recv_wr = GB_MAX_FRAME / CHUNK + 1;
            init.cap.max_send_sge = init.cap.max_recv_sge = 1;
            r->qp = ibv_create_qp(r->pd, &init);
            check(r->qp, GB_VERBS, "ibv_create_qp failed");
            ibv_qp_attr attr{};
            attr.qp_state = IBV_QPS_INIT;
            attr.pkey_index = 0;
            attr.port_num = c.ib_port;
            attr.qp_access_flags = 0;
            check(ibv_modify_qp(r->qp, &attr,
                                IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT |
                                    IBV_QP_ACCESS_FLAGS) == 0,
                  GB_VERBS, "QP INIT failed");
            check(::getrandom(&psn, sizeof(psn), 0) == sizeof(psn), GB_SYSTEM, syserr("getrandom"));
            psn &= 0xffffff;
        } catch (...) {
            dispose();
            throw;
        }
    }

    ~VerbsWire() override {
        dispose();
    }

    void dispose() noexcept {
        if (r) {
            try {
                gb_close_report x{};
                r->close(x);
                r.reset();
            } catch (...) {
                (void)r.release(); /* retain DMA ownership until process exit */
            }
        }
    }

    uint32_t qpn() const override {
        return r && r->qp ? r->qp->qp_num : 0;
    }

    void hello(unsigned char *p) override {
        put32(p + 32, qpn());
        put32(p + 36, psn);
        put32(p + 40, port.lid);
        put32(p + 44, port.active_mtu);
        std::memcpy(p + 48, &gid, 16);
    }

    void ready(const unsigned char *p) override {
        auto remote_mtu = get32(p + 44);
        check(get32(p + 32) > 0 && get32(p + 32) <= 0xffffff && get32(p + 36) <= 0xffffff &&
                  remote_mtu >= IBV_MTU_256 && remote_mtu <= IBV_MTU_4096,
              GB_PROTOCOL, "invalid remote QP/PSN/MTU");
        ibv_qp_attr a{};
        a.qp_state = IBV_QPS_RTR;
        a.path_mtu = ibv_mtu(std::min(uint32_t(port.active_mtu), remote_mtu));
        a.dest_qp_num = get32(p + 32);
        a.rq_psn = get32(p + 36);
        a.max_dest_rd_atomic = 1;
        a.min_rnr_timer = 1;
        a.ah_attr.is_global = 1;
        a.ah_attr.dlid = get32(p + 40);
        a.ah_attr.port_num = c.ib_port;
        std::memcpy(&a.ah_attr.grh.dgid, p + 48, 16);
        a.ah_attr.grh.sgid_index = c.gid_index;
        a.ah_attr.grh.hop_limit = 1;
        check(ibv_modify_qp(r->qp, &a,
                            IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                                IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) ==
                  0,
              GB_VERBS, "QP RTR failed");
        a = {};
        a.qp_state = IBV_QPS_RTS;
        a.timeout = 14;
        a.retry_cnt = 7;
        a.rnr_retry = 7;
        a.sq_psn = psn;
        a.max_rd_atomic = 1;
        check(ibv_modify_qp(r->qp, &a,
                            IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                                IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) == 0,
              GB_VERBS, "QP RTS failed");
        c.local_ip = c.peer_ip = c.device = nullptr;
    }

    uint32_t lkey(const Slice &s) {
        return s.p == r->memory->headers || s.p == r->memory->headers + HEADER ? r->hmr->lkey
               : uintptr_t(s.p) >= uintptr_t(r->memory->tx) &&
                       uintptr_t(s.p) < uintptr_t(r->memory->tx) + r->memory->capacity
                   ? r->txmr->lkey
                   : r->rxmr->lkey;
    }

    void post_recv(const std::vector<Slice> &v) {
        std::vector<ibv_sge> sg(v.size());
        std::vector<ibv_recv_wr> wr(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            sg[i] = {uint64_t(v[i].p), v[i].size, lkey(v[i])};
            wr[i].wr_id = v[i].id;
            wr[i].sg_list = &sg[i];
            wr[i].num_sge = 1;
            wr[i].next = i + 1 < v.size() ? &wr[i + 1] : nullptr;
        }
        ibv_recv_wr *bad = nullptr;
        check(ibv_post_recv(r->qp, wr.data(), &bad) == 0, GB_VERBS,
              "ibv_post_recv failed; partial posting is UNKNOWN");
    }

    void prime() override {
        post_recv({{r->memory->headers + HEADER, HEADER, 0}});
    }

    void cq(ibv_cq *cq, const std::vector<Slice> &v, const Deadline &d, bool receive) {
        size_t done = 0;
        unsigned idle = 0;
        while (done < v.size()) {
            d.live();
            check(!stopped.load(), GB_CLOSED, "connection shutdown during CQ wait");
            ibv_wc wc[16]{};
            int n = ibv_poll_cq(cq, std::min<size_t>(16, v.size() - done), wc);
            check(n >= 0, GB_VERBS, "ibv_poll_cq failed");
            if (n == 0) {
                pollfd p{fd, POLLIN, 0};
                check(::poll(&p, 1, 0) >= 0 || errno == EINTR, GB_SYSTEM,
                      syserr("control liveness"));
                if (p.revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL)) {
                    char b;
                    ssize_t got = ::recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
                    check(got <= 0, GB_PROTOCOL, "unexpected control bytes after READY");
                    if (!(got < 0 && (errno == EAGAIN || errno == EINTR))) {
                        n = ibv_poll_cq(cq, std::min<size_t>(16, v.size() - done), wc);
                        check(n >= 0, GB_VERBS, "final CQ poll failed");
                        check(n > 0, GB_CLOSED,
                              "peer control connection closed; incomplete frame is UNKNOWN");
                    }
                }
            }
            for (int i = 0; i < n; ++i, ++done) {
                check(wc[i].status == IBV_WC_SUCCESS, GB_VERBS,
                      std::string("CQ completion: ") + ibv_wc_status_str(wc[i].status));
                check(wc[i].wr_id == v[done].id &&
                          wc[i].opcode == (receive ? IBV_WC_RECV : IBV_WC_SEND),
                      GB_PROTOCOL, "CQ WR identity/opcode mismatch");
                if (receive)
                    check(wc[i].byte_len == v[done].size, GB_PROTOCOL,
                          "CQ received length mismatch");
            }
            if (n) {
                idle = 0;
                continue;
            }
            if (++idle < 256)
                std::this_thread::yield();
            else
                std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }

    void send(const std::vector<Slice> &v, const Deadline &d) override {
        std::vector<ibv_sge> sg(v.size());
        std::vector<ibv_send_wr> wr(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            sg[i] = {uint64_t(v[i].p), v[i].size, lkey(v[i])};
            wr[i].wr_id = v[i].id;
            wr[i].sg_list = &sg[i];
            wr[i].num_sge = 1;
            wr[i].opcode = IBV_WR_SEND;
            wr[i].send_flags = IBV_SEND_SIGNALED;
            wr[i].next = i + 1 < v.size() ? &wr[i + 1] : nullptr;
        }
        ibv_send_wr *bad = nullptr;
        check(ibv_post_send(r->qp, wr.data(), &bad) == 0, GB_VERBS,
              "ibv_post_send failed; partial posting is UNKNOWN");
        cq(r->scq, v, d, false);
    }

    void recv(const std::vector<Slice> &v, const Deadline &d, bool primed) override {
        if (!primed)
            post_recv(v);
        cq(r->rcq, v, d, true);
    }

    void stop() noexcept override {
        std::lock_guard<std::mutex> l(stop_mu);
        if (r && r->qp) {
            ibv_qp_attr a{};
            a.qp_state = IBV_QPS_ERR;
            (void)ibv_modify_qp(r->qp, &a, IBV_QP_STATE);
        }
    }

    void close(gb_close_report &report) override {
        std::lock_guard<std::mutex> l(stop_mu);
        if (r) {
            r->close(report);
            r.reset();
        }
    }
};
} // namespace

struct gb_endpoint {
    gb_config cfg{};
    FD socket;
    std::atomic<bool> stopped{false};
    std::shared_ptr<Memory> memory;
    std::unique_ptr<Wire> wire;
    std::mutex state;
    uint32_t active = 0;
    bool tx_lease = false, tx_busy = false, rx_lease = false, rx_busy = false;
    uint64_t tx_token = 0, rx_token = 1ull << 63, tx_seq = 0, rx_seq = 0, capacity = 0;
    gb_close_report close_totals{};

    void stop() {
        stopped.store(true);
        if (socket.fd >= 0)
            ::shutdown(socket.fd, SHUT_RDWR);
        if (wire)
            wire->stop();
    }

    ~gb_endpoint() {
        if (wire)
            wire.reset();
    }
};

namespace {
struct Active {
    gb_endpoint *e;

    explicit Active(gb_endpoint *p) : e(p) {
        check(e, GB_INVALID, "null endpoint");
        std::lock_guard<std::mutex> l(e->state);
        check(!e->stopped, GB_CLOSED, "connection closed");
        ++e->active;
    }

    ~Active() {
        std::lock_guard<std::mutex> l(e->state);
        --e->active;
    }
};

template <class F> int api(F f) {
    try {
        f();
        last_error.clear();
        return GB_OK;
    } catch (const Error &e) {
        last_error = e.what();
        return e.code;
    } catch (const std::exception &e) {
        last_error = e.what();
        return GB_SYSTEM;
    } catch (...) {
        last_error = "unknown native error";
        return GB_SYSTEM;
    }
}

void header(unsigned char *p, uint64_t seq, uint64_t n) {
    put64(p, MAGIC);
    put32(p + 8, GB_ABI);
    put32(p + 12, HEADER);
    put64(p + 16, seq);
    put64(p + 24, n);
}

std::vector<Slice> batch(unsigned char *p, uint64_t length, uint64_t offset) {
    std::vector<Slice> v;
    while (offset < length && v.size() < BATCH) {
        auto n = uint32_t(std::min<uint64_t>(CHUNK, length - offset));
        v.push_back({p + offset, n, offset / CHUNK + 1});
        offset += n;
    }
    return v;
}

void stats(gb_stats *s, gb_endpoint *e, uint64_t seq, uint64_t n, Clock::time_point start) {
    if (s)
        *s = {seq,           n, elapsed(start), 0, 0, uint32_t(e->cfg.backend == GB_VERBS_RC),
              e->cfg.backend};
}

void commit(gb_endpoint *e, uint64_t token, uint64_t n, uint32_t ms, gb_stats *s) {
    Deadline d(ms);
    Active active(e);
    {
        std::lock_guard<std::mutex> l(e->state);
        check(e->tx_lease && token == e->tx_token, GB_INVALID, "wrong TX lease token");
        check(!e->tx_busy, GB_BUSY, "TX commit already active");
        check(n > 0 && n <= e->capacity, GB_INVALID, "frame length outside negotiated bound");
        e->tx_busy = true;
    }
    auto start = Clock::now();
    try {
        uint64_t seq = e->tx_seq + 1;
        check(seq != 0, GB_PROTOCOL, "frame sequence exhausted");
        header(e->memory->headers, seq, n);
        e->wire->send({{e->memory->headers, HEADER, 0}}, d);
        for (uint64_t offset = 0; offset < n;) {
            auto v = batch(e->memory->tx, n, offset);
            e->wire->send(v, d);
            for (auto &x : v)
                offset += x.size;
        }
        e->tx_seq = seq;
        stats(s, e, seq, n, start);
    } catch (...) {
        e->stop();
        std::lock_guard<std::mutex> l(e->state);
        e->tx_lease = false;
        e->tx_busy = false;
        throw;
    }
    std::lock_guard<std::mutex> l(e->state);
    e->tx_lease = false;
    e->tx_busy = false;
}
} // namespace

extern "C" {
const char *gb_last_error() {
    return last_error.c_str();
}

int gb_open(const gb_config *c, gb_endpoint **out) {
    return api([&] {
        check(c && out && c->abi == GB_ABI, GB_INVALID, "ABI/config/out required");
        *out = nullptr;
        check((c->backend == GB_VERBS_RC || c->backend == GB_TCP_CPU) && c->listen <= 1 &&
                  c->control_port > 0 && c->control_port < 65536 && c->max_frame > 0 &&
                  c->max_frame <= GB_MAX_FRAME,
              GB_INVALID, "invalid backend/role/port/frame cap");
        if (c->backend == GB_VERBS_RC)
            check(c->device && *c->device && c->ib_port > 0 && c->ib_port <= 255 &&
                      c->gid_index <= 255,
                  GB_INVALID, "explicit device/port/GID index required");
        Deadline d(c->timeout_ms);
        std::unique_ptr<gb_endpoint> e(new gb_endpoint);
        e->cfg = *c;
        e->memory = std::make_shared<Memory>(c->max_frame);
        e->socket.fd = connect_control(*c, d, e->stopped);
        if (c->backend == GB_VERBS_RC)
            e->wire.reset(new VerbsWire(e->socket.fd, e->stopped, *c, e->memory));
        else
            e->wire.reset(new TcpWire(e->socket.fd, e->stopped));
        unsigned char local[HELLO]{}, peer[HELLO]{};
        put64(local, MAGIC);
        put32(local + 8, GB_ABI);
        put32(local + 12, c->backend);
        put64(local + 16, c->max_frame);
        put32(local + 24, CHUNK);
        put32(local + 28, c->listen);
        e->wire->hello(local);
        io_all(e->socket.fd, local, HELLO, true, d, e->stopped);
        io_all(e->socket.fd, peer, HELLO, false, d, e->stopped);
        check(get64(peer) == MAGIC && get32(peer + 8) == GB_ABI && get32(peer + 12) == c->backend &&
                  get32(peer + 24) == CHUNK && get32(peer + 28) == 1 - c->listen,
              GB_PROTOCOL, "peer ABI/backend/chunk/role mismatch");
        uint64_t cap = get64(peer + 16);
        check(cap > 0 && cap <= GB_MAX_FRAME, GB_PROTOCOL, "invalid peer frame limit");
        e->capacity = std::min(c->max_frame, cap);
        e->wire->ready(peer);
        e->wire->prime();
        // Asymmetric READY prevents leftover control bytes being mistaken for failure by CQ polling.
        unsigned char ready[4]{'R', 'D', 'Y', '1'}, ack[4]{};
        if (c->listen) {
            io_all(e->socket.fd, ack, 4, false, d, e->stopped);
            check(std::memcmp(ack, ready, 4) == 0, GB_PROTOCOL, "peer not READY");
            io_all(e->socket.fd, ready, 4, true, d, e->stopped);
        } else {
            io_all(e->socket.fd, ready, 4, true, d, e->stopped);
            io_all(e->socket.fd, ack, 4, false, d, e->stopped);
            check(std::memcmp(ack, ready, 4) == 0, GB_PROTOCOL, "peer not READY");
        }
        e->cfg.local_ip = e->cfg.peer_ip = e->cfg.device = nullptr;
        *out = e.release();
    });
}

int gb_get_info(gb_endpoint *e, gb_info *i) {
    return api([&] {
        check(e && i, GB_INVALID, "endpoint/info required");
        std::lock_guard<std::mutex> l(e->state);
        *i = {e->capacity,    e->cfg.backend == GB_VERBS_RC ? 2 * e->cfg.max_frame + 64 : 0,
              e->cfg.backend, uint32_t(e->cfg.backend == GB_VERBS_RC),
              e->wire->qpn(), CHUNK,
              BATCH};
    });
}

int gb_send_acquire(gb_endpoint *e, void **data, uint64_t *cap, uint64_t *token) {
    return api([&] {
        Active a(e);
        check(data && cap && token, GB_INVALID, "TX outputs required");
        std::lock_guard<std::mutex> l(e->state);
        check(!e->tx_lease, GB_BUSY, "TX buffer already leased");
        check(e->tx_token < (1ull << 63) - 1, GB_PROTOCOL, "TX token exhausted");
        e->tx_lease = true;
        ++e->tx_token;
        *data = e->memory->tx;
        *cap = e->capacity;
        *token = e->tx_token;
    });
}

int gb_send_commit(gb_endpoint *e, uint64_t t, uint64_t n, uint32_t ms, gb_stats *s) {
    return api([&] { commit(e, t, n, ms, s); });
}

int gb_send_cancel(gb_endpoint *e, uint64_t token) {
    return api([&] {
        check(e, GB_INVALID, "null endpoint");
        std::lock_guard<std::mutex> l(e->state);
        check(e->tx_lease && token == e->tx_token, GB_INVALID, "wrong TX lease token");
        check(!e->tx_busy, GB_BUSY, "TX commit active");
        e->tx_lease = false;
    });
}

int gb_send(gb_endpoint *e, const void *p, uint64_t n, uint32_t ms, gb_stats *s) {
    return api([&] {
        Deadline validated_timeout(ms);
        check(e && p && n > 0 && n <= e->capacity, GB_INVALID, "invalid frame/data");
        void *target = nullptr;
        uint64_t cap = 0, t = 0;
        int rc = gb_send_acquire(e, &target, &cap, &t);
        check(rc == 0, rc, last_error);
        auto copy_start = Clock::now();
        std::memcpy(target, p, n);
        uint64_t copy_ns = elapsed(copy_start);
        try {
            commit(e, t, n, ms, s);
        } catch (...) {
            std::lock_guard<std::mutex> l(e->state);
            if (e->tx_lease && e->tx_token == t)
                e->tx_lease = false;
            e->tx_busy = false;
            throw;
        }
        if (s) {
            s->copy_bytes = n;
            s->copy_ns = copy_ns;
        }
    });
}

int gb_recv(gb_endpoint *e, uint32_t ms, const void **data, uint64_t *n, uint64_t *token,
            gb_stats *s) {
    return api([&] {
        Deadline d(ms);
        Active a(e);
        check(data && n && token, GB_INVALID, "RX outputs required");
        {
            std::lock_guard<std::mutex> l(e->state);
            check(!e->rx_lease && !e->rx_busy, GB_BUSY, "RX buffer leased or receive active");
            e->rx_busy = true;
        }
        auto start = Clock::now();
        try {
            auto *h = e->memory->headers + HEADER;
            e->wire->recv({{h, HEADER, 0}}, d, true);
            uint64_t seq = get64(h + 16), length = get64(h + 24);
            check(get64(h) == MAGIC && get32(h + 8) == GB_ABI && get32(h + 12) == HEADER &&
                      seq == e->rx_seq + 1 && seq != 0 && length > 0 && length <= e->capacity,
                  GB_PROTOCOL, "invalid frame delimiter/version/sequence/length");
            std::vector<Slice> receives;
            for (uint64_t off = 0; off < length; off += CHUNK)
                receives.push_back({e->memory->rx + off,
                                    uint32_t(std::min<uint64_t>(CHUNK, length - off)),
                                    off / CHUNK + 1});
            e->wire->recv(receives, d, false);
            std::lock_guard<std::mutex> l(e->state);
            e->rx_seq = seq;
            check(e->rx_token != std::numeric_limits<uint64_t>::max(), GB_PROTOCOL,
                  "RX token exhausted");
            e->rx_lease = true;
            e->rx_busy = false;
            ++e->rx_token;
            *data = e->memory->rx;
            *n = length;
            *token = e->rx_token;
            stats(s, e, seq, length, start);
        } catch (...) {
            e->stop();
            std::lock_guard<std::mutex> l(e->state);
            e->rx_busy = false;
            throw;
        }
    });
}

int gb_recv_release(gb_endpoint *e, uint64_t token) {
    return api([&] {
        check(e, GB_INVALID, "null endpoint");
        std::lock_guard<std::mutex> l(e->state);
        check(e->rx_lease && token == e->rx_token, GB_INVALID, "wrong RX lease token");
        e->rx_lease = false;
        if (!e->stopped) {
            try {
                e->wire->prime();
            } catch (...) {
                e->stop();
                throw;
            }
        }
    });
}

int gb_shutdown(gb_endpoint *e) {
    return api([&] {
        check(e, GB_INVALID, "null endpoint");
        e->stop();
    });
}

int gb_close(gb_endpoint *e, gb_close_report *out) {
    return api([&] {
        check(e && out, GB_INVALID, "endpoint/close report required");
        e->stop();
        {
            std::lock_guard<std::mutex> l(e->state);
            check(e->active == 0 && !e->tx_lease && !e->rx_lease && !e->rx_busy, GB_BUSY,
                  "join active calls and release all borrowed buffers before close");
        }
        try {
            e->wire->close(e->close_totals);
        } catch (...) {
            *out = e->close_totals;
            throw;
        }
        e->wire.reset();
        if (e->socket.fd >= 0) {
            ::close(e->socket.release());
            e->close_totals.socket_closed = 1;
        }
        *out = e->close_totals;
        delete e;
    });
}
}

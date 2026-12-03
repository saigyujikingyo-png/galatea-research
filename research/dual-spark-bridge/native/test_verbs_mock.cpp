/* CPU-only verbs provider simulation linked solely into this test executable.
   It drives the unchanged production RC implementation, not an RDMA benchmark.
   No real ibv_get_device_list/open_device/device node is called. */
#include "roce_bridge.cpp"
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#undef ibv_reg_mr
#undef ibv_query_port

namespace sim {
struct CQ {
    ibv_cq base{};
    std::deque<ibv_wc> queue;
};

struct W {
    uint64_t id, addr;
    uint32_t size, key;
};

struct QP {
    ibv_qp base{};
    uint32_t dest = 0;
    std::deque<W> sends, receives;
};

std::mutex mu;
std::map<uint32_t, QP *> qps;
std::map<uint32_t, ibv_mr *> mrs;
uint32_t next_qpn = 1, next_key = 1;
uint64_t polled_sends = 0, polled_receives = 0;
int contexts = 0, pds = 0, cqs = 0, registrations = 0;
std::atomic<int> fault{0};
std::atomic<int> reg_failure{0};
std::atomic<int> destroy_failure{0};
std::atomic<int> cq_destroy_failure{0};
ibv_device device{};

void need(bool value, const char *s) {
    if (!value)
        throw std::runtime_error(s);
}

CQ *as(ibv_cq *q) {
    return reinterpret_cast<CQ *>(q);
}

QP *as(ibv_qp *q) {
    return reinterpret_cast<QP *>(q);
}

void bounds(const W &w) {
    auto it = mrs.find(w.key);
    need(it != mrs.end(), "invalid lkey");
    auto *m = it->second;
    need(w.addr >= uint64_t(m->addr) && w.addr + w.size <= uint64_t(m->addr) + m->length,
         "SGE outside registered memory");
}

void pump(QP *q) {
    auto it = qps.find(q->dest);
    if (it == qps.end())
        return;
    QP *peer = it->second;
    while (!q->sends.empty() && !peer->receives.empty()) {
        W s = q->sends.front(), r = peer->receives.front();
        q->sends.pop_front();
        peer->receives.pop_front();
        bounds(s);
        bounds(r);
        need(s.size <= r.size, "SEND too large for posted RECEIVE");
        std::memcpy(reinterpret_cast<void *>(r.addr), reinterpret_cast<void *>(s.addr), s.size);
        ibv_wc a{}, b{};
        a.wr_id = s.id;
        a.status = IBV_WC_SUCCESS;
        a.opcode = IBV_WC_SEND;
        b.wr_id = r.id;
        b.status = IBV_WC_SUCCESS;
        b.opcode = IBV_WC_RECV;
        b.byte_len = s.size;
        as(q->base.send_cq)->queue.push_back(a);
        as(peer->base.recv_cq)->queue.push_back(b);
    }
}

int poll(ibv_cq *c, int count, ibv_wc *out) {
    std::lock_guard<std::mutex> l(mu);
    auto &q = as(c)->queue;
    int n = 0;
    while (n < count && !q.empty()) {
        out[n] = q.front();
        q.pop_front();
        if (out[n].opcode == IBV_WC_SEND)
            ++polled_sends;
        if (out[n].opcode == IBV_WC_RECV) {
            ++polled_receives;
            int mode = fault.exchange(0);
            if (mode == 1)
                ++out[n].wr_id;
            if (mode == 2)
                ++out[n].byte_len;
            if (mode == 3)
                out[n].status = IBV_WC_LOC_PROT_ERR;
        }
        ++n;
    }
    return n;
}

int send(ibv_qp *p, ibv_send_wr *w, ibv_send_wr **bad) {
    std::lock_guard<std::mutex> l(mu);
    auto *q = as(p);
    for (; w; w = w->next) {
        need(w->num_sge == 1 && w->opcode == IBV_WR_SEND && (w->send_flags & IBV_SEND_SIGNALED),
             "unexpected SEND contract");
        auto &s = w->sg_list[0];
        q->sends.push_back({w->wr_id, s.addr, s.length, s.lkey});
    }
    pump(q);
    *bad = nullptr;
    return 0;
}

int recv(ibv_qp *p, ibv_recv_wr *w, ibv_recv_wr **bad) {
    std::lock_guard<std::mutex> l(mu);
    auto *q = as(p);
    for (; w; w = w->next) {
        need(w->num_sge == 1, "unexpected RECEIVE contract");
        auto &s = w->sg_list[0];
        q->receives.push_back({w->wr_id, s.addr, s.length, s.lkey});
    }
    for (auto &entry : qps)
        pump(entry.second);
    *bad = nullptr;
    return 0;
}

void empty() {
    std::lock_guard<std::mutex> l(mu);
    need(qps.empty() && mrs.empty() && contexts == 0 && pds == 0 && cqs == 0 && registrations == 0,
         "mock verbs resources leaked");
}
} // namespace sim

extern "C" {
ibv_device **ibv_get_device_list(int *n) {
    *n = 1;
    auto **v = new ibv_device *[2];
    v[0] = &sim::device;
    v[1] = nullptr;
    return v;
}

void ibv_free_device_list(ibv_device **p) {
    delete[] p;
}

const char *ibv_get_device_name(ibv_device *) {
    return "cpu_mock_no_device";
}

ibv_context *ibv_open_device(ibv_device *) {
    std::lock_guard<std::mutex> l(sim::mu);
    auto *c = new ibv_context{};
    c->ops.poll_cq = sim::poll;
    c->ops.post_send = sim::send;
    c->ops.post_recv = sim::recv;
    ++sim::contexts;
    return c;
}

int ibv_close_device(ibv_context *c) {
    std::lock_guard<std::mutex> l(sim::mu);
    delete c;
    --sim::contexts;
    return 0;
}

int ibv_query_port(ibv_context *, uint8_t, _compat_ibv_port_attr *p) {
    auto *a = reinterpret_cast<ibv_port_attr *>(p);
    a->state = IBV_PORT_ACTIVE;
    a->link_layer = IBV_LINK_LAYER_ETHERNET;
    a->gid_tbl_len = 8;
    a->active_mtu = IBV_MTU_1024;
    a->max_msg_sz = 1u << 30;
    return 0;
}

int ibv_query_gid(ibv_context *, uint8_t, int, ibv_gid *g) {
    std::memset(g, 0, sizeof(*g));
    g->raw[15] = 1;
    return 0;
}

ibv_pd *ibv_alloc_pd(ibv_context *c) {
    std::lock_guard<std::mutex> l(sim::mu);
    auto *p = new ibv_pd{};
    p->context = c;
    ++sim::pds;
    return p;
}

int ibv_dealloc_pd(ibv_pd *p) {
    std::lock_guard<std::mutex> l(sim::mu);
    delete p;
    --sim::pds;
    return 0;
}

ibv_mr *ibv_reg_mr(ibv_pd *p, void *addr, size_t n, int) {
    std::lock_guard<std::mutex> l(sim::mu);
    if (sim::reg_failure.load() > 0 && sim::reg_failure.fetch_sub(1) == 1)
        return nullptr;
    auto *m = new ibv_mr{};
    m->pd = p;
    m->context = p->context;
    m->addr = addr;
    m->length = n;
    m->lkey = sim::next_key++;
    sim::mrs[m->lkey] = m;
    ++sim::registrations;
    return m;
}

ibv_mr *ibv_reg_mr_iova2(ibv_pd *p, void *addr, size_t n, uint64_t, unsigned int access) {
    return ibv_reg_mr(p, addr, n, int(access));
}

int ibv_dereg_mr(ibv_mr *m) {
    std::lock_guard<std::mutex> l(sim::mu);
    sim::mrs.erase(m->lkey);
    delete m;
    --sim::registrations;
    return 0;
}

ibv_cq *ibv_create_cq(ibv_context *c, int, void *, ibv_comp_channel *, int) {
    std::lock_guard<std::mutex> l(sim::mu);
    auto *q = new sim::CQ;
    q->base.context = c;
    ++sim::cqs;
    return &q->base;
}

int ibv_destroy_cq(ibv_cq *c) {
    std::lock_guard<std::mutex> l(sim::mu);
    if (sim::cq_destroy_failure.exchange(0))
        return EBUSY;
    delete sim::as(c);
    --sim::cqs;
    return 0;
}

ibv_qp *ibv_create_qp(ibv_pd *p, ibv_qp_init_attr *a) {
    std::lock_guard<std::mutex> l(sim::mu);
    auto *q = new sim::QP;
    q->base.context = p->context;
    q->base.send_cq = a->send_cq;
    q->base.recv_cq = a->recv_cq;
    q->base.qp_num = sim::next_qpn++;
    sim::qps[q->base.qp_num] = q;
    return &q->base;
}

int ibv_modify_qp(ibv_qp *p, ibv_qp_attr *a, int mask) {
    std::lock_guard<std::mutex> l(sim::mu);
    auto *q = sim::as(p);
    if (mask & IBV_QP_DEST_QPN)
        q->dest = a->dest_qp_num;
    if (a->qp_state == IBV_QPS_ERR) {
        for (auto &w : q->sends) {
            ibv_wc wc{};
            wc.wr_id = w.id;
            wc.status = IBV_WC_WR_FLUSH_ERR;
            sim::as(p->send_cq)->queue.push_back(wc);
        }
        q->sends.clear();
        q->receives.clear();
    }
    p->state = a->qp_state;
    return 0;
}

int ibv_destroy_qp(ibv_qp *p) {
    std::lock_guard<std::mutex> l(sim::mu);
    if (sim::destroy_failure.exchange(0))
        return EBUSY;
    sim::qps.erase(p->qp_num);
    delete sim::as(p);
    return 0;
}

const char *ibv_wc_status_str(ibv_wc_status) {
    return "CPU_SIMULATED_CQ_STATUS";
}
}

namespace {
void ok(int rc) {
    if (rc)
        throw std::runtime_error(std::to_string(rc) + ": " + gb_last_error());
}

uint16_t free_port() {
    FD s(::socket(AF_INET, SOCK_STREAM, 0));
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sim::need(::bind(s.fd, reinterpret_cast<sockaddr *>(&a), sizeof(a)) == 0, "mock bind");
    socklen_t n = sizeof(a);
    sim::need(::getsockname(s.fd, reinterpret_cast<sockaddr *>(&a), &n) == 0, "mock getsockname");
    return ntohs(a.sin_port);
}

void listener(uint16_t port) {
    std::ostringstream out;
    out << ":" << std::uppercase << std::hex << std::setw(4) << std::setfill('0') << port;
    auto end = Clock::now() + std::chrono::seconds(3);
    while (Clock::now() < end) {
        std::ifstream f("/proc/net/tcp");
        std::string line;
        while (std::getline(f, line))
            if (line.find(out.str()) != std::string::npos && line.find(" 0A ") != std::string::npos)
                return;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    throw std::runtime_error("mock listener timeout");
}

std::array<gb_endpoint *, 2> pair(uint64_t cap) {
    uint16_t p = free_port();
    gb_config a{GB_ABI, GB_VERBS_RC, 1, 3000, "127.0.0.1", "127.0.0.1", "cpu_mock_no_device",
                p,      1,           3, cap},
        b = a;
    b.listen = 0;
    std::array<gb_endpoint *, 2> e{};
    std::exception_ptr error;
    std::thread server([&] {
        try {
            ok(gb_open(&a, &e[0]));
        } catch (...) {
            error = std::current_exception();
        }
    });
    listener(p);
    int rc = gb_open(&b, &e[1]);
    server.join();
    if (error)
        std::rethrow_exception(error);
    ok(rc);
    return e;
}

std::array<gb_close_report, 2> close_pair(std::array<gb_endpoint *, 2> &endpoints) {
    std::array<gb_close_report, 2> reports{};
    for (auto *endpoint : endpoints)
        if (endpoint)
            ok(gb_shutdown(endpoint));
    for (size_t i = 0; i < endpoints.size(); ++i) {
        if (!endpoints[i])
            continue;
        auto &report = reports[i];
        ok(gb_close(endpoints[i], &report));
        sim::need(report.qp_destroyed == 1 && report.cqs_destroyed == 2 &&
                      report.mrs_deregistered == 3 && report.socket_closed == 1,
                  "missing actual cleanup report counts");
        endpoints[i] = nullptr;
    }
    sim::empty();
    return reports;
}

std::array<gb_close_report, 2> duplex() {
    auto e = pair(88ull * 1024 * 1024);
    std::array<std::exception_ptr, 4> error{};
    std::vector<std::thread> t;
    for (unsigned side = 0; side < 2; ++side) {
        t.emplace_back([&, side] {
            try {
                for (uint64_t n : {4ull * 1024 * 1024, 88ull * 1024 * 1024}) {
                    void *p = nullptr;
                    uint64_t cap = 0, token = 0;
                    ok(gb_send_acquire(e[side], &p, &cap, &token));
                    std::memset(p, side + 71, n);
                    gb_stats st{};
                    ok(gb_send_commit(e[side], token, n, 3000, &st));
                    sim::need(st.bytes == n && st.copy_bytes == 0 && st.registered_path == 1,
                              "RC send metadata");
                }
            } catch (...) {
                error[side] = std::current_exception();
                for (auto *p : e)
                    gb_shutdown(p);
            }
        });
        t.emplace_back([&, side] {
            try {
                for (uint64_t n : {4ull * 1024 * 1024, 88ull * 1024 * 1024}) {
                    const void *p = nullptr;
                    uint64_t len = 0, token = 0;
                    gb_stats st{};
                    ok(gb_recv(e[side], 3000, &p, &len, &token, &st));
                    sim::need(n == len, "RC length");
                    auto *b = static_cast<const unsigned char *>(p);
                    sim::need(
                        std::all_of(b, b + n, [&](unsigned char x) { return x == 72 - side; }),
                        "RC payload mismatch");
                    ok(gb_recv_release(e[side], token));
                }
            } catch (...) {
                error[side + 2] = std::current_exception();
                for (auto *p : e)
                    gb_shutdown(p);
            }
        });
    }
    for (auto &thread : t)
        thread.join();
    for (auto &err : error)
        if (err)
            std::rethrow_exception(err);
    return close_pair(e);
}

void failures() {
    for (int mode : {1, 2, 3}) {
        auto e = pair(4096);
        sim::fault = mode;
        int sent = 0;
        std::thread sender([&] { sent = gb_send(e[0], "bad CQ", 6, 500, nullptr); });
        const void *p = nullptr;
        uint64_t len = 0, token = 0;
        int got = gb_recv(e[1], 500, &p, &len, &token, nullptr);
        sender.join();
        sim::need(got == GB_VERBS || got == GB_PROTOCOL, "bad CQ accepted");
        (void)sent;
        close_pair(e);
    }
    auto e = pair(4096);
    const void *p = nullptr;
    uint64_t n = 0, t = 0;
    sim::need(gb_recv(e[0], 20, &p, &n, &t, nullptr) == GB_TIMEOUT, "RC CQ timeout not enforced");
    close_pair(e);
    e = pair(4096);
    sim::destroy_failure = 1;
    gb_close_report closed{};
    sim::need(gb_close(e[0], &closed) == GB_VERBS, "destroy failure falsely certified close");
    gb_info retained{};
    ok(gb_get_info(e[0], &retained));
    sim::need(retained.registered_bytes == 2 * 4096 + 64,
              "registration not retained on failed destroy");
    close_pair(e);
    e = pair(4096);
    sim::cq_destroy_failure = 1;
    sim::need(gb_close(e[0], &closed) == GB_VERBS && closed.qp_destroyed == 1,
              "partial teardown report lost");
    close_pair(e);
    e = pair(4096);
    void *tx = nullptr;
    uint64_t cap = 0, tx_token = 0;
    ok(gb_send_acquire(e[0], &tx, &cap, &tx_token));
    sim::need(gb_send_commit(e[0], tx_token, 1, 0, nullptr) == GB_INVALID,
              "invalid timeout accepted");
    ok(gb_send_cancel(e[0], tx_token));
    sim::need(gb_recv(e[1], 0, &p, &n, &t, nullptr) == GB_INVALID,
              "invalid receive timeout accepted");
    int send_rc = -1;
    std::thread healthy([&] { send_rc = gb_send(e[0], "x", 1, 500, nullptr); });
    ok(gb_recv(e[1], 500, &p, &n, &t, nullptr));
    healthy.join();
    ok(send_rc);
    sim::need(gb_recv_release(e[1], tx_token) == GB_INVALID, "opposite direction token accepted");
    ok(gb_recv_release(e[1], t));
    close_pair(e);
    // Only the frame header has a posted peer receive. The body cannot complete.
    e = pair(4096);
    ok(gb_send_acquire(e[0], &tx, &cap, &tx_token));
    std::memset(tx, 0x19, 1);
    sim::need(gb_send_commit(e[0], tx_token, 1, 25, nullptr) == GB_TIMEOUT,
              "partial TX did not time out");
    sim::need(gb_send_cancel(e[0], tx_token) == GB_INVALID,
              "partial TX still owns its native lease");
    close_pair(e);

    sim::reg_failure = 2;
    bool rejected = false;
    try {
        auto unexpectedly_open = pair(4096);
        close_pair(unexpectedly_open);
    } catch (const std::exception &) {
        rejected = true;
    }
    sim::need(rejected, "partial MR registration failure accepted");
    sim::empty();
}
} // namespace

int main() {
    try {
        const auto released = duplex();
        const auto sends = sim::polled_sends;
        const auto receives = sim::polled_receives;
        // Each endpoint sent two headers plus 4 and 88 one-MiB body messages.
        sim::need(sends == 188 && receives == 188, "missing duplex work completions");
        failures();
        std::cout
            << R"({"passed":true,"scope":"SIMULATED_VERBS_NO_DEVICE","duplex_sizes":[4194304,92274688])"
            << R"(,"duplex_send_cqes":)" << sends << R"(,"duplex_recv_cqes":)" << receives
            << R"(,"duplex_close":[)";
        for (size_t i = 0; i < released.size(); ++i) {
            const auto &report = released[i];
            if (i)
                std::cout << ',';
            std::cout << R"({"qp_destroyed":)" << report.qp_destroyed << R"(,"cqs_destroyed":)"
                      << report.cqs_destroyed << R"(,"mrs_deregistered":)"
                      << report.mrs_deregistered << R"(,"socket_closed":)" << report.socket_closed
                      << '}';
        }
        std::cout
            << R"(],"cq_faults":["wr_id","byte_len","status"],"cq_timeout":true)"
            << R"(,"partial_tx_timeout_releases_lease":true,"failed_destroy_retains_registration":true)"
            << R"(,"partial_registration_cleanup":true,"remaining_mock_resources":0,"real_rdma_devices_opened":0})"
            << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}

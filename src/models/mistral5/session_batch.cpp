// src/models/mistral5/session_batch.cpp - a Mistral 5 batch window (docs/architecture/batching.md): the windows of several
// slots as one pass over the weights on the shared scratch, each segment's DeltaProduct and attention reading and writing
// its own session's state through the device segment table; and the drafts of several slots in turn.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/window_sync.hpp"
#include "models/mistral5/experts.hpp"

#include <algorithm>

namespace basalt::models::mistral5 {

// What decode_window does before its forward: the prompt path's buffers back, the last window's kept rows settled.
bool Session::batch_reserve(const model::DecodeRequest& r, std::string& err) {
    if (stale_ && r.pos > 0) {
        err = stale().message;
        return false;
    }
    if (r.n_tokens < 1 || r.n_tokens > kRows || r.pos + r.n_tokens > m_.context()) {
        err = "mistral5: a batch segment of " + std::to_string(r.n_tokens) + " rows at " + std::to_string((long long) r.pos);
        return false;
    }
    if (!prompt_end(err)) return false;
    stale_ = true;   // until the window is in (batch_end)
    if (!settle(r.pos, err)) return false;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    return true;
}

// The rows' tokens and positions and the segment table to the card (outside the graph); the graph's key: the keys' bound
// and whether the head runs (the driver adds the rows).
bool Session::batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) {
    BatchScratch& b = *m_.batch();
    const int rows = v.w.rows;
    if (rows > kRows || v.n > kRows) {
        err = "a batch of " + std::to_string(rows) + " rows";
        return false;
    }
    if (!m_.experts()->begin_window(v.stream, err)) return false;
    core::window_sync::host_sync(b.staged);   // the last window's staging copies are out
    BatchSegs& t = *b.h_segs;
    t = BatchSegs{};
    t.n = v.n;
    b.members.clear();
    for (int i = 0; i < v.n; ++i) {
        Session& s = *static_cast<Session*>(v.ss[i]);
        b.members.push_back(&s);
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        t.row0[i] = sg.row0;
        for (int r = 0; r < sg.rows; ++r) t.seg[sg.row0 + r] = i;
        t.gs[i] = s.gs_, t.gs_win[i] = s.gs_win_, t.gconv[i] = s.gconv_;
        t.rec_in[i] = s.rec_in_, t.rec_conv[i] = s.rec_conv_, t.rec_ab[i] = s.rec_ab_;
        for (size_t l = 0; l < s.caches_.size(); ++l) {
            t.kv[l][i] = s.caches_[l].kv;
            t.idx[l][i] = s.caches_[l].idx;
        }
        s.lookups_ += (int64_t) sg.rows * g_.n_used * g_.n_moe;
    }
    t.row0[v.n] = rows;
    for (int r = 0; r < rows; ++r) {
        b.h_io[r] = v.w.tokens[(size_t) r];
        b.h_io[kRows + r] = v.w.positions[(size_t) r];
    }
    cudaMemcpyAsync(b.d_segs, b.h_segs, sizeof(BatchSegs), cudaMemcpyHostToDevice, v.stream);
    cudaMemcpyAsync(b.w.io, b.h_io, (size_t) 2 * kRows * 4, cudaMemcpyHostToDevice, v.stream);
    cudaEventRecord(b.staged, v.stream);
    bool head = false;
    for (int i = 0; i < v.n; ++i) head = head || v.head[i] > 0;
    key.push_back((uint64_t) keys_of(v.w.max_pos));
    key.push_back(head ? 1u : 0u);
    return check(err);
}

// Every row through the blocks on the shared scratch, the head over every row when any segment takes it.
bool Session::batch_forward(const model::BatchView& v, std::string& err) {
    BatchScratch& b = *m_.batch();
    const int rows = v.w.rows;
    bool head = false;
    for (int i = 0; i < v.n; ++i) head = head || v.head[i] > 0;
    try {
        embed_streams(m_.embedding(), b.w.io, rows, g_.n_embd, b.w.streams, stream_);
        body(b.w, rows, head ? rows : 0, keys_of(v.w.max_pos), false, b.d_segs, b.logits);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return check(err);
}

// Segment i's rows into session i: its window's bookkeeping (as forward leaves it), the drafter's tap, its head rows.
void Session::batch_take(const model::BatchView& v, int i) {
    BatchScratch& b = *m_.batch();
    if (i == 0) {   // once a window, after its launch
        m_.experts()->issue_copies();
        m_.experts()->end_window(v.w.rows, v.stream);
    }
    const model::DecodeRequest& r = v.reqs[i];
    const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
    const int h = v.head[i];
    const int64_t V = g_.n_vocab, E = g_.n_embd;
    win_pos_ = r.pos;
    win_rows_ = r.n_tokens;
    win_tok_.assign(r.tokens, r.tokens + r.n_tokens);
    hist_.insert(hist_.end(), r.tokens, r.tokens + r.n_tokens);
    head_rows_ = h;
    cudaMemcpyAsync(tap_, b.w.hn + (size_t) sg.row0 * E, (size_t) sg.rows * E * 4, cudaMemcpyDeviceToDevice, v.stream);
    if (h == 0) return;
    cudaMemcpyAsync(logits_, b.logits + (size_t) (sg.row0 + sg.rows - h) * V, (size_t) h * V * 4, cudaMemcpyDeviceToDevice,
                    v.stream);
    if (r.logits) cudaMemcpyAsync(r.logits, logits_ + (size_t) (h - 1) * V, (size_t) V * 4, cudaMemcpyDeviceToHost, v.stream);
}

const int32_t* Session::batch_draw(const model::BatchView& v, int i, std::string& err) {
    const int32_t* p = draw(v.reqs[i], 0, v.head[i], err, v.stream);
    if (!p) err = "mistral5: " + err;
    return p;
}

bool Session::batch_end(std::optional<cudaError_t> synced) {
    BatchScratch& b = *m_.batch();
    std::string err;
    const bool ok = synced && *synced == cudaSuccess && !m_.experts()->failed(err);
    if (ok)
        for (Session* s : b.members) s->stale_ = false;
    b.members.clear();
    return ok;
}

// The drafts of several slots, each slot's chain in turn: the chains share the experts' hand-off and choice log, so each
// starts on its stream behind the one before.
model::Result Session::draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n,
                                   int count) {
    Session* prev = nullptr;
    for (int i = 0; i < count; ++i) {
        Session* s = dynamic_cast<Session*>(peers[i]);
        if (!s) return {model::Status::Error, "mistral5: drafts of a session of another model"};
        if (prev) cudaStreamWaitEvent(s->stream_, prev->draft_ev_, 0);
        if (model::Result r = s->draft_begin(anchors[i], pos[i], n[i]); !r.ok()) return r;
        cudaEventRecord(s->draft_ev_, s->stream_);
        prev = s;
    }
    return {};
}

}  // namespace basalt::models::mistral5

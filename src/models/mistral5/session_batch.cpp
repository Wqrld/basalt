// src/models/mistral5/session_batch.cpp - a Mistral 5 batch window (docs/architecture/batching.md): the windows of several
// slots as one pass over the weights on the shared scratch, each segment's DeltaProduct and attention reading and writing
// its own session's state through the device segment table; and the drafts of several slots in turn.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "models/mistral5/experts.hpp"

#include <algorithm>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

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

// The drafts of several slots as one chain: a row a slot through the MTP block and the head, so the block and the head
// are read once a step for all of them. A slot whose state cannot draft now (as draft_begin would find) makes none.
model::Result Session::draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n,
                                   int count) {
    if (count == 1 || !m_.batch() || !m_.mtp()) {   // one slot: its own chain (and its own graphs)
        for (int i = 0; i < count; ++i)
            if (model::Result r = peers[i]->draft_begin(anchors[i], pos[i], n[i]); !r.ok()) return r;
        return {};
    }
    BatchScratch& b = *m_.batch();
    std::string err;
    std::vector<Session*> ss;
    std::vector<int> want;
    int steps = 0;
    int64_t last = 0;
    for (int i = 0; i < count; ++i) {
        Session* s = dynamic_cast<Session*>(peers[i]);
        if (!s || &s->m_ != &m_) return {model::Status::Error, "mistral5: drafts of a session of another model"};
        s->ds_.pending = 0;
        const int k = std::min({n[i], m_.drafts(), kMaxDrafts});
        // (the chain runs every row for the most steps any row takes: the room for all of them)
        if (k < 1 || pos[i] < 1 || pos[i] + kMaxDrafts > m_.context()) continue;
        if (!s->prompt_end(err)) return {model::Status::Error, "mistral5: " + err};
        if (s->stale_ || !s->settle(pos[i], err) || s->mtp_next_ != pos[i] - 1) continue;   // as draft_begin: no drafts
        ss.push_back(s);
        want.push_back(k);
        steps = std::max(steps, k);
        last = std::max<int64_t>(last, pos[i] - 1 + k - 1);
    }
    if (ss.empty()) return {};
    if (ss.size() == 1) {   // a lone drafter: its own chain
        for (int i = 0; i < count; ++i)
            if (peers[i] == ss[0]) return ss[0]->draft_begin(anchors[i], pos[i], n[i]);
    }
    const int rows = (int) ss.size();
    // the slots' settles ran on their own streams: done before the chain reads their states on this one
    for (Session* s : ss)
        if (s != this && cudaStreamSynchronize(s->stream_) != cudaSuccess) return {model::Status::Error, "mistral5: a session's stream failed"};
    BatchSegs& t = *b.h_dsegs;
    t = BatchSegs{};
    t.n = rows;
    const int L = g_.sdsa_layers();
    for (int r = 0, i = 0; i < count; ++i) {
        Session* s = static_cast<Session*>(peers[i]);
        if (r >= rows || s != ss[(size_t) r]) continue;
        t.row0[r] = r;
        t.seg[r] = r;
        t.kv[L][r] = s->mtp_cache_.kv;
        t.idx[L][r] = s->mtp_cache_.idx;
        for (int j = 0; j < kMaxDrafts; ++j) b.h_dio[(size_t) j * kRows + r] = (int32_t) (pos[i] - 1 + j);
        b.h_dio[(size_t) kMaxDrafts * kRows + r] = anchors[i];
        cudaMemcpyAsync(b.dhin + (size_t) r * g_.n_embd, s->h_last_, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, stream_);
        ++r;
    }
    t.row0[rows] = rows;
    cudaMemcpyAsync(b.d_dsegs, b.h_dsegs, sizeof(BatchSegs), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(b.d_dio, b.h_dio, (size_t) (kMaxDrafts + 1) * kRows * 4, cudaMemcpyHostToDevice, stream_);
    if (!m_.experts()->begin_window(stream_, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
    const int64_t keys = keys_of(last);
    const uint64_t key = ((uint64_t) keys << 16) | ((uint64_t) steps << 8) | (uint64_t) rows;
    try {
        auto it = b.dgraphs.find(key);
        if (it != b.dgraphs.end()) {
            if (!it->second.launch(stream_, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
        } else if (b.ddirect.insert(key).second || model::batch_capture_held().load(std::memory_order_relaxed)) {
            draft_chain_batch(rows, steps, keys);
        } else {
            core::CapturedGraph gr;
            if (!gr.begin(stream_, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
            draft_chain_batch(rows, steps, keys);
            if (!gr.end(stream_, err) || !gr.launch(stream_, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
            b.dgraphs.emplace(key, std::move(gr));
        }
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("mistral5: the drafter: ") + e.what()};
    }
    cudaMemcpyAsync(b.h_dio + (size_t) (kMaxDrafts + 1) * kRows, b.d_dio + (size_t) (kMaxDrafts + 1) * kRows,
                    (size_t) kMaxDrafts * kRows * 4, cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(b.h_dlp, b.dlp, (size_t) kMaxDrafts * kRows * bk::kLogprobStride * 4, cudaMemcpyDeviceToHost, stream_);
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the drafter failed"};
    if (m_.experts()->failed(err)) return {model::Status::Error, "mistral5: the drafter: " + err};
    // each slot's drafts where its draft_end reads them
    for (int r = 0; r < rows; ++r) {
        Session& s = *ss[(size_t) r];
        for (int j = 0; j < want[(size_t) r]; ++j) {
            s.ds_.io_h[kMaxDrafts + 1 + j] = b.h_dio[(size_t) (kMaxDrafts + 1 + j) * kRows + r];
            s.ds_.lp_h[(size_t) j * bk::kLogprobStride] = b.h_dlp[((size_t) j * kRows + r) * bk::kLogprobStride];
        }
        s.ds_.pending = want[(size_t) r];
    }
    return {};
}

}  // namespace basalt::models::mistral5

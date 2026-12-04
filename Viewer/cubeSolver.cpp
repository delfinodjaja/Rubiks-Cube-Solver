#pragma once
#include <onnxruntime_cxx_api.h>
#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>
// Requires rubik.hpp to be included before this file.

class CubeSolverNet {
public:
    static constexpr int NUM_ACTIONS = 12;
    static constexpr int NONE_ACTION = 12;

    struct Result {
        int  action = 0;
        bool solved = false;
        std::vector<int> path;   // solution, or best beam's path if unsolved
    };

    explicit CubeSolverNet(const ORTCHAR_T* model_path)
        : env_(ORT_LOGGING_LEVEL_WARNING, "cube"),
          session_(env_, model_path, Ort::SessionOptions{}),
          mem_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {}

    static uint64_t hash_state(const std::vector<int>& s) {
        uint64_t h = 1469598103934665603ULL;   // FNV-1a
        for (int v : s) { h ^= (uint64_t)(v + 1); h *= 1099511628211ULL; }
        return h;
    }

    // Beam search with a closed set: a state is admitted at most once, so no beam
    // path can contain a cycle. visited_seed = states the real cube already visited.
    Result beam_search(const Rubik& start, int beam_width = 8, int move_cap = 40,
                       const std::unordered_set<uint64_t>* visited_seed = nullptr) {
        const std::vector<std::string>& names = Rubik::actionNames();

        struct Beam { Rubik cube; std::vector<int> path; };
        struct Cand { float score; int beam; int act; Rubik cube; };

        if (start.isSolved()) return {0, true, {}};

        std::unordered_set<uint64_t> closed;
        if (visited_seed) closed = *visited_seed;
        closed.insert(hash_state(start.getStateVector()));

        std::vector<Beam> beams;
        beams.push_back({start, {}});

        for (int step = 0; step < move_cap; ++step) {
            std::vector<std::vector<int>> raws;
            raws.reserve(beams.size());
            for (auto& b : beams) raws.push_back(b.cube.getStateVector());
            std::vector<float> q = forward_raw(raws, NONE_ACTION);   // [nb * 12]

            std::vector<Cand> cands;
            cands.reserve(beams.size() * NUM_ACTIONS);
            for (size_t b = 0; b < beams.size(); ++b) {
                for (int a = 0; a < NUM_ACTIONS; ++a) {
                    Rubik next = beams[b].cube;
                    next.applyMoveName(names[a]);
                    if (next.isSolved()) {
                        Result r;
                        r.path = beams[b].path;
                        r.path.push_back(a);
                        r.action = r.path.front();
                        r.solved = true;
                        return r;
                    }
                    cands.push_back({q[b * NUM_ACTIONS + a], (int)b, a, std::move(next)});
                }
            }

            // sort only the top part; extra slack because duplicates get skipped
            size_t keep = std::min(cands.size(), (size_t)beam_width * 4);
            std::partial_sort(cands.begin(), cands.begin() + keep, cands.end(),
                              [](const Cand& x, const Cand& y) { return x.score > y.score; });
            cands.resize(keep);

            std::vector<Beam> next_beams;
            for (auto& c : cands) {
                if ((int)next_beams.size() >= beam_width) break;
                if (!closed.insert(hash_state(c.cube.getStateVector())).second) continue;
                Beam nb{std::move(c.cube), beams[c.beam].path};
                nb.path.push_back(c.act);
                next_beams.push_back(std::move(nb));
            }
            if (next_beams.empty()) break;   // everything reachable already visited
            beams = std::move(next_beams);
        }

        Result r;
        r.path   = beams.front().path;       // best-first order
        r.action = r.path.empty() ? 0 : r.path.front();
        return r;
    }

private:
    std::vector<float> forward_raw(const std::vector<std::vector<int>>& raws, int last_action) {
        const int64_t nb = (int64_t)raws.size();
        std::vector<int64_t> cid(nb * 8), cori(nb * 8), eid(nb * 12), eori(nb * 12);
        std::vector<int64_t> last(nb, last_action);

        for (int64_t b = 0; b < nb; ++b) {
            const auto& raw = raws[b];
            for (int i = 0; i < 8; ++i)  { cid[b*8 + i]  = raw[2*i];      cori[b*8 + i]  = raw[2*i + 1]; }
            for (int i = 0; i < 12; ++i) { eid[b*12 + i] = raw[16 + 2*i]; eori[b*12 + i] = raw[17 + 2*i]; }
        }

        int64_t s8[]  = {nb, 8};
        int64_t s12[] = {nb, 12};
        int64_t s1[]  = {nb};

        Ort::Value inputs[5] = {
            Ort::Value::CreateTensor<int64_t>(mem_, cid.data(),  cid.size(),  s8,  2),
            Ort::Value::CreateTensor<int64_t>(mem_, cori.data(), cori.size(), s8,  2),
            Ort::Value::CreateTensor<int64_t>(mem_, eid.data(),  eid.size(),  s12, 2),
            Ort::Value::CreateTensor<int64_t>(mem_, eori.data(), eori.size(), s12, 2),
            Ort::Value::CreateTensor<int64_t>(mem_, last.data(), last.size(), s1,  1),
        };
        const char* in_names[]  = {"corner_ids", "corner_orients", "edge_ids", "edge_orients", "last_action"};
        const char* out_names[] = {"q_values"};

        auto out = session_.Run(Ort::RunOptions{nullptr}, in_names, inputs, 5, out_names, 1);
        const float* q = out[0].GetTensorData<float>();
        return std::vector<float>(q, q + nb * NUM_ACTIONS);
    }

    Ort::Env env_;
    Ort::Session session_;
    Ort::MemoryInfo mem_;
};

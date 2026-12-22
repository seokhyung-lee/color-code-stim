#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "pymatching/sparse_blossom/driver/mwpm_decoding.h"
#include "pymatching/sparse_blossom/driver/user_graph.h"

namespace {
struct Solver {
    pm::Mwpm mwpm;
    std::vector<uint64_t> events;
};

// Report exceptions without allocating memory or retaining pointers to what().
void report_error(char *error, size_t capacity) noexcept {
    try {
        throw;
    } catch (const std::exception &e) {
        std::snprintf(error, capacity, "%s", e.what());
    } catch (...) {
        std::snprintf(error, capacity, "Unknown PyMatching exception");
    }
}
}  // namespace

extern "C" Solver *ccs_matching_new(
    size_t nodes, size_t count, const int32_t (*columns)[2], const double *weights,
    bool track, char *error, size_t capacity) noexcept {
    try {
        // Same construction order and explicit boundary as from_check_matrix.
        pm::UserGraph graph(nodes, track ? count : 0);
        std::vector<size_t> ids;
        for (size_t i = 0; i < count; ++i) {
            const auto &[a, b] = columns[i];
            if (a == -1) continue;
            if (!std::isfinite(weights[i])) {
                throw std::invalid_argument("Non-finite matching weight");
            }
            if (track) ids.assign(1, i);
            graph.add_or_merge_edge(a, b == -1 ? nodes : static_cast<size_t>(b),
                                    ids, weights[i], -1, pm::SMALLEST_WEIGHT);
        }
        if (graph.nodes.size() > nodes) graph.set_boundary({nodes});
        // Prevent an overflow before PyMatching rounds weights to integers.
        if (!std::isfinite(2 * graph.get_edge_weight_normalising_constant(pm::NUM_DISTINCT_WEIGHTS))) {
            throw std::invalid_argument("Matching weight scale overflow");
        }
        return new Solver{graph.to_mwpm(pm::NUM_DISTINCT_WEIGHTS, false), {}};
    } catch (...) {
        report_error(error, capacity);
        return nullptr;
    }
}

extern "C" bool ccs_matching_decode(
    Solver *solver, const uint64_t *events, size_t count, uint8_t *out,
    double *weight, char *error, size_t capacity) noexcept {
    try {
        auto &mwpm = solver->mwpm;
        auto &shot = solver->events;
        shot.clear();
        if (count) shot.assign(events, events + count);
        // Match the dense Python scan order. Repeated events cannot describe a binary shot.
        if (!std::is_sorted(shot.begin(), shot.end())) std::sort(shot.begin(), shot.end());
        if (std::adjacent_find(shot.begin(), shot.end()) != shot.end()) {
            throw std::invalid_argument("Duplicate detection event");
        }
        pm::total_weight_int solution = 0;
        pm::decode_detection_events(mwpm, shot, out, solution, false);
        *weight = static_cast<double>(solution) / mwpm.flooder.graph.normalising_constant;
        return true;
    } catch (...) {
        report_error(error, capacity);
        return false;
    }
}

extern "C" void ccs_matching_free(Solver *solver) noexcept {
    delete solver;
}

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

#include <bp.hpp>

namespace {
using namespace ldpc::bp;

// The matrix must outlive the decoder, which stores a reference to it.
// All buffers belong to this handle. Rust validates CSR and slice bounds.
struct Handle {
    BpSparse matrix;
    BpDecoder decoder;
    std::vector<uint8_t> syndrome;

    Handle(int checks, int bits, const size_t *indptr, const size_t *indices,
           const double *probabilities, int iterations, int method, int schedule, double scale)
        : matrix(checks, bits, static_cast<int>(indptr[checks])),
          decoder(matrix, std::vector<double>(bits), iterations, static_cast<BpMethod>(method),
                  static_cast<BpSchedule>(schedule), scale, 1, NULL_INT_VECTOR, 0, false, SYNDROME),
          syndrome(checks) {
        // The upstream matrix increments this counter without initializing it.
        matrix.node_count = 0;
        for (int row = 0; row < checks; ++row) {
            for (size_t k = indptr[row]; k < indptr[row + 1]; ++k) {
                matrix.insert_entry(row, static_cast<int>(indices[k]));
            }
        }
        if (bits) {
            std::copy_n(probabilities, bits, decoder.channel_probabilities.begin());
        }
    }

    bool decode(const uint8_t *input, uint8_t *prediction, double *llrs) {
        std::copy_n(input, syndrome.size(), syndrome.begin());
        // Both routines initialize bit messages and overwrite the other messages
        // on the first iteration. The relative schedule also needs a fresh tie order.
        if (decoder.schedule == PARALLEL) {
            decoder.bp_decode_parallel(syndrome);
        } else {
            if (decoder.schedule == SERIAL_RELATIVE) {
                auto &order = decoder.serial_schedule_order;
                std::iota(order.begin(), order.end(), 0);
            }
            decoder.bp_decode_serial(syndrome);
        }
        if (decoder.bit_count) {
            std::copy(decoder.decoding.begin(), decoder.decoding.end(), prediction);
            std::copy(decoder.log_prob_ratios.begin(), decoder.log_prob_ratios.end(), llrs);
        }
        return decoder.converge;
    }
};
} // namespace

extern "C" void *ccs_bp_new(int checks, int bits, const size_t *indptr, const size_t *indices,
                            const double *probabilities, int iterations, int method,
                            int schedule, double scale) noexcept {
    try {
        return new Handle(checks, bits, indptr, indices, probabilities, iterations, method, schedule, scale);
    } catch (...) {
        return nullptr;
    }
}

extern "C" int ccs_bp_decode(void *handle, const uint8_t *input, uint8_t *prediction, double *llrs) noexcept {
    try {
        return static_cast<Handle *>(handle)->decode(input, prediction, llrs);
    } catch (...) {
        return -1;
    }
}

extern "C" void ccs_bp_free(void *handle) noexcept {
    delete static_cast<Handle *>(handle);
}

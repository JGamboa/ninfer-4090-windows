#include "ninfer/ops/linear_fq4.h"

#include <stdexcept>

namespace ninfer::ops {

Fq4Weight fq4_weight(const Weight& weight) {
    if (weight.qtype != QType::FQ4_G256_FP16 || weight.layout != QuantLayout::Fq4RowK256) {
        throw std::invalid_argument("fq4_weight: weight is not FQ4_G256_FP16 Fq4RowK256");
    }
    if (weight.qdata == nullptr || weight.scales == nullptr || weight.n <= 0 || weight.k <= 0 ||
        weight.k % 256 != 0 || weight.n % 16 != 0 || weight.group != 256) {
        throw std::invalid_argument("fq4_weight: invalid planes or geometry (N%16, K%256)");
    }
    return Fq4Weight{weight.qdata, weight.scales, weight.n, weight.k};
}

} // namespace ninfer::ops

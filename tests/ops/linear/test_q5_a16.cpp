#include "ops/linear/linear_test_common.h"

#include <array>
#include <exception>
#include <iostream>
#include <vector>

namespace {

using namespace ninfer::test::linear;

constexpr Invocation a16(std::int32_t t) { return {t}; }

constexpr Invocation convenience(std::int32_t t) { return {t, CallForm::A16Convenience}; }

// Same public Op, replayed through a captured CUDA graph and verified twice against the FP64
// oracle (the second replay negates the activation), so the route is checked in the mode the
// engine actually runs it in. Used here for the routes this batch introduced or re-bounded.
constexpr Invocation graph(std::int32_t t) {
    return {t, CallForm::Policy, ninfer::ops::LinearPolicy::A16Only, true};
}

int q5_a16_conformance() {
    int failures = 0;

    // The lists cover both sides of every route boundary the shape tables declare: the
    // narrow-column tiles end at 48/160/512 here, at 11/112 for the k5120 row geometries and at
    // 15/112/256 for the 5120-row ones. The 1280/1281 pair is the restored wide route after the
    // r32c128 one-wave bound.
    constexpr std::array kN1024K5120{
        convenience(1), graph(1), a16(4),    a16(5),      a16(16),    graph(17),
        a16(48),        a16(49),  a16(160),  a16(161),    graph(512), a16(513),
        a16(640),       a16(128), a16(1280), graph(1281), a16(1282),
    };
    failures += run_shape("Q5_A16", ActivationCompute::A16, make_q5_g64_fp16_weight,
                          {1024, 5120, 151U, Comparison::Full, true, kN1024K5120});

    constexpr std::array kN6144K5120{
        graph(1),
        a16(2),
        a16(3),
        a16(4),
        a16(5),
        a16(6),
        Invocation{4, CallForm::Policy, ninfer::ops::LinearPolicy::A16Only, true},
        Invocation{6, CallForm::Policy, ninfer::ops::LinearPolicy::A16Only, true},
        a16(7),
        a16(11),
        graph(12),
        a16(24),
        a16(25),
        a16(64),
        a16(65),
        a16(112),
        a16(113),
        a16(128),
        graph(1024),
    };
    failures += run_shape("Q5_A16", ActivationCompute::A16, make_q5_g64_fp16_weight,
                          {6144, 5120, 157U, Comparison::Sampled, false, kN6144K5120});

    constexpr std::array kN7168K5120{
        graph(1),
        a16(2),
        a16(3),
        a16(4),
        a16(5),
        a16(6),
        Invocation{4, CallForm::Policy, ninfer::ops::LinearPolicy::A16Only, true},
        Invocation{6, CallForm::Policy, ninfer::ops::LinearPolicy::A16Only, true},
        a16(7),
        a16(11),
        graph(12),
        a16(16),
        a16(17),
        a16(112),
        a16(113),
        a16(128),
        graph(1024),
    };
    failures += run_shape("Q5_A16", ActivationCompute::A16, make_q5_g64_fp16_weight,
                          {7168, 5120, 163U, Comparison::Sampled, false, kN7168K5120});

    // Q5 MTP layer parents: the packed Q/K/gate/V [14336,5120] and gate/up [34816,5120]. Full
    // output at the decode extents (one and three draft columns, the capacity tiers), sampled
    // across every other route boundary of the tables.
    constexpr std::array kQ5MtpFull{
        graph(1), a16(2), graph(3), a16(4), a16(5), graph(6), a16(7), a16(11), a16(12),
    };
    constexpr std::array kQ5MtpBulk{
        a16(16), graph(24), a16(112), a16(113), graph(128), a16(512), a16(1024),
    };
    failures += run_shape("Q5_A16", ActivationCompute::A16, make_q5_g64_fp16_weight,
                          {14336, 5120, 187U, Comparison::Full, true, kQ5MtpFull});
    failures += run_shape("Q5_A16", ActivationCompute::A16, make_q5_g64_fp16_weight,
                          {14336, 5120, 187U, Comparison::Sampled, false, kQ5MtpBulk});
    failures += run_shape("Q5_A16", ActivationCompute::A16, make_q5_g64_fp16_weight,
                          {34816, 5120, 191U, Comparison::Full, true, kQ5MtpFull});
    failures += run_shape("Q5_A16", ActivationCompute::A16, make_q5_g64_fp16_weight,
                          {34816, 5120, 191U, Comparison::Sampled, false, kQ5MtpBulk});

    constexpr std::array kN5120K6144{
        graph(1),
        a16(2),
        a16(3),
        a16(4),
        a16(5),
        a16(6),
        Invocation{4, CallForm::Policy, ninfer::ops::LinearPolicy::A16Only, true},
        Invocation{6, CallForm::Policy, ninfer::ops::LinearPolicy::A16Only, true},
        a16(7),
        a16(15),
        graph(16),
        a16(24),
        a16(25),
        a16(112),
        a16(113),
        graph(128),
        a16(256),
        a16(257),
        a16(1024),
    };
    failures += run_shape("Q5_A16", ActivationCompute::A16, make_q5_g64_fp16_weight,
                          {5120, 6144, 167U, Comparison::Sampled, false, kN5120K6144});

    constexpr std::array kN5120K17408{
        graph(1),
        a16(2),
        a16(3),
        a16(4),
        a16(5),
        a16(6),
        Invocation{4, CallForm::Policy, ninfer::ops::LinearPolicy::A16Only, true},
        Invocation{6, CallForm::Policy, ninfer::ops::LinearPolicy::A16Only, true},
        a16(7),
        a16(15),
        graph(16),
        a16(24),
        a16(25),
        a16(112),
        a16(113),
        graph(128),
        a16(256),
        a16(257),
        a16(1024),
    };
    failures += run_shape("Q5_A16", ActivationCompute::A16, make_q5_g64_fp16_weight,
                          {5120, 17408, 173U, Comparison::Sampled, false, kN5120K17408});

    constexpr std::array kN1152K1152{
        a16(4),   a16(76),   a16(80),   a16(636),  a16(640),  a16(700),    a16(704),
        a16(708), a16(828),  a16(832),  a16(836),  a16(896),  a16(900),    a16(960),
        a16(964), a16(1024), a16(1028), a16(1088), a16(1092), a16(131072),
    };
    failures += run_shape("Q5_A16", ActivationCompute::A16, make_q5_g64_fp16_weight,
                          {1152, 1152, 179U, Comparison::Sampled, false, kN1152K1152});

    constexpr std::array kN1152K4304{
        a16(4), a16(120), a16(124), a16(1148), a16(1152), a16(131072),
    };
    failures += run_shape("Q5_A16", ActivationCompute::A16, make_q5_g64_fp16_weight,
                          {1152, 4304, 181U, Comparison::Sampled, false, kN1152K4304});

    // Qwen4 H=2048 dense projections (GDN input parent and its row segments, attention input
    // parent and its segments, output): every column count of the speculative verify range
    // (1..64) plus the route boundaries of select_q5_dense and a prefill chunk.
    std::vector<Invocation> dense;
    for (std::int32_t t = 1; t <= 64; ++t) dense.push_back(a16(t));
    for (const std::int32_t t : {65, 111, 112, 113, 127, 128, 129, 192, 193, 1024}) {
        dense.push_back(a16(t));
    }
    dense.push_back(graph(1));
    dense.push_back(graph(3));
    dense.push_back(graph(16));
    dense.push_back(graph(64));
    struct DenseShape {
        std::int32_t n, k;
        std::uint32_t seed;
        Comparison comparison;
    };
    for (const DenseShape shape : {DenseShape{12288, 2048, 311U, Comparison::Sampled},
                                   DenseShape{9216, 2048, 313U, Comparison::Sampled},
                                   DenseShape{8192, 2048, 317U, Comparison::Sampled},
                                   DenseShape{4096, 2048, 331U, Comparison::Full},
                                   DenseShape{512, 2048, 337U, Comparison::Full},
                                   DenseShape{2048, 4096, 347U, Comparison::Full},
                                   // Qwen3.5-4B (H=2560).
                                   DenseShape{9216, 2560, 353U, Comparison::Sampled},
                                   DenseShape{8192, 2560, 359U, Comparison::Sampled},
                                   DenseShape{4096, 2560, 367U, Comparison::Full},
                                   DenseShape{1024, 2560, 373U, Comparison::Full},
                                   DenseShape{2560, 4096, 379U, Comparison::Full},
                                   DenseShape{2560, 9216, 383U, Comparison::Sampled},
                                   // The DFlash feature projection of Qwen3.5-4B.
                                   DenseShape{2560, 20480, 389U, Comparison::Sampled}}) {
        failures += run_shape("Q5_A16", ActivationCompute::A16, make_q5_g64_fp16_weight,
                              {shape.n, shape.k, shape.seed, shape.comparison, false, dense});
    }

    return failures;
}

} // namespace

int main() {
    if (!ninfer::test::linear::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    try {
        const int failures = q5_a16_conformance();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " Q5_A16 Linear\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "Q5_A16 Linear: " << error.what() << '\n';
        return 1;
    }
}

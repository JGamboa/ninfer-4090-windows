#include "artifact/binder.h"
#include "artifact/reader.h"
#include "artifact/fixture.h"
#include "artifact/formats.h"
#include "core/weight_view.h"

#include <algorithm>
#include <array>
#include <bit>
#include <iostream>

namespace {

using namespace ninfer;
using namespace ninfer::artifact;
using namespace ninfer::test::artifact_fixture;

void file_set_and_bindings() {
    Fixture fixture;
    fixture.write(true);
    Reader reader(fixture.entry);
    const auto bytes = reader.read_object(reader.find("q5"));
    require(bytes.size() == 528 &&
                std::equal(bytes.begin(), bytes.end(), fixture.payload.begin() + 256),
            "cross-file parent bytes changed");
    require(reader.read_range(1344, 0).empty(), "empty terminal range failed");
    {
        // A mapped object is the file bytes themselves; read_object is the independent oracle.
        const auto handle = reader.find("divisors");
        const auto expected = reader.read_object(handle);
        const auto region   = reader.map_object(handle);
        require(region.bytes() == expected.size() && region.data() != nullptr &&
                    std::equal(expected.begin(), expected.end(), region.data()),
                "mapped object bytes differ from the file bytes");
        rejects([&] { (void)reader.map_object(reader.find("q5")); },
                "an object spanning two files was mapped");
    }
    rejects([&] { (void)reader.read_range(1344, 1); }, "out-of-range read accepted");
    rejects([&] { (void)reader.geometry(reader.find("unused")); },
            "unknown selected encoding accepted");
    rejects([&] { (void)reader.read_range(1280, 64); }, "required missing part accepted");

    Binder binder(reader);
    const auto full = binder.parameter("matrix", {2, 130});
    const auto row  = binder.parameter("row", {1, 130});
    require(full.binding.parts[0].object == row.binding.parts[0].object, "shared parent lost");
    rejects([&] { (void)binder.parameter("matrix", {1, 260}); },
            "whole-object shape was silently reshaped");
    const auto reshaped = binder.parameter("row", {130});
    require(reshaped.binding.elements == 130, "Part reshape changed logical elements");
    const auto context =
        binder.values(binder.use("row", "context").auxiliaries.at("input_divisor"));
    const auto query = binder.values(binder.use("row", "query").auxiliaries.at("input_divisor"));
    require(std::bit_cast<std::uint32_t>(query.scalar_f32()) == 0x40000000 &&
                std::bit_cast<std::uint32_t>(context.scalar_f32()) == 0x40400000,
            "Use values were mixed");
    require(binder.use("row", "query").activation_policy == ActivationPolicy::AllowA4 &&
                binder.use("row", "context").activation_policy == ActivationPolicy::AllowA8,
            "Use policy changed");
    (void)binder.resource("text", "tokenizer.json");
    auto plan = std::move(binder).finish();
    require(plan.device_objects.size() == 1 && plan.device_capacity_bytes == 528 &&
                plan.host_objects.size() == 1,
            "selected parent deduplication or residency failed");
}

void geometry_and_views() {
    const std::array<std::uint16_t, 12> direct_words{
        0, 0x8000, 0x3f80, 0x4000, 0x4040, 0x4080, 0x40a0, 0x40c0, 0x40e0, 0x4100, 0x4110, 0x4120};
    const auto* direct_bytes = reinterpret_cast<const std::byte*>(direct_words.data());
    const WeightParent direct_parent{weight_geometry(QType::BF16, QuantLayout::Contiguous,
                                                     std::array<std::uint64_t, 3>{2, 2, 3}),
                                     direct_bytes};
    const WeightView direct_view{{2, 3}, {{&direct_parent, 3, 6}, {&direct_parent, 6, 9}}};
    const auto direct = native_weight(direct_view);
    require(direct.n == 2 && direct.k == 3 && direct.padded_shape[1] == 3 &&
                direct.qdata == direct_bytes + 6 && direct.payload == direct_bytes &&
                direct.payload_bytes == sizeof(direct_words),
            "Direct reshape lost its logical shape, element offset or owning parent");
    Fixture fixture;
    WeightParent parent{weight_geometry(QType::Q5_G64_FP16, QuantLayout::RowSplit,
                                        std::array<std::uint64_t, 2>{2, 130}),
                        fixture.payload.data() + 256};
    const WeightView row{{1, 130}, {{&parent, 130, 260}}};
    const auto planes = weight_row_planes(row.parts.front());
    require(parent.geometry.bytes == 528 && planes.codes == parent.data + 128 &&
                planes.high == parent.data + 288 && planes.scales == parent.data + 520,
            "Q5 view was interpreted as a standalone payload");
    const auto weight = native_weight(row);
    rejects<std::invalid_argument>([&] { (void)native_weight(WeightView{{2, 65}, row.parts}); },
                                   "quantized view changed K without preserving encoding groups");
    require(weight.qdata == planes.codes && weight.qhigh == planes.high &&
                weight.scales == planes.scales,
            "native RowSplit view lost its planes");
    require(std::to_integer<int>(planes.codes[0]) == 0x52 &&
                std::to_integer<int>(planes.scales[1]) == 0x40,
            "row view selected the wrong represented values");

    std::vector<std::byte> fp8(16896);
    WeightParent fp8_parent{weight_geometry(QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale,
                                            std::array<std::uint64_t, 2>{256, 64}),
                            fp8.data()};
    WeightView fp8_rows{{128, 64}, {{&fp8_parent, 0, 128 * 64}}};
    require(weight_row_planes(fp8_rows.parts.front()).scales == fp8.data() + 16384,
            "FP8 view recomputed the parent scale base");
    rejects<std::invalid_argument>([&] { (void)native_weight(fp8_rows); },
                                   "complete-parent ABI accepted an FP8 submatrix");

    std::vector<std::byte> nvfp4(4612);
    WeightParent nv_parent{weight_geometry(QType::NVFP4, QuantLayout::BlockScaleK16M128x4,
                                           std::array<std::uint64_t, 2>{128, 64}),
                           nvfp4.data(), 2.0F};
    require(weight_scale_offset(nv_parent.geometry, 31, 0) == 4096 + 496 &&
                weight_scale_offset(nv_parent.geometry, 32, 0) == 4096 + 4,
            "NVFP4 parent swizzle origin was lost");
    const auto nv_rows = weight_row_planes({&nv_parent, 31 * 64, 33 * 64});
    require(nv_rows.swizzled_scales && nv_rows.row_begin == 31 &&
                nv_rows.scales == nvfp4.data() + 4096,
            "NVFP4 submatrix lost its parent coordinates");
    const WeightView complete{{128, 64}, {{&nv_parent, 0, 128 * 64}}};
    const auto query   = native_weight(complete, 3.0F);
    const auto context = native_weight(complete, 4.0F);
    require(query.weight_scale_divisor == 2 && query.input_scale_divisor == 3 &&
                context.input_scale_divisor == 4 && nv_parent.weight_scale_divisor == 2,
            "per-use native parameters changed the parent");
}

void ternary_geometry_and_row_views() {
    rejects<std::invalid_argument>(
        [] {
            (void)weight_geometry(QType::T5_G128_FP16, QuantLayout::TernaryRowK128,
                                  std::array<std::uint64_t, 2>{1, 192});
        },
        "ternary layout accepted K that is not a multiple of 128");
    rejects<std::invalid_argument>(
        [] {
            (void)weight_geometry(QType::T5_G128_FP16, QuantLayout::RowSplit,
                                  std::array<std::uint64_t, 2>{1, 128});
        },
        "RowSplit accepted the ternary format");
    rejects<std::invalid_argument>(
        [] {
            (void)weight_geometry(QType::Q8_G32_FP16, QuantLayout::TernaryRowK128,
                                  std::array<std::uint64_t, 2>{1, 128});
        },
        "ternary layout accepted a grouped integer format");
    // 13-byte base-3 units per 64 columns, then the FP16 scale plane (sizes from the Python writer,
    // tools/artifact/layouts.py ternary_geometry).
    const std::array<std::pair<std::array<std::uint64_t, 2>, std::uint64_t>, 6> t5_sizes{{
        {{3, 256}, 268},
        {{16384, 5120}, 18350080},
        {{5120, 6144}, 6881280},
        {{14336, 5120}, 16056320},
        {{34816, 5120}, 38993920},
        {{5120, 17408}, 19496960},
    }};
    for (const auto& [shape, bytes] : t5_sizes) {
        const auto geometry = weight_geometry(QType::T5_G128_FP16, QuantLayout::TernaryRowK128, shape);
        require(geometry.bytes == bytes && geometry.code_bytes_per_row == shape[1] / 64 * 13,
                "t5 geometry differs from the Python writer");
    }
    require(artifact::parse_format("t5_g128_fp16") == QType::T5_G128_FP16 &&
                artifact::parse_layout("ternary_row_k128_v1") == QuantLayout::TernaryRowK128 &&
                artifact::format_name(QType::T5_G128_FP16) == "t5_g128_fp16",
            "ternary spellings are not registered");

    std::vector<std::byte> payload(268);
    const WeightParent parent{weight_geometry(QType::T5_G128_FP16, QuantLayout::TernaryRowK128,
                                              std::array<std::uint64_t, 2>{3, 256}),
                              payload.data()};
    const WeightView rows{{2, 256}, {{&parent, 256, 768}}};
    const auto weight = native_weight(rows);
    require(weight.qtype == QType::T5_G128_FP16 && weight.layout == QuantLayout::TernaryRowK128 &&
                weight.n == 2 && weight.k == 256 && weight.padded_shape[1] == 256 &&
                weight.qdata == payload.data() + 52 && weight.qhigh == nullptr &&
                weight.scales == payload.data() + 256 + 4 && weight.group == 128 &&
                weight.scale_dtype == DType::FP16 && weight.scale_ne[0] == 2 &&
                weight.scale_ne[1] == 2 && weight.scale_nb[1] == 4,
            "ternary row view lost its code or scale planes");
}

void iq4_nl_geometry_and_row_views() {
    rejects<std::invalid_argument>(
        [] {
            (void)weight_geometry(QType::IQ4_NL_G32_FP16, QuantLayout::Iq4NlRow,
                                  std::array<std::uint64_t, 2>{1, 48});
        },
        "IQ4_NL layout accepted K that is not a multiple of 32");
    rejects<std::invalid_argument>(
        [] {
            (void)weight_geometry(QType::Q8_G32_FP16, QuantLayout::Iq4NlRow,
                                  std::array<std::uint64_t, 2>{1, 128});
        },
        "IQ4_NL layout accepted a grouped integer format");
    rejects<std::invalid_argument>(
        [] {
            (void)weight_geometry(QType::IQ4_NL_G32_FP16, QuantLayout::RowSplit,
                                  std::array<std::uint64_t, 2>{1, 128});
        },
        "RowSplit accepted the IQ4_NL format");
    // 18-byte blocks per 32 columns and no padding (sizes from the Python writer,
    // tools/artifact/layouts.py iq4_nl_geometry): the PLE table shard is 1,250,028 rows of 72 bytes.
    const std::array<std::pair<std::array<std::uint64_t, 2>, std::uint64_t>, 3> sizes{{
        {{1, 32}, 18},
        {{5, 128}, 360},
        {{1250028, 128}, 90002016},
    }};
    for (const auto& [shape, bytes] : sizes) {
        const auto geometry =
            weight_geometry(QType::IQ4_NL_G32_FP16, QuantLayout::Iq4NlRow, shape);
        require(geometry.bytes == bytes && geometry.code_bytes_per_row == shape[1] / 32 * 18 &&
                    geometry.scale_bytes == 0 && geometry.elements == shape[0] * shape[1],
                "IQ4_NL geometry differs from the Python writer");
    }
    require(artifact::parse_format("iq4_nl_g32_fp16") == QType::IQ4_NL_G32_FP16 &&
                artifact::parse_layout("iq4_nl_row_v1") == QuantLayout::Iq4NlRow &&
                artifact::format_name(QType::IQ4_NL_G32_FP16) == "iq4_nl_g32_fp16" &&
                artifact::layout_name(QuantLayout::Iq4NlRow) == "iq4_nl_row_v1",
            "IQ4_NL spellings are not registered");
    // A row is one contiguous byte range: a region of whole rows starts at row * row_bytes.
    std::vector<std::byte> payload(5 * 72);
    const WeightParent parent{weight_geometry(QType::IQ4_NL_G32_FP16, QuantLayout::Iq4NlRow,
                                              std::array<std::uint64_t, 2>{5, 128}),
                              payload.data()};
    const auto planes = weight_row_planes({&parent, 2 * 128, 4 * 128});
    require(planes.codes == payload.data() + 2 * 72 && planes.row_count == 2 &&
                planes.code_row_bytes == 72 && planes.scales == nullptr && planes.high == nullptr,
            "IQ4_NL row region does not address its contiguous rows");
    rejects<std::invalid_argument>(
        [&] { (void)native_weight(WeightView{{5, 128}, {{&parent, 0, 5 * 128}}}); },
        "IQ4_NL rows were accepted as a Linear weight");
}

void invalid_directories() {
    Fixture fixture;
    const auto bad = [&](auto mutate) {
        Json root = fixture.root;
        mutate(root);
        rejects([&] { (void)parse_directory(root, "model.ninfer"); }, "invalid directory accepted");
    };
    bad([](Json& root) { root["bindings"]["row"]["parts"][0]["range"] = {129, 261}; });
    bad([](Json& root) { root["uses"].push_back(root["uses"][0]); });
    bad([](Json& root) { root["objects"][1]["offset"] = 4; });
    bad([](Json& root) { root["objects"][2]["id"] = "q5"; });
    bad([](Json& root) { root["files"][1]["path"] = "../other"; });
    bad([](Json& root) { root["files"][1]["payload_bytes"] = 1.5; });
    bad([](Json& root) { root["components"]["text"]["resources"]["tokenizer.json"] = "q5"; });
    rejects([] { (void)parse_json("{\"a\":{\"x\":1,\"x\":2}}", "duplicate"); },
            "duplicate JSON key accepted");
    fixture.write();
    {
        std::fstream file(fixture.entry, std::ios::binary | std::ios::in | std::ios::out);
        file.seekp(7);
        file.put(2);
    }
    rejects([&] { Reader reader(fixture.entry); }, "v2 magic accepted");
    fixture.write();
    {
        std::fstream file(fixture.directory / "weights-second.bin",
                          std::ios::binary | std::ios::in | std::ios::out);
        file.seekp(16);
        file.put(0);
    }
    {
        // Windows readers share files for reading only; close before rewriting the fixture.
        Reader wrong_part(fixture.entry);
        rejects([&] { (void)wrong_part.read_object(wrong_part.find("q5")); },
                "foreign continuation accepted");
    }
    fixture.write();
    Reader shortened(fixture.entry);
#ifdef _WIN32
    // An open Reader denies writers, so the file cannot shrink underneath it.
    rejects<std::filesystem::filesystem_error>(
        [&] {
            std::filesystem::resize_file(fixture.entry,
                                         std::filesystem::file_size(fixture.entry) - 1);
        },
        "an open artifact was truncated by another writer");
#else
    std::filesystem::resize_file(fixture.entry, std::filesystem::file_size(fixture.entry) - 1);
    rejects([&] { (void)shortened.read_range(499, 1); }, "premature EOF accepted");
#endif
}

} // namespace

int main(int argc, char** argv) {
    try {
        file_set_and_bindings();
        geometry_and_views();
        ternary_geometry_and_row_views();
        iq4_nl_geometry_and_row_views();
        invalid_directories();
        // Optional production-writer fixture or explicitly selected real artifact.
        if (argc == 2) {
            Reader reader(argv[1]);
            std::uint64_t bytes = 0;
            for (std::size_t i = 0; i < reader.directory().objects.size(); ++i) {
                reader.validate_object({i});
                bytes =
                    checked_add(bytes, object_bytes(reader.directory().objects[i]), "object bytes");
            }
            std::cout << "v3 objects=" << reader.directory().objects.size() << " bytes=" << bytes
                      << '\n';
        }
        std::cout << "artifact reader and binding checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

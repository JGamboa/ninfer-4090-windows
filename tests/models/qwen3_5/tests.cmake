ninfer_add_test(ninfer_qwen3_5_loading_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_loading_real.cpp"
  LIBRARIES ninfer_model_loading)

ninfer_add_test(ninfer_qwen3_5_loading_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_loading.cpp"
  LIBRARIES ninfer_model_loading)

set_tests_properties(
  ninfer_qwen3_5_loading_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_qwen3_5_frontend_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_frontend.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_model_frontend ninfer_core ninfer::json)

# Manual oracle driver (skips without arguments): encodes a JSON corpus for comparison with HF.
ninfer_add_test(ninfer_qwen3_5_tokenizer_dump
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/tokenizer_dump.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_model_frontend ninfer_core ninfer::json)

set_tests_properties(
  ninfer_qwen3_5_tokenizer_dump
  PROPERTIES SKIP_RETURN_CODE 77)

# Host-only: the n-gram draft pool is header-only and links no library.
ninfer_add_test(ninfer_qwen3_5_ngram_pool_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ngram_pool.cpp")

# Host-only: the n-gram chain and round-width policy is header-only.
ninfer_add_test(ninfer_qwen3_5_ngram_policy_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ngram_policy.cpp")

# Host-only: the DFlash2 round-width policy is header-only.
ninfer_add_test(ninfer_qwen3_5_draft_width_policy_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_draft_width_policy.cpp")

ninfer_add_test(ninfer_qwen3_5_runtime_mechanisms_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_runtime_mechanisms.cpp"
  LIBRARIES ninfer_engine ninfer_core ninfer::json)

ninfer_add_test(ninfer_qwen3_5_state_image_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_state_image.cpp"
  LIBRARIES ninfer_engine ninfer_core)

set_tests_properties(
  ninfer_qwen3_5_state_image_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_qwen3_5_state_image_layout_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_state_image_layout.cpp"
  LIBRARIES ninfer_engine ninfer_core)

ninfer_add_test(ninfer_qwen3_5_context_store_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_context_store.cpp"
  LIBRARIES ninfer_engine ninfer_core)

set_tests_properties(
  ninfer_qwen3_5_context_store_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_qwen3_5_prefix_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_prefix_real.cpp"
  LIBRARIES ninfer_engine)

set_tests_properties(
  ninfer_qwen3_5_prefix_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_qwen3_5_ngram_lossless_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_ngram_lossless_real.cpp"
  LIBRARIES ninfer_engine)

set_tests_properties(
  ninfer_qwen3_5_ngram_lossless_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_qwen4_mtp_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_qwen4_mtp_real.cpp"
  LIBRARIES ninfer_engine)

set_tests_properties(
  ninfer_qwen4_mtp_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_qwen3_5_score_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_score_real.cpp"
  LIBRARIES ninfer_engine)

set_tests_properties(
  ninfer_qwen3_5_score_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_qwen3_5_vision_workspace_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_workspace.cpp"
  LIBRARIES ninfer_model_runtime ninfer_engine)

set_tests_properties(
  ninfer_qwen3_5_vision_workspace_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_qwen3_5_dflash2_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_dflash2_real.cpp"
  LIBRARIES ninfer_engine)

set_tests_properties(
  ninfer_qwen3_5_dflash2_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_qwen3_5_dflash_prefill_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dflash_prefill_real.cpp"
  LIBRARIES ninfer_model_runtime ninfer_model_loading ninfer_core)

set_tests_properties(
  ninfer_qwen3_5_dflash_prefill_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_qwen3_5_moe_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_moe_real.cpp"
  LIBRARIES ninfer_engine)

set_tests_properties(
  ninfer_qwen3_5_moe_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_qwen3_5_dflash_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_dflash_real.cpp"
  LIBRARIES ninfer_engine)

set_tests_properties(
  ninfer_qwen3_5_dflash_real_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_tool_call_parser_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../../test_tool_call_parser.cpp"
  LIBRARIES ninfer_engine ninfer::json)

ninfer_add_test(ninfer_qwen3_5_visual_scatter_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_visual_scatter.cpp"
  LIBRARIES ninfer_engine ninfer_core)

set_tests_properties(
  ninfer_qwen3_5_visual_scatter_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_qwen3_5_prism_loading_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prism_loading.cpp"
  LIBRARIES ninfer_model_loading)

add_test(NAME ninfer_qwen3_5_prism_loading_interop_test
  COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/prism_loading.py"
    $<TARGET_FILE:ninfer_qwen3_5_prism_loading_test>)

set_tests_properties(
  ninfer_qwen3_5_prism_loading_test ninfer_qwen3_5_prism_loading_interop_test
  PROPERTIES SKIP_RETURN_CODE 77)

# Host-only: Qwen4 PLE n-gram hashing and FP8 row gather (no GPU needed).
ninfer_add_test(ninfer_qwen3_5_ple_rows_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ple_rows.cpp"
  LIBRARIES ninfer_model_runtime)

# Qwen4 weight read-ahead lanes: span geometry (host) and the lane lifecycle inside a CUDA Graph.
ninfer_add_test(ninfer_qwen3_5_read_ahead_lanes_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_read_ahead_lanes.cpp"
  LIBRARIES ninfer_model_runtime)

include("${CMAKE_CURRENT_LIST_DIR}/qwen4_state_tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/qwen4_vision_tests.cmake")

# GPU composition of the Qwen4 gated residual and PLE layer against FP64 oracles.
ninfer_add_op_test(ninfer_qwen4_hyper_connection_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qwen4_hyper_connection.cpp"
  LIBRARIES ninfer_model_runtime)

include("${CMAKE_CURRENT_LIST_DIR}/muse_tests.cmake")

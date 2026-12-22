# Muse Glimmer model-side tests (docs/maintainer/muse-glimmer-model.md).
ninfer_add_test(ninfer_muse_config_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_muse_config.cpp"
  LIBRARIES ninfer_engine ninfer_core ninfer::json)

ninfer_add_test(ninfer_muse_state_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_muse_state.cpp"
  LIBRARIES ninfer_engine ninfer_core ninfer::json)

# The layer composition is qualified against a naive host oracle; it links only Core and Ops.
ninfer_add_op_test(ninfer_muse_layers_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_muse_layers.cpp"
          ${PROJECT_SOURCE_DIR}/src/models/qwen3_5/execution/muse_text.cpp
  LIBRARIES ninfer_ops)

set_tests_properties(ninfer_muse_state_test PROPERTIES SKIP_RETURN_CODE 77)

# End-to-end oracle comparison through the public Engine (skips without artifact and oracle paths).
ninfer_add_test(ninfer_muse_oracle_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_muse_oracle.cpp"
  LIBRARIES ninfer_engine ninfer_model_runtime ninfer_core ninfer::json)
set_tests_properties(ninfer_muse_oracle_test PROPERTIES SKIP_RETURN_CODE 77)

# DFlash2 drafter component: config validation and ring planning (host), artifact binding when
# NINFER_MUSE_DFLASH2_ARTIFACT or the first argument names a converted artifact.
ninfer_add_test(ninfer_muse_dflash2_config_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_muse_dflash2_config.cpp"
  LIBRARIES ninfer_muse_dflash2 ninfer_engine ninfer_core ninfer::json)

# Speculative-vs-plain greedy equivalence and verify-vs-decode logit noise floor through the public
# Engine (skips without NINFER_MUSE_DFLASH2_ARTIFACT or when the GPU cannot hold the engine).
ninfer_add_test(ninfer_muse_spec_equivalence_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_muse_spec_equivalence.cpp"
  LIBRARIES ninfer_engine ninfer_model_runtime ninfer_core ninfer::json
  NEEDS_SOURCE_DIR)
set_tests_properties(ninfer_muse_spec_equivalence_test PROPERTIES SKIP_RETURN_CODE 77)

# Block-sparse global attention across the context cache: the key summaries a selection reads
# agree with the stored keys after prefix reuse, a Host spill, a session file and speculative
# verify blocks; session files do not cross global-attention configurations (skips without
# NINFER_MUSE_ARTIFACT or when the GPU cannot hold the engine).
ninfer_add_test(ninfer_muse_sparse_reuse_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_muse_sparse_reuse.cpp"
  LIBRARIES ninfer_engine ninfer_model_runtime ninfer_core ninfer::json
  NEEDS_SOURCE_DIR)
set_tests_properties(ninfer_muse_sparse_reuse_test PROPERTIES SKIP_RETURN_CODE 77)

# Shared prefixes kept on disk across Engine restarts: same greedy output as resident reuse, and
# fallback to prefill for damaged or foreign files (skips without NINFER_MUSE_DFLASH2_ARTIFACT or
# when the GPU cannot hold the engine; other artifacts and draft backends by argument).
ninfer_add_test(ninfer_saved_prefix_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_saved_prefixes.cpp"
  LIBRARIES ninfer_engine ninfer_core
  NEEDS_SOURCE_DIR)
set_tests_properties(ninfer_saved_prefix_test PROPERTIES SKIP_RETURN_CODE 77)

# A request's tokens do not depend on the lanes whose Prefill steps run between its own (skips
# without NINFER_MUSE_DFLASH2_ARTIFACT).
ninfer_add_test(ninfer_muse_concurrent_prefill_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_muse_concurrent_prefill.cpp"
  LIBRARIES ninfer_engine ninfer_model_runtime ninfer_core ninfer::json
  NEEDS_SOURCE_DIR)
set_tests_properties(ninfer_muse_concurrent_prefill_test PROPERTIES SKIP_RETURN_CODE 77)

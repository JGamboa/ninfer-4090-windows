# Qwen4 request state, KV planes and decode-graph planning. The CUDA tests skip (77) without a
# device after running their layout/accounting checks.
ninfer_add_test(ninfer_qwen4_state_image_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/qwen4_state_image_test.cpp"
  LIBRARIES ninfer_model_runtime ninfer_engine ninfer_core)

ninfer_add_test(ninfer_qwen4_state_kv_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/qwen4_state_kv_test.cpp"
  LIBRARIES ninfer_model_runtime ninfer_engine ninfer_core)

ninfer_add_test(ninfer_qwen4_state_profiles_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/qwen4_state_profiles_test.cpp"
  LIBRARIES ninfer_model_runtime ninfer_engine ninfer_core)

set_tests_properties(
  ninfer_qwen4_state_image_test
  ninfer_qwen4_state_kv_test
  PROPERTIES SKIP_RETURN_CODE 77)

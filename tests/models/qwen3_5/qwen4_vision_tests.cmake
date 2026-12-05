# Qwen4 Vision tower on the real model shapes (needs an artifact with the vision component; see
# tools/qwen4_ref/vision_reference.py). Skips (77) without arguments or a CUDA device.
ninfer_add_test(ninfer_qwen4_vision_tower_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qwen4_vision_tower.cpp"
  LIBRARIES ninfer_model_runtime ninfer_engine ninfer_core)

set_tests_properties(
  ninfer_qwen4_vision_tower_test
  PROPERTIES SKIP_RETURN_CODE 77)

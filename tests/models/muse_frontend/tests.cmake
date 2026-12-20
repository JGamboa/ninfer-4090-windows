# Muse Glimmer frontend tests. Host-only: they link the frontend archive, never the CUDA ops.
# Tests that need the real checkpoint's tokenizer/template exit 77 when it is absent
# (NINFER_MUSE_MODEL_DIR, default E:/LLM/muse-src/int4).
ninfer_add_test(ninfer_muse_tokenizer_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_muse_tokenizer.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_model_frontend ninfer_core ninfer::json)
set_tests_properties(ninfer_muse_tokenizer_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_muse_chat_template_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_muse_chat_template.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_model_frontend ninfer_core ninfer_jinja ninfer::json)
set_tests_properties(ninfer_muse_chat_template_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_muse_output_session_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_muse_output_session.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_model_frontend ninfer_core ninfer::json)
set_tests_properties(ninfer_muse_output_session_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_muse_frontend_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_muse_frontend.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_model_frontend ninfer_core ninfer::json)
set_tests_properties(ninfer_muse_frontend_test PROPERTIES SKIP_RETURN_CODE 77)

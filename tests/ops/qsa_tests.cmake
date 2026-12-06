# Tests of the Qwen4 query-sparse attention (qsa) Op. Owned by the qsa work; tests.cmake includes it.
ninfer_add_op_test(ninfer_qsa_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qsa.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_qsa_hot_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qsa_hot.cpp"
  LIBRARIES ninfer_ops)

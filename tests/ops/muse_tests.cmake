ninfer_add_op_test(ninfer_linear_fq4_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_linear_fq4.cpp"
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_muse_attention_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_muse_attention.cpp"
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_muse_artifact_ops_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_muse_artifact_ops.cpp"
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_muse_sparse_attention_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_muse_sparse_attention.cpp"
  LIBRARIES ninfer_ops)

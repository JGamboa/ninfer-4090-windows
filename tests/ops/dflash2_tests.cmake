ninfer_add_op_test(ninfer_dflash2_dense_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dflash2_dense.cpp"
  LIBRARIES ninfer_ops)
ninfer_add_op_test(ninfer_muse_dflash2_drafter_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_muse_dflash2_drafter.cpp"
  LIBRARIES ninfer_muse_dflash2 ninfer_ops)

target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/muse_attention.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/prepare.cu"
  "${CMAKE_CURRENT_LIST_DIR}/attention.cu"
  "${CMAKE_CURRENT_LIST_DIR}/muse_sparse_attention.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/sparse_attention.cu"
)

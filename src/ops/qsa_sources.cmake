# Sources of the Qwen4 query-sparse attention (qsa) Op. Owned by the qsa work; the shared list includes it.
target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/launcher/qsa.cu"
  "${CMAKE_CURRENT_LIST_DIR}/wrapper/qsa.cpp")

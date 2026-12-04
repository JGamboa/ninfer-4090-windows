target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/bf16_dispatch.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/shapes/n14336_k5120.cu"
  "${CMAKE_CURRENT_LIST_DIR}/shapes/n5120_k6144.cu"
  "${CMAKE_CURRENT_LIST_DIR}/shapes/n256_k5120.cu"
  "${CMAKE_CURRENT_LIST_DIR}/shapes/n256_k8192.cu"
  "${CMAKE_CURRENT_LIST_DIR}/shapes/n8192_k256.cu"
  "${CMAKE_CURRENT_LIST_DIR}/shapes/n4_k8192.cu"
  "${CMAKE_CURRENT_LIST_DIR}/shapes/n8192_k2048.cu"
  "${CMAKE_CURRENT_LIST_DIR}/shapes/n2048_k2048.cu"
  "${CMAKE_CURRENT_LIST_DIR}/shapes/n512_k2048.cu"
  "${CMAKE_CURRENT_LIST_DIR}/shapes/n128_k2048.cu"
)

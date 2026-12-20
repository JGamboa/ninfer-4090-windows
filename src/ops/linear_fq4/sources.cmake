target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/fq4_gemm.cu"
  "${CMAKE_CURRENT_LIST_DIR}/fq4_quantize.cu"
  "${CMAKE_CURRENT_LIST_DIR}/fq4_weight.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/fq4_embed.cu"
  "${CMAKE_CURRENT_LIST_DIR}/linear_fq4.cpp"
)

# Host-resident KV feasibility benchmark: CUDA runtime only, no NInfer libraries.
add_executable(ninfer_host_kv_read_bench "${CMAKE_CURRENT_LIST_DIR}/host_kv_read_bench.cu")
target_link_libraries(ninfer_host_kv_read_bench PRIVATE ${NINFER_CUDART_TARGET})

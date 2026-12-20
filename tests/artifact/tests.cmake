ninfer_add_test(ninfer_artifact_reader_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_reader.cpp"
  LIBRARIES ninfer_artifact)

# Pinned residency needs no injected CUDA failures, so it runs on every platform.
ninfer_add_test(ninfer_artifact_pinned_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_pinned.cpp"
  LIBRARIES ninfer_artifact)
set_tests_properties(ninfer_artifact_pinned_test PROPERTIES SKIP_RETURN_CODE 77)

# Injects CUDA failures through GNU ld --wrap, which the MSVC linker lacks.
if(NOT WIN32)
  ninfer_add_test(ninfer_artifact_materialization_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_materialization.cpp" "${CMAKE_CURRENT_LIST_DIR}/materialization_cuda_errors.cpp"
    LIBRARIES ninfer_artifact)

  target_link_options(ninfer_artifact_materialization_test PRIVATE
    "LINKER:--wrap=cudaMalloc"
    "LINKER:--wrap=cudaMallocHost"
    "LINKER:--wrap=cudaFree"
    "LINKER:--wrap=cudaFreeHost"
    "LINKER:--wrap=cudaEventCreateWithFlags"
    "LINKER:--wrap=cudaEventRecord"
    "LINKER:--wrap=cudaMemcpyAsync"
    "LINKER:--wrap=cudaStreamSynchronize")

  add_test(NAME ninfer_artifact_writer_interop_test
    COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/writer_interop.py"
      $<TARGET_FILE:ninfer_artifact_materialization_test>)

  set_tests_properties(
    ninfer_artifact_writer_interop_test
    PROPERTIES SKIP_RETURN_CODE 77)

  set_tests_properties(
    ninfer_artifact_materialization_test
    PROPERTIES SKIP_RETURN_CODE 77)
endif()

# Muse artifact contract against a converted artifact and its source shards (arguments or the
# NINFER_MUSE_ARTIFACT / NINFER_MUSE_SOURCE environment variables); skips otherwise.
ninfer_add_test(ninfer_muse_artifact_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_muse_artifact.cpp"
  LIBRARIES ninfer_muse_binding)
set_tests_properties(ninfer_muse_artifact_test PROPERTIES SKIP_RETURN_CODE 77)

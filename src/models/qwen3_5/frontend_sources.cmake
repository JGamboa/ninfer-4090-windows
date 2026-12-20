# The frontend is host-only: tokenization, chat templates, prompt layout, media preprocessing and
# output decoding. It is its own archive so frontend tests build and link without the CUDA ops.
add_library(ninfer_model_frontend STATIC
  "${CMAKE_CURRENT_LIST_DIR}/frontend/frontend.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/output_session.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/output_session_common.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/muse_output_session.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/chat_template.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/prompt_layout.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/muse_prompt_layout.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/digest.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/processor.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/media_cache.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/tool_call_parser.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/tokenizer.cpp"
)
ninfer_internal_includes(ninfer_model_frontend)
target_link_libraries(ninfer_model_frontend
  PUBLIC ninfer_core ninfer_artifact ninfer_runtime_support ninfer_text
  PRIVATE ninfer_media_decode ninfer_jinja ninfer::json)
target_link_libraries(ninfer_model_loading PUBLIC ninfer_model_frontend)
target_link_libraries(ninfer_model_runtime PUBLIC ninfer_model_frontend)

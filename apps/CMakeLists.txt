add_executable(ninfer
  cli/main.cpp
  cli/options.cpp)
ninfer_internal_includes(ninfer)
target_link_libraries(ninfer PRIVATE
  ninfer_engine
  ninfer_product_logging
  ninfer_product_prompt_input)

add_executable(ninfer-serve serve/main.cpp)
ninfer_internal_includes(ninfer-serve)
target_link_libraries(ninfer-serve PRIVATE ninfer_serve ninfer_product_logging)

add_executable(ninfer-perplexity
  perplexity/main.cpp
  perplexity/corpus.cpp
  perplexity/evaluation.cpp)
ninfer_internal_includes(ninfer-perplexity)
target_link_libraries(ninfer-perplexity PRIVATE
  ninfer_engine ninfer_product_logging ninfer::json)

add_executable(ninfer-score-export score_export/main.cpp)
ninfer_internal_includes(ninfer-score-export)
target_link_libraries(ninfer-score-export PRIVATE ninfer_engine ninfer::json)

add_executable(ninfer-score-prompts score_prompts/main.cpp)
ninfer_internal_includes(ninfer-score-prompts)
target_link_libraries(ninfer-score-prompts PRIVATE ninfer_engine ninfer::json)

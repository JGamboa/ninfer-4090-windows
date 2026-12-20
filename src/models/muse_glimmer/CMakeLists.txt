# Artifact binding of the Muse Glimmer logical parameters (no execution code).
add_library(ninfer_muse_binding STATIC binding.cpp)
ninfer_internal_includes(ninfer_muse_binding)
target_link_libraries(ninfer_muse_binding PUBLIC ninfer_artifact)

add_subdirectory(dflash2)

# DFlash2 drafter of the Muse Glimmer target: config, artifact binding and execution on the
# generic Ops (no Program or Engine dependency; the Program supplies rings, lanes and workspace).
add_library(ninfer_muse_dflash2 STATIC config.cpp drafter.cpp)
ninfer_internal_includes(ninfer_muse_dflash2)
target_link_libraries(ninfer_muse_dflash2 PUBLIC ninfer_muse_binding ninfer_ops)

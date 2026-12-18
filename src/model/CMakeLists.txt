# qwengine_model: config, safetensors weight loader, per-sequence state, workspace,
# forward composition, CUDA step graphs, and ModelRuntime.
set(QWENGINE_MODEL_SOURCES
  batched_runner.cpp
  config.cpp
  dflash_weights.cpp
  expert_offload.cu
  forward.cpp
  loop_weights.cpp
  runtime.cpp
  state.cpp
  step_graph.cpp
  step_kernels.cu
  vision_runner.cpp
  vision_weights.cpp
  weights.cpp
  workspace.cpp
)

add_library(qwengine_model STATIC ${QWENGINE_MODEL_SOURCES})
qwengine_cuda_target(qwengine_model)
qwengine_internal_includes(qwengine_model)
target_link_libraries(qwengine_model PUBLIC qwengine_core qwengine_io qwengine_kernels spdlog::spdlog)

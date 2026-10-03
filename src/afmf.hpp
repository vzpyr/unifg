#pragma once

#include "unifg.hpp"

namespace unifg {

struct AfmfPipelines {
  VkDescriptorSetLayout setLayoutPrepare{VK_NULL_HANDLE};
  VkDescriptorSetLayout setLayoutPyramid{VK_NULL_HANDLE};
  VkDescriptorSetLayout setLayoutScdHistogram{VK_NULL_HANDLE};
  VkDescriptorSetLayout setLayoutScdDivergence{VK_NULL_HANDLE};
  VkDescriptorSetLayout setLayoutSearch{VK_NULL_HANDLE};
  VkDescriptorSetLayout setLayoutFilter{VK_NULL_HANDLE};
  VkDescriptorSetLayout setLayoutScale{VK_NULL_HANDLE};
  VkDescriptorSetLayout setLayoutInterpolate{VK_NULL_HANDLE};
  VkDescriptorSetLayout setLayoutDownsample{VK_NULL_HANDLE};

  VkPipelineLayout layoutPrepare{VK_NULL_HANDLE};
  VkPipelineLayout layoutPyramid{VK_NULL_HANDLE};
  VkPipelineLayout layoutScdHistogram{VK_NULL_HANDLE};
  VkPipelineLayout layoutScdDivergence{VK_NULL_HANDLE};
  VkPipelineLayout layoutSearch{VK_NULL_HANDLE};
  VkPipelineLayout layoutFilter{VK_NULL_HANDLE};
  VkPipelineLayout layoutScale{VK_NULL_HANDLE};
  VkPipelineLayout layoutInterpolate{VK_NULL_HANDLE};
  VkPipelineLayout layoutDownsample{VK_NULL_HANDLE};

  VkPipeline pipelinePrepare{VK_NULL_HANDLE};
  VkPipeline pipelinePyramid{VK_NULL_HANDLE};
  VkPipeline pipelineScdHistogram{VK_NULL_HANDLE};
  VkPipeline pipelineScdDivergence{VK_NULL_HANDLE};
  VkPipeline pipelineSearch{VK_NULL_HANDLE};
  VkPipeline pipelineFilter{VK_NULL_HANDLE};
  VkPipeline pipelineScale{VK_NULL_HANDLE};
  VkPipeline pipelineInterpolateRgba8{VK_NULL_HANDLE};
  VkPipeline pipelineInterpolateRgba16f{VK_NULL_HANDLE};
  VkPipeline pipelineDownsampleRgba8{VK_NULL_HANDLE};
  VkPipeline pipelineDownsampleRgba16f{VK_NULL_HANDLE};

  uint32_t staticBlockSad{128};

  const Gpu *gpu{nullptr};

  ~AfmfPipelines();
};

[[nodiscard]] std::unique_ptr<AfmfPipelines>
buildAfmfPipelines(const Gpu &gpu, uint32_t staticBlockSad);

[[nodiscard]] std::unique_ptr<SwapContext::Impl>
createAfmfImpl(const Gpu &gpu, const AfmfPipelines &pipelines,
               VkExtent2D extent, VkFormat transportFormat,
               size_t generatedFrames, float flowArg);

} // namespace unifg

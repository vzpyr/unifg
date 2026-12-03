#include "afmf.hpp"
#include "afmf_spirv.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace unifg {
namespace {

constexpr uint32_t afmfLevels = 7U;
constexpr uint32_t afmfScdSlots = 3U;
constexpr uint32_t afmfHistogramBins = 256U;
constexpr uint32_t afmfHistogramsPerDim = 3U;
constexpr uint32_t afmfHistogramShifts = 3U;

struct alignas(16) CbOf {
  int32_t inputLumaResolution[2];
  uint32_t pyramidLevel;
  uint32_t pyramidLevelCount;
  uint32_t frameIndex;
  uint32_t backbufferTransferFunction;
  float minMaxLuminance[2];
};

struct alignas(16) CbSpd {
  uint32_t mips;
  uint32_t numWorkGroups;
  uint32_t workGroupOffset[2];
  uint32_t numWorkGroupsPyramid;
  uint32_t pad[3];
};

struct InterpolatePush {
  int32_t size[2];
  int32_t block;
  int32_t fallback;
  float maxMotion;
  float flowScale;
  float hudThreshold;
};

struct DownsamplePush {
  int32_t size[2];
  int32_t source[2];
};

void checkResult(const Gpu &gpu, const VkResult result, const char *msg) {
  static_cast<void>(gpu);
  if (result != VK_SUCCESS)
    throw VkFailure(result, msg);
}

[[nodiscard]] VkDescriptorSetLayout
createSetLayout(const Gpu &gpu,
                const std::span<const VkDescriptorType> bindings) {
  std::vector<VkDescriptorSetLayoutBinding> b;
  b.reserve(bindings.size());
  for (size_t i = 0; i < bindings.size(); ++i) {
    b.push_back({
        .binding = static_cast<uint32_t>(i),
        .descriptorType = bindings[i],
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
    });
  }
  const VkDescriptorSetLayoutCreateInfo info{
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = static_cast<uint32_t>(b.size()),
      .pBindings = b.data(),
  };
  VkDescriptorSetLayout layout{VK_NULL_HANDLE};
  checkResult(gpu,
              gpu.dfn.CreateDescriptorSetLayout(gpu.device, &info,
                                                VK_NULL_HANDLE, &layout),
              "vkCreateDescriptorSetLayout()");
  return layout;
}

[[nodiscard]] VkPipelineLayout
createPipelineLayout(const Gpu &gpu, const VkDescriptorSetLayout setLayout,
                     const uint32_t pushSize) {
  const VkPushConstantRange push{
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .offset = 0,
      .size = pushSize,
  };
  const VkPipelineLayoutCreateInfo info{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &setLayout,
      .pushConstantRangeCount = pushSize != 0 ? 1U : 0U,
      .pPushConstantRanges = pushSize != 0 ? &push : nullptr,
  };
  VkPipelineLayout layout{VK_NULL_HANDLE};
  checkResult(
      gpu,
      gpu.dfn.CreatePipelineLayout(gpu.device, &info, VK_NULL_HANDLE, &layout),
      "vkCreatePipelineLayout()");
  return layout;
}

[[nodiscard]] VkPipeline
createComputePipeline(const Gpu &gpu, const uint32_t *spirv,
                      const size_t spirvSize, const VkPipelineLayout layout,
                      const VkSpecializationInfo *specialization = nullptr) {
  const VkShaderModuleCreateInfo moduleInfo{
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = spirvSize,
      .pCode = spirv,
  };
  VkShaderModule module{VK_NULL_HANDLE};
  checkResult(gpu,
              gpu.dfn.CreateShaderModule(gpu.device, &moduleInfo,
                                         VK_NULL_HANDLE, &module),
              "vkCreateShaderModule()");

  const VkComputePipelineCreateInfo pipelineInfo{
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage =
          {
              .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
              .stage = VK_SHADER_STAGE_COMPUTE_BIT,
              .module = module,
              .pName = "main",
              .pSpecializationInfo = specialization,
          },
      .layout = layout,
  };
  VkPipeline pipeline{VK_NULL_HANDLE};
  const VkResult result = gpu.dfn.CreateComputePipelines(
      gpu.device, VK_NULL_HANDLE, 1, &pipelineInfo, VK_NULL_HANDLE, &pipeline);
  gpu.dfn.DestroyShaderModule(gpu.device, module, VK_NULL_HANDLE);
  checkResult(gpu, result, "vkCreateComputePipelines()");
  return pipeline;
}

void cmdMemoryBarrier(const Gpu &gpu, const VkCommandBuffer cmd) {
  const VkMemoryBarrier barrier{
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask =
          VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                       VK_ACCESS_TRANSFER_READ_BIT |
                       VK_ACCESS_TRANSFER_WRITE_BIT,
  };
  gpu.dfn.CmdPipelineBarrier(
      cmd,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
      1, &barrier, 0, nullptr, 0, nullptr);
}

struct AfmfImpl final : SwapContext::Impl {
  const Gpu *gpu{nullptr};
  const AfmfPipelines *pipelines{nullptr};
  VkExtent2D extent{};
  VkFormat format{VK_FORMAT_UNDEFINED};
  size_t count{0};
  float flow{1.0F};

  uint32_t flowScale{1};
  uint32_t maxSearchLevels{7};
  uint32_t searchLevels{7};
  uint32_t lateStreak{0};
  uint32_t earlyStreak{0};
  std::chrono::steady_clock::time_point lastFrameTime{};
  double frameTimeEmaMs{0.0};
  VkExtent2D ofExtent{};

  std::pair<Image, Image> sourceImages;
  std::vector<Image> destImages;
  std::optional<Image> colorHalf;

  std::array<std::array<Image, afmfLevels>, 2> luma;
  std::array<std::array<Image, afmfLevels>, 2> opticalFlow;
  Image flowOut;

  Image scdHistogram;
  Image scdPreviousHistogram;
  Image scdTemp;
  Image scdOutput;

  std::array<VkExtent2D, afmfLevels> lumaSizes{};
  std::array<VkExtent2D, afmfLevels> flowSizes{};

  Sampler sampler;
  Buffer ubo;

  DescriptorPool pool;

  std::array<VkDescriptorSet, 2> setDownsample{VK_NULL_HANDLE, VK_NULL_HANDLE};
  std::array<VkDescriptorSet, 2> setPrepare{VK_NULL_HANDLE, VK_NULL_HANDLE};
  std::array<VkDescriptorSet, 2> setPyramid{VK_NULL_HANDLE, VK_NULL_HANDLE};
  std::array<VkDescriptorSet, 2> setScdHistogram{VK_NULL_HANDLE,
                                                 VK_NULL_HANDLE};
  std::array<VkDescriptorSet, 2> setScdDivergence{VK_NULL_HANDLE,
                                                  VK_NULL_HANDLE};
  std::array<std::array<VkDescriptorSet, afmfLevels>, 2> setSearch{};
  std::array<std::array<VkDescriptorSet, afmfLevels>, 2> setFilter{};
  std::array<std::array<VkDescriptorSet, afmfLevels - 1>, 2> setScale{};
  std::array<std::vector<VkDescriptorSet>, 2> setInterpolate;

  TimelineSemaphore syncSemaphore;
  TimelineSemaphore prepassSemaphore;
  CommandBuffer sourceCommand;
  CommandBuffer prepassCommand;
  std::vector<CommandBuffer> computeCommands;
  std::vector<CommandBuffer> generatedCommands;

  AfmfImpl(const Gpu &gpu, const AfmfPipelines &pipelines,
           const VkExtent2D extent, const VkFormat transportFormat,
           const size_t count, const float flowArg)
      : gpu(&gpu), pipelines(&pipelines), extent(extent),
        format(transportFormat == VK_FORMAT_R16G16B16A16_SFLOAT
                   ? VK_FORMAT_R16G16B16A16_SFLOAT
                   : VK_FORMAT_R8G8B8A8_UNORM),
        count(count), flow(flowArg),
        sourceImages{
            Image(gpu, extent,
                  transportFormat == VK_FORMAT_R16G16B16A16_SFLOAT
                      ? VK_FORMAT_R16G16B16A16_SFLOAT
                      : VK_FORMAT_R8G8B8A8_UNORM,
                  VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                      VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT),
            Image(gpu, extent,
                  transportFormat == VK_FORMAT_R16G16B16A16_SFLOAT
                      ? VK_FORMAT_R16G16B16A16_SFLOAT
                      : VK_FORMAT_R8G8B8A8_UNORM,
                  VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                      VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT),
        },
        sampler(gpu, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                VK_COMPARE_OP_ALWAYS, false),
        ubo(gpu, nullptr, 65536, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT),
        pool(gpu,
             DescriptorLimits{
                 .sets = 128,
                 .uniformBuffers = 256,
                 .samplers = 128,
                 .sampledImages = 256,
                 .storageImages = 256,
             }),
        syncSemaphore(gpu, 0), prepassSemaphore(gpu, 0), sourceCommand(gpu),
        prepassCommand(gpu) {
    uint32_t determinedFlowScale = 1;
    if (config().afmfPerformanceMode == AfmfPerformanceMode::Performance)
      determinedFlowScale = 2;
    else if (config().afmfPerformanceMode == AfmfPerformanceMode::Auto &&
             static_cast<uint64_t>(extent.width) * extent.height >=
                 2560ULL * 1440ULL)
      determinedFlowScale = 2;
    if (extent.width / 2 < 64 || extent.height / 2 < 64)
      determinedFlowScale = 1;
    this->flowScale = determinedFlowScale;

    uint32_t determinedSearchLevels = 7;
    if (config().afmfSearchMode == AfmfSearchMode::Standard)
      determinedSearchLevels = 5;
    else if (config().afmfSearchMode == AfmfSearchMode::High)
      determinedSearchLevels = 7;
    this->maxSearchLevels = std::clamp(determinedSearchLevels, 5U, afmfLevels);
    this->searchLevels = this->maxSearchLevels;

    this->ofExtent = {
        .width = (extent.width + this->flowScale - 1U) / this->flowScale,
        .height = (extent.height + this->flowScale - 1U) / this->flowScale,
    };

    if (this->flowScale > 1) {
      this->colorHalf.emplace(gpu, this->ofExtent, this->format,
                              VK_IMAGE_USAGE_STORAGE_BIT |
                                  VK_IMAGE_USAGE_SAMPLED_BIT |
                                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                  VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    }

    for (size_t i = 0; i < count; ++i) {
      this->destImages.emplace_back(gpu, extent, this->format,
                                    VK_IMAGE_USAGE_STORAGE_BIT |
                                        VK_IMAGE_USAGE_SAMPLED_BIT |
                                        VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                        VK_IMAGE_USAGE_TRANSFER_DST_BIT);
      this->computeCommands.emplace_back(gpu);
      this->generatedCommands.emplace_back(gpu);
    }

    for (uint32_t k = 0; k < afmfLevels; ++k) {
      this->lumaSizes[k] = {
          .width = std::max(1U, this->ofExtent.width >> k),
          .height = std::max(1U, this->ofExtent.height >> k),
      };
      if (k == 0) {
        this->flowSizes[0] = {
            .width = (this->ofExtent.width + 7U) / 8U,
            .height = (this->ofExtent.height + 7U) / 8U,
        };
      } else {
        this->flowSizes[k] = {
            .width = (this->flowSizes[k - 1].width + 1U) / 2U,
            .height = (this->flowSizes[k - 1].height + 1U) / 2U,
        };
      }
      for (uint32_t p = 0; p < 2; ++p) {
        this->luma[p][k] =
            Image(gpu, this->lumaSizes[k], VK_FORMAT_R8_UINT,
                  VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                      VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        this->opticalFlow[p][k] =
            Image(gpu, this->flowSizes[k], VK_FORMAT_R16G16_SINT,
                  VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                      VK_IMAGE_USAGE_TRANSFER_DST_BIT);
      }
    }

    this->flowOut =
        Image(gpu, this->flowSizes[0], VK_FORMAT_R16G16_SINT,
              VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                  VK_IMAGE_USAGE_TRANSFER_DST_BIT);

    const VkExtent2D histExtent{
        afmfHistogramBins * afmfHistogramsPerDim * afmfHistogramsPerDim, 1U};
    const VkExtent2D scdExtent{afmfScdSlots, 1U};

    this->scdHistogram =
        Image(gpu, histExtent, VK_FORMAT_R32_UINT,
              VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                  VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    this->scdPreviousHistogram =
        Image(gpu, histExtent, VK_FORMAT_R32_SFLOAT,
              VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                  VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    this->scdTemp =
        Image(gpu, scdExtent, VK_FORMAT_R32_UINT,
              VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                  VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    this->scdOutput =
        Image(gpu, scdExtent, VK_FORMAT_R32_UINT,
              VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                  VK_IMAGE_USAGE_TRANSFER_DST_BIT);

    this->initDescriptorSets();
    this->initImages();
  }

  void initDescriptorSets() {
    for (uint32_t p = 0; p < 2; ++p) {
      const uint32_t q = 1U - p;
      const Image &curSrc =
          p == 0 ? this->sourceImages.first : this->sourceImages.second;
      const Image &prevSrc =
          q == 0 ? this->sourceImages.first : this->sourceImages.second;

      if (this->flowScale > 1) {
        this->setDownsample[p] =
            this->allocateSet(this->pipelines->setLayoutDownsample);
        this->writeCombinedDescriptor(this->setDownsample[p], 0,
                                      curSrc.imageView(),
                                      this->sampler.handle());
        this->writeDescriptor(this->setDownsample[p], 1,
                              VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                              this->colorHalf->imageView());
      }

      this->setPrepare[p] =
          this->allocateSet(this->pipelines->setLayoutPrepare);
      this->writeDescriptor(this->setPrepare[p], 0,
                            VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                            this->flowScale > 1 ? this->colorHalf->imageView()
                                                : curSrc.imageView());
      this->writeDescriptor(this->setPrepare[p], 1,
                            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                            this->luma[p][0].imageView());
      this->writeBufferDescriptor(this->setPrepare[p], 2, this->ubo.handle(), 0,
                                  sizeof(CbOf));

      this->setPyramid[p] =
          this->allocateSet(this->pipelines->setLayoutPyramid);
      for (uint32_t k = 0; k < afmfLevels; ++k)
        this->writeDescriptor(this->setPyramid[p], k,
                              VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                              this->luma[p][k].imageView());
      this->writeBufferDescriptor(this->setPyramid[p], 7, this->ubo.handle(), 0,
                                  sizeof(CbOf));
      this->writeBufferDescriptor(this->setPyramid[p], 8, this->ubo.handle(),
                                  256 * 7, sizeof(CbSpd));

      this->setScdHistogram[p] =
          this->allocateSet(this->pipelines->setLayoutScdHistogram);
      this->writeDescriptor(this->setScdHistogram[p], 0,
                            VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                            this->luma[p][0].imageView());
      this->writeDescriptor(this->setScdHistogram[p], 1,
                            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                            this->scdHistogram.imageView());
      this->writeBufferDescriptor(this->setScdHistogram[p], 2,
                                  this->ubo.handle(), 256 * 8, sizeof(CbOf));

      this->setScdDivergence[p] =
          this->allocateSet(this->pipelines->setLayoutScdDivergence);
      this->writeDescriptor(this->setScdDivergence[p], 0,
                            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                            this->scdHistogram.imageView());
      this->writeDescriptor(this->setScdDivergence[p], 1,
                            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                            this->scdPreviousHistogram.imageView());
      this->writeDescriptor(this->setScdDivergence[p], 2,
                            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                            this->scdTemp.imageView());
      this->writeDescriptor(this->setScdDivergence[p], 3,
                            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                            this->scdOutput.imageView());
      this->writeBufferDescriptor(this->setScdDivergence[p], 4,
                                  this->ubo.handle(), 0, sizeof(CbOf));

      for (uint32_t k = 0; k < afmfLevels; ++k) {
        const uint32_t fa = (p + k) & 1U;
        const uint32_t fb = 1U - fa;

        this->setSearch[p][k] =
            this->allocateSet(this->pipelines->setLayoutSearch);
        this->writeDescriptor(this->setSearch[p][k], 0,
                              VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                              this->luma[p][k].imageView());
        this->writeDescriptor(this->setSearch[p][k], 1,
                              VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                              this->luma[q][k].imageView());
        this->writeDescriptor(this->setSearch[p][k], 2,
                              VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                              this->opticalFlow[fa][k].imageView());
        this->writeDescriptor(this->setSearch[p][k], 3,
                              VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                              this->scdOutput.imageView());
        this->writeBufferDescriptor(this->setSearch[p][k], 4,
                                    this->ubo.handle(), 256 * k, sizeof(CbOf));

        this->setFilter[p][k] =
            this->allocateSet(this->pipelines->setLayoutFilter);
        this->writeDescriptor(this->setFilter[p][k], 0,
                              VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                              this->opticalFlow[fa][k].imageView());
        this->writeDescriptor(this->setFilter[p][k], 1,
                              VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                              k == 0 ? this->flowOut.imageView()
                                     : this->opticalFlow[fb][k].imageView());
        this->writeBufferDescriptor(this->setFilter[p][k], 2,
                                    this->ubo.handle(), 256 * k, sizeof(CbOf));

        if (k > 0) {
          this->setScale[p][k - 1] =
              this->allocateSet(this->pipelines->setLayoutScale);
          this->writeDescriptor(this->setScale[p][k - 1], 0,
                                VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                this->luma[p][k].imageView());
          this->writeDescriptor(this->setScale[p][k - 1], 1,
                                VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                this->luma[q][k].imageView());
          this->writeDescriptor(this->setScale[p][k - 1], 2,
                                VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                this->opticalFlow[fb][k].imageView());
          this->writeDescriptor(this->setScale[p][k - 1], 3,
                                VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                this->opticalFlow[fb][k - 1].imageView());
          this->writeDescriptor(this->setScale[p][k - 1], 4,
                                VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                this->scdOutput.imageView());
          this->writeBufferDescriptor(this->setScale[p][k - 1], 5,
                                      this->ubo.handle(), 256 * k,
                                      sizeof(CbOf));
        }
      }

      this->setInterpolate[p].resize(this->destImages.size());
      for (size_t idx = 0; idx < this->destImages.size(); ++idx) {
        this->setInterpolate[p][idx] =
            this->allocateSet(this->pipelines->setLayoutInterpolate);
        this->writeCombinedDescriptor(this->setInterpolate[p][idx], 0,
                                      prevSrc.imageView(),
                                      this->sampler.handle());
        this->writeCombinedDescriptor(this->setInterpolate[p][idx], 1,
                                      curSrc.imageView(),
                                      this->sampler.handle());
        this->writeDescriptor(this->setInterpolate[p][idx], 2,
                              VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                              this->flowOut.imageView());
        this->writeDescriptor(this->setInterpolate[p][idx], 3,
                              VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                              this->scdOutput.imageView());
        this->writeDescriptor(this->setInterpolate[p][idx], 4,
                              VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                              this->destImages[idx].imageView());
      }
    }
  }

  void initImages() {
    const CommandBuffer cmd(*this->gpu);
    cmd.begin(*this->gpu);

    std::vector<VkImageMemoryBarrier> barriers;
    auto addBarrier = [&](const VkImage img) {
      barriers.push_back(barrier(
          img, VK_ACCESS_NONE,
          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
              VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
          VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL));
    };

    addBarrier(this->sourceImages.first.handle());
    addBarrier(this->sourceImages.second.handle());
    if (this->colorHalf)
      addBarrier(this->colorHalf->handle());
    for (const auto &dest : this->destImages)
      addBarrier(dest.handle());
    for (uint32_t p = 0; p < 2; ++p) {
      for (uint32_t k = 0; k < afmfLevels; ++k) {
        addBarrier(this->luma[p][k].handle());
        addBarrier(this->opticalFlow[p][k].handle());
      }
    }
    addBarrier(this->flowOut.handle());
    addBarrier(this->scdHistogram.handle());
    addBarrier(this->scdPreviousHistogram.handle());
    addBarrier(this->scdTemp.handle());
    addBarrier(this->scdOutput.handle());

    cmd.insertBarriers(*this->gpu, barriers);

    const VkClearColorValue zeroColorFloat{.float32 = {0.0F, 0.0F, 0.0F, 0.0F}};
    const VkClearColorValue zeroColorUint{.uint32 = {0, 0, 0, 0}};
    const VkClearColorValue zeroColorInt{.int32 = {0, 0, 0, 0}};
    const VkImageSubresourceRange range{
        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
        .baseMipLevel = 0,
        .levelCount = 1,
        .baseArrayLayer = 0,
        .layerCount = 1,
    };

    this->gpu->dfn.CmdClearColorImage(
        cmd.handle(), this->sourceImages.first.handle(),
        VK_IMAGE_LAYOUT_GENERAL, &zeroColorFloat, 1, &range);
    this->gpu->dfn.CmdClearColorImage(
        cmd.handle(), this->sourceImages.second.handle(),
        VK_IMAGE_LAYOUT_GENERAL, &zeroColorFloat, 1, &range);
    if (this->colorHalf) {
      this->gpu->dfn.CmdClearColorImage(cmd.handle(), this->colorHalf->handle(),
                                        VK_IMAGE_LAYOUT_GENERAL,
                                        &zeroColorFloat, 1, &range);
    }
    for (const auto &dest : this->destImages) {
      this->gpu->dfn.CmdClearColorImage(cmd.handle(), dest.handle(),
                                        VK_IMAGE_LAYOUT_GENERAL,
                                        &zeroColorFloat, 1, &range);
    }

    this->gpu->dfn.CmdClearColorImage(cmd.handle(), this->scdHistogram.handle(),
                                      VK_IMAGE_LAYOUT_GENERAL, &zeroColorUint,
                                      1, &range);
    this->gpu->dfn.CmdClearColorImage(
        cmd.handle(), this->scdPreviousHistogram.handle(),
        VK_IMAGE_LAYOUT_GENERAL, &zeroColorFloat, 1, &range);
    this->gpu->dfn.CmdClearColorImage(cmd.handle(), this->scdTemp.handle(),
                                      VK_IMAGE_LAYOUT_GENERAL, &zeroColorUint,
                                      1, &range);
    this->gpu->dfn.CmdClearColorImage(cmd.handle(), this->scdOutput.handle(),
                                      VK_IMAGE_LAYOUT_GENERAL, &zeroColorUint,
                                      1, &range);
    this->gpu->dfn.CmdClearColorImage(cmd.handle(), this->flowOut.handle(),
                                      VK_IMAGE_LAYOUT_GENERAL, &zeroColorInt, 1,
                                      &range);

    for (uint32_t p = 0; p < 2; ++p) {
      for (uint32_t k = 0; k < afmfLevels; ++k) {
        this->gpu->dfn.CmdClearColorImage(
            cmd.handle(), this->luma[p][k].handle(), VK_IMAGE_LAYOUT_GENERAL,
            &zeroColorUint, 1, &range);
        this->gpu->dfn.CmdClearColorImage(
            cmd.handle(), this->opticalFlow[p][k].handle(),
            VK_IMAGE_LAYOUT_GENERAL, &zeroColorInt, 1, &range);
      }
    }

    const VkMemoryBarrier memBarrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    this->gpu->dfn.CmdPipelineBarrier(cmd.handle(),
                                      VK_PIPELINE_STAGE_TRANSFER_BIT,
                                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                      1, &memBarrier, 0, nullptr, 0, nullptr);

    cmd.end(*this->gpu);

    Fence fence(*this->gpu);
    cmd.submit(*this->gpu, {}, VK_NULL_HANDLE, 0, {}, VK_NULL_HANDLE, 0,
               fence.handle());
    if (!fence.wait(*this->gpu, UINT64_MAX))
      throw Failure("AFMF image initialization timed out");
  }

  [[nodiscard]] VkDescriptorSet
  allocateSet(const VkDescriptorSetLayout layout) const {
    const VkDescriptorSetAllocateInfo info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = this->pool.handle(),
        .descriptorSetCount = 1,
        .pSetLayouts = &layout,
    };
    VkDescriptorSet set{VK_NULL_HANDLE};
    checkResult(
        *this->gpu,
        this->gpu->dfn.AllocateDescriptorSets(this->gpu->device, &info, &set),
        "vkAllocateDescriptorSets()");
    return set;
  }

  void writeDescriptor(const VkDescriptorSet set, const uint32_t binding,
                       const VkDescriptorType type,
                       const VkImageView view) const {
    const VkDescriptorImageInfo imgInfo{
        .sampler = VK_NULL_HANDLE,
        .imageView = view,
        .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
    };
    const VkWriteDescriptorSet write{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = set,
        .dstBinding = binding,
        .descriptorCount = 1,
        .descriptorType = type,
        .pImageInfo = &imgInfo,
    };
    this->gpu->dfn.UpdateDescriptorSets(this->gpu->device, 1, &write, 0,
                                        VK_NULL_HANDLE);
  }

  void writeCombinedDescriptor(const VkDescriptorSet set,
                               const uint32_t binding, const VkImageView view,
                               const VkSampler smp) const {
    const VkDescriptorImageInfo imgInfo{
        .sampler = smp,
        .imageView = view,
        .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
    };
    const VkWriteDescriptorSet write{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = set,
        .dstBinding = binding,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .pImageInfo = &imgInfo,
    };
    this->gpu->dfn.UpdateDescriptorSets(this->gpu->device, 1, &write, 0,
                                        VK_NULL_HANDLE);
  }

  void writeBufferDescriptor(const VkDescriptorSet set, const uint32_t binding,
                             const VkBuffer buffer, const VkDeviceSize offset,
                             const VkDeviceSize range) const {
    const VkDescriptorBufferInfo bufInfo{
        .buffer = buffer,
        .offset = offset,
        .range = range,
    };
    const VkWriteDescriptorSet write{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = set,
        .dstBinding = binding,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        .pBufferInfo = &bufInfo,
    };
    this->gpu->dfn.UpdateDescriptorSets(this->gpu->device, 1, &write, 0,
                                        VK_NULL_HANDLE);
  }

  void updateConstants(const uint32_t frame) const {
    std::vector<uint8_t> data(65536, 0);
    for (uint32_t k = 0; k < afmfLevels; ++k) {
      const CbOf of{
          .inputLumaResolution = {static_cast<int32_t>(this->ofExtent.width),
                                  static_cast<int32_t>(this->ofExtent.height)},
          .pyramidLevel = k,
          .pyramidLevelCount = this->searchLevels,
          .frameIndex = frame,
          .backbufferTransferFunction = 0,
          .minMaxLuminance = {0.0F, 1.0F},
      };
      std::memcpy(data.data() + 256 * k, &of, sizeof(of));
    }

    const uint32_t tilesX = (this->ofExtent.width - 1U) / 64U + 1U;
    const uint32_t tilesY = (this->ofExtent.height - 1U) / 64U + 1U;
    const CbSpd spd{
        .mips = 6,
        .numWorkGroups = tilesX * tilesY,
        .workGroupOffset = {0, 0},
        .numWorkGroupsPyramid = tilesX * tilesY,
        .pad = {0, 0, 0},
    };
    std::memcpy(data.data() + 256 * 7, &spd, sizeof(spd));

    const CbOf scd{
        .inputLumaResolution = {static_cast<int32_t>(this->lumaSizes[0].width),
                                static_cast<int32_t>(
                                    this->lumaSizes[0].height)},
        .pyramidLevel = 0,
        .pyramidLevelCount = this->searchLevels,
        .frameIndex = frame,
        .backbufferTransferFunction = 0,
        .minMaxLuminance = {0.0F, 1.0F},
    };
    std::memcpy(data.data() + 256 * 8, &scd, sizeof(scd));

    const_cast<Buffer &>(this->ubo).write(*this->gpu, data.data(), data.size());
  }

  void recordPrepass(const uint32_t frame) {
    const uint32_t p = frame & 1U;
    const VkCommandBuffer cmd = this->prepassCommand.handle();

    const auto now = std::chrono::steady_clock::now();
    if (this->lastFrameTime.time_since_epoch().count() != 0) {
      const double deltaMs =
          std::chrono::duration<double, std::milli>(now - this->lastFrameTime)
              .count();
      if (this->frameTimeEmaMs <= 0.0)
        this->frameTimeEmaMs = deltaMs;
      else
        this->frameTimeEmaMs = 0.9 * this->frameTimeEmaMs + 0.1 * deltaMs;
    }
    this->lastFrameTime = now;

    if (config().afmfGovernor && this->maxSearchLevels > 5U &&
        this->frameTimeEmaMs > 0.0) {
      if (this->frameTimeEmaMs > 22.0) {
        this->earlyStreak = 0;
        if (++this->lateStreak >= 15)
          this->searchLevels = 5U;
      } else if (this->frameTimeEmaMs < 16.0) {
        this->lateStreak = 0;
        if (++this->earlyStreak >= 30)
          this->searchLevels = this->maxSearchLevels;
      }
    } else {
      this->searchLevels = this->maxSearchLevels;
      this->lateStreak = 0;
      this->earlyStreak = 0;
    }

    this->prepassCommand.begin(*this->gpu);
    this->updateConstants(frame);

    if (this->flowScale > 1) {
      const VkPipeline downsamplePipeline =
          this->format == VK_FORMAT_R16G16B16A16_SFLOAT
              ? this->pipelines->pipelineDownsampleRgba16f
              : this->pipelines->pipelineDownsampleRgba8;
      const DownsamplePush push{
          .size = {static_cast<int32_t>(this->ofExtent.width),
                   static_cast<int32_t>(this->ofExtent.height)},
          .source = {static_cast<int32_t>(this->extent.width),
                     static_cast<int32_t>(this->extent.height)},
      };
      this->gpu->dfn.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                     downsamplePipeline);
      this->gpu->dfn.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                           this->pipelines->layoutDownsample, 0,
                                           1, &this->setDownsample[p], 0,
                                           nullptr);
      this->gpu->dfn.CmdPushConstants(cmd, this->pipelines->layoutDownsample,
                                      VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                      sizeof(push), &push);
      this->gpu->dfn.CmdDispatch(cmd, (this->ofExtent.width + 7) / 8,
                                 (this->ofExtent.height + 7) / 8, 1);
      cmdMemoryBarrier(*this->gpu, cmd);
    }

    this->gpu->dfn.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                   this->pipelines->pipelinePrepare);
    this->gpu->dfn.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                         this->pipelines->layoutPrepare, 0, 1,
                                         &this->setPrepare[p], 0, nullptr);
    this->gpu->dfn.CmdDispatch(cmd, ((this->ofExtent.width + 1) / 2 + 15) / 16,
                               ((this->ofExtent.height + 1) / 2 + 15) / 16, 1);

    cmdMemoryBarrier(*this->gpu, cmd);

    this->gpu->dfn.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                   this->pipelines->pipelinePyramid);
    this->gpu->dfn.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                         this->pipelines->layoutPyramid, 0, 1,
                                         &this->setPyramid[p], 0, nullptr);
    this->gpu->dfn.CmdDispatch(cmd, (this->ofExtent.width - 1) / 64 + 1,
                               (this->ofExtent.height - 1) / 64 + 1, 1);

    const uint32_t strataWidth =
        (this->lumaSizes[0].width / 4) / afmfHistogramsPerDim;
    this->gpu->dfn.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                   this->pipelines->pipelineScdHistogram);
    this->gpu->dfn.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                         this->pipelines->layoutScdHistogram, 0,
                                         1, &this->setScdHistogram[p], 0,
                                         nullptr);
    this->gpu->dfn.CmdDispatch(cmd, (strataWidth + 31) / 32, 16,
                               afmfHistogramsPerDim * afmfHistogramsPerDim);

    cmdMemoryBarrier(*this->gpu, cmd);

    this->gpu->dfn.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                   this->pipelines->pipelineScdDivergence);
    this->gpu->dfn.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                         this->pipelines->layoutScdDivergence,
                                         0, 1, &this->setScdDivergence[p], 0,
                                         nullptr);
    this->gpu->dfn.CmdDispatch(cmd, afmfHistogramsPerDim * afmfHistogramsPerDim,
                               afmfHistogramShifts, 1);

    cmdMemoryBarrier(*this->gpu, cmd);

    for (uint32_t k = this->searchLevels; k-- > 0;) {
      this->gpu->dfn.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                     this->pipelines->pipelineSearch);
      this->gpu->dfn.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                           this->pipelines->layoutSearch, 0, 1,
                                           &this->setSearch[p][k], 0, nullptr);
      this->gpu->dfn.CmdDispatch(
          cmd, ((this->lumaSizes[k].width + 3) / 4 * 16 + 63) / 64,
          (this->lumaSizes[k].height + 15) / 16, 1);

      cmdMemoryBarrier(*this->gpu, cmd);

      this->gpu->dfn.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                     this->pipelines->pipelineFilter);
      this->gpu->dfn.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                           this->pipelines->layoutFilter, 0, 1,
                                           &this->setFilter[p][k], 0, nullptr);
      this->gpu->dfn.CmdDispatch(cmd, (this->flowSizes[k].width + 15) / 16,
                                 (this->flowSizes[k].height + 3) / 4, 1);

      cmdMemoryBarrier(*this->gpu, cmd);

      if (k > 0) {
        this->gpu->dfn.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                       this->pipelines->pipelineScale);
        this->gpu->dfn.CmdBindDescriptorSets(
            cmd, VK_PIPELINE_BIND_POINT_COMPUTE, this->pipelines->layoutScale,
            0, 1, &this->setScale[p][k - 1], 0, nullptr);
        this->gpu->dfn.CmdDispatch(cmd, (this->flowSizes[k - 1].width + 3) / 4,
                                   (this->flowSizes[k - 1].height + 3) / 4, 1);

        cmdMemoryBarrier(*this->gpu, cmd);
      }
    }

    this->prepassCommand.end(*this->gpu);
  }

  void scheduleFrames(SwapContext &context) override {
    const uint32_t frame = static_cast<uint32_t>(context.frameIndex);
    const uint32_t p = frame & 1U;

    this->recordPrepass(frame);
    this->prepassCommand.submit(
        *this->gpu, {}, this->syncSemaphore.handle(), context.timelineIndex, {},
        this->prepassSemaphore.handle(), context.timelineIndex);

    const VkPipeline interpPipeline =
        this->format == VK_FORMAT_R16G16B16A16_SFLOAT
            ? this->pipelines->pipelineInterpolateRgba16f
            : this->pipelines->pipelineInterpolateRgba8;

    const InterpolatePush push{
        .size = {static_cast<int32_t>(this->extent.width),
                 static_cast<int32_t>(this->extent.height)},
        .block = 8,
        .fallback = config().afmfFastMotion == AfmfFastMotion::Blend ? 1 : 0,
        .maxMotion = 128.0F,
        .flowScale = static_cast<float>(this->flowScale),
        .hudThreshold = config().afmfHudDetection ? (1.0F / 255.0F) : 0.0F,
    };

    for (size_t index = 0; index < context.generatedCount; ++index) {
      CommandBuffer &cmd = this->computeCommands.at(index);
      cmd.begin(*this->gpu);
      this->gpu->dfn.CmdBindPipeline(
          cmd.handle(), VK_PIPELINE_BIND_POINT_COMPUTE, interpPipeline);
      this->gpu->dfn.CmdBindDescriptorSets(
          cmd.handle(), VK_PIPELINE_BIND_POINT_COMPUTE,
          this->pipelines->layoutInterpolate, 0, 1,
          &this->setInterpolate[p][index], 0, nullptr);
      this->gpu->dfn.CmdPushConstants(
          cmd.handle(), this->pipelines->layoutInterpolate,
          VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
      this->gpu->dfn.CmdDispatch(cmd.handle(), (this->extent.width + 7) / 8,
                                 (this->extent.height + 7) / 8, 1);
      cmdMemoryBarrier(*this->gpu, cmd.handle());
      cmd.end(*this->gpu);
      cmd.submit(*this->gpu, {}, this->prepassSemaphore.handle(),
                 context.timelineIndex, {}, this->syncSemaphore.handle(),
                 context.timelineIndex + 1U + index);
    }
  }

  void scheduleFrameHistory(SwapContext &context) override {
    const uint32_t frame = static_cast<uint32_t>(context.frameIndex);
    this->recordPrepass(frame);
    const size_t slot = context.currentSlot();
    this->prepassCommand.submit(
        *this->gpu, {}, this->syncSemaphore.handle(), context.timelineIndex, {},
        this->prepassSemaphore.handle(), context.timelineIndex,
        context.renderFences[slot].handle());
    context.renderFenceInFlight[slot] = true;
  }

  void
  submitSource(SwapContext &context, const VkImage realImage,
               const std::span<const VkSemaphore> waits,
               const VkSemaphore ready, const uint64_t timelineValue,
               const std::function<void(VkCommandBuffer)> &overlay) override {
    Image &target = context.backendFrameIndex % 2 == 0
                        ? this->sourceImages.first
                        : this->sourceImages.second;
    const std::array preBarriers{
        barrier(realImage,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                    VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                VK_ACCESS_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
        barrier(target.handle(), VK_ACCESS_NONE, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
    };
    const std::array postBarriers{
        barrier(realImage, VK_ACCESS_TRANSFER_READ_BIT,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                    VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                    VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_IMAGE_LAYOUT_PRESENT_SRC_KHR),
        barrier(target.handle(), VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                    VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL),
    };

    const VkImageBlit blit{
        .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .srcOffsets = {{0, 0, 0},
                       {static_cast<int32_t>(this->extent.width),
                        static_cast<int32_t>(this->extent.height), 1}},
        .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .dstOffsets = {{0, 0, 0},
                       {static_cast<int32_t>(this->extent.width),
                        static_cast<int32_t>(this->extent.height), 1}},
    };

    this->sourceCommand.begin(*this->gpu);
    this->sourceCommand.insertBarriers(*this->gpu, preBarriers);
    this->gpu->dfn.CmdBlitImage(
        this->sourceCommand.handle(), realImage,
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, target.handle(),
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_NEAREST);
    this->sourceCommand.insertBarriers(*this->gpu, postBarriers);
    if (overlay)
      overlay(this->sourceCommand.handle());
    this->sourceCommand.end(*this->gpu);

    std::vector<VkSemaphore> waitList(waits.begin(), waits.end());
    std::vector<VkSemaphore> signals;
    if (ready != VK_NULL_HANDLE)
      signals.push_back(ready);
    this->sourceCommand.submit(*this->gpu, waitList, VK_NULL_HANDLE, 0, signals,
                               this->syncSemaphore.handle(), timelineValue);
    context.backendFrameIndex++;
  }

  [[nodiscard]] VkSemaphore syncSemaphoreHandle() const override {
    return this->syncSemaphore.handle();
  }

  void submitGenerated(
      SwapContext &context, const size_t index, const VkImage swapImage,
      const size_t framebufferIndex, const VkSemaphore acquire,
      const VkSemaphore present, const VkSemaphore own,
      const VkSemaphore previous, const uint64_t timelineWait,
      const bool withFence,
      const std::function<void(VkCommandBuffer)> &overlay) override {
    static_cast<void>(framebufferIndex);
    CommandBuffer &commandBuffer = this->generatedCommands.at(index);
    const Image &source = this->destImages.at(index);

    const std::array preBarriers{
        barrier(source.handle(),
                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
        barrier(swapImage, VK_ACCESS_NONE, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
    };
    const std::array postBarriers{
        barrier(source.handle(), VK_ACCESS_TRANSFER_READ_BIT,
                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL),
        barrier(swapImage, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                    VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                    VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_PRESENT_SRC_KHR),
    };

    const VkImageBlit blit{
        .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .srcOffsets = {{0, 0, 0},
                       {static_cast<int32_t>(this->extent.width),
                        static_cast<int32_t>(this->extent.height), 1}},
        .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .dstOffsets = {{0, 0, 0},
                       {static_cast<int32_t>(this->extent.width),
                        static_cast<int32_t>(this->extent.height), 1}},
    };

    commandBuffer.begin(*this->gpu);
    commandBuffer.insertBarriers(*this->gpu, preBarriers);
    this->gpu->dfn.CmdBlitImage(commandBuffer.handle(), source.handle(),
                                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, swapImage,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit,
                                VK_FILTER_NEAREST);
    commandBuffer.insertBarriers(*this->gpu, postBarriers);
    if (overlay)
      overlay(commandBuffer.handle());
    commandBuffer.end(*this->gpu);

    std::vector<VkSemaphore> waits;
    if (acquire != VK_NULL_HANDLE)
      waits.push_back(acquire);
    if (previous != VK_NULL_HANDLE)
      waits.push_back(previous);
    std::vector<VkSemaphore> signals;
    if (present != VK_NULL_HANDLE)
      signals.push_back(present);
    if (own != VK_NULL_HANDLE)
      signals.push_back(own);
    const size_t slot = context.currentSlot();
    commandBuffer.submit(*this->gpu, waits, this->syncSemaphore.handle(),
                         timelineWait, signals, VK_NULL_HANDLE, 0,
                         withFence ? context.renderFences[slot].handle()
                                   : VK_NULL_HANDLE);
    if (withFence)
      context.renderFenceInFlight[slot] = true;
  }

  [[nodiscard]] VkExtent2D flowExtent() const override { return this->extent; }
};

} // namespace

AfmfPipelines::~AfmfPipelines() {
  if (!this->gpu)
    return;
  const auto destroyP = [&](const VkPipeline p) {
    if (p != VK_NULL_HANDLE)
      this->gpu->dfn.DestroyPipeline(this->gpu->device, p, VK_NULL_HANDLE);
  };
  const auto destroyL = [&](const VkPipelineLayout l) {
    if (l != VK_NULL_HANDLE)
      this->gpu->dfn.DestroyPipelineLayout(this->gpu->device, l,
                                           VK_NULL_HANDLE);
  };
  const auto destroyS = [&](const VkDescriptorSetLayout s) {
    if (s != VK_NULL_HANDLE)
      this->gpu->dfn.DestroyDescriptorSetLayout(this->gpu->device, s,
                                                VK_NULL_HANDLE);
  };

  destroyP(this->pipelinePrepare);
  destroyP(this->pipelinePyramid);
  destroyP(this->pipelineScdHistogram);
  destroyP(this->pipelineScdDivergence);
  destroyP(this->pipelineSearch);
  destroyP(this->pipelineFilter);
  destroyP(this->pipelineScale);
  destroyP(this->pipelineInterpolateRgba8);
  destroyP(this->pipelineInterpolateRgba16f);
  destroyP(this->pipelineDownsampleRgba8);
  destroyP(this->pipelineDownsampleRgba16f);

  destroyL(this->layoutPrepare);
  destroyL(this->layoutPyramid);
  destroyL(this->layoutScdHistogram);
  destroyL(this->layoutScdDivergence);
  destroyL(this->layoutSearch);
  destroyL(this->layoutFilter);
  destroyL(this->layoutScale);
  destroyL(this->layoutInterpolate);
  destroyL(this->layoutDownsample);

  destroyS(this->setLayoutPrepare);
  destroyS(this->setLayoutPyramid);
  destroyS(this->setLayoutScdHistogram);
  destroyS(this->setLayoutScdDivergence);
  destroyS(this->setLayoutSearch);
  destroyS(this->setLayoutFilter);
  destroyS(this->setLayoutScale);
  destroyS(this->setLayoutInterpolate);
  destroyS(this->setLayoutDownsample);
}

std::unique_ptr<AfmfPipelines>
buildAfmfPipelines(const Gpu &gpu, const uint32_t staticBlockSad) {
  auto p = std::make_unique<AfmfPipelines>();
  p->gpu = &gpu;
  p->staticBlockSad = staticBlockSad;

  const std::array prepareTypes{
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
  };
  p->setLayoutPrepare = createSetLayout(gpu, prepareTypes);
  p->layoutPrepare = createPipelineLayout(gpu, p->setLayoutPrepare, 0);
  p->pipelinePrepare = createComputePipeline(
      gpu, ffx_opticalflow_prepare_luma_pass_spv,
      ffx_opticalflow_prepare_luma_pass_spv_size, p->layoutPrepare);

  const std::array pyramidTypes{
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
  };
  p->setLayoutPyramid = createSetLayout(gpu, pyramidTypes);
  p->layoutPyramid = createPipelineLayout(gpu, p->setLayoutPyramid, 0);
  p->pipelinePyramid = createComputePipeline(
      gpu, ffx_opticalflow_compute_luminance_pyramid_pass_spv,
      ffx_opticalflow_compute_luminance_pyramid_pass_spv_size,
      p->layoutPyramid);

  const std::array scdHistTypes{
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
  };
  p->setLayoutScdHistogram = createSetLayout(gpu, scdHistTypes);
  p->layoutScdHistogram =
      createPipelineLayout(gpu, p->setLayoutScdHistogram, 0);
  p->pipelineScdHistogram = createComputePipeline(
      gpu, ffx_opticalflow_generate_scd_histogram_pass_spv,
      ffx_opticalflow_generate_scd_histogram_pass_spv_size,
      p->layoutScdHistogram);

  const std::array scdDivTypes{
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
  };
  p->setLayoutScdDivergence = createSetLayout(gpu, scdDivTypes);
  p->layoutScdDivergence =
      createPipelineLayout(gpu, p->setLayoutScdDivergence, 0);
  p->pipelineScdDivergence = createComputePipeline(
      gpu, ffx_opticalflow_compute_scd_divergence_pass_spv,
      ffx_opticalflow_compute_scd_divergence_pass_spv_size,
      p->layoutScdDivergence);

  const std::array searchTypes{
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
  };
  p->setLayoutSearch = createSetLayout(gpu, searchTypes);
  p->layoutSearch = createPipelineLayout(gpu, p->setLayoutSearch, 0);

  const VkSpecializationMapEntry searchEntry{
      .constantID = 0,
      .offset = 0,
      .size = sizeof(uint32_t),
  };
  const VkSpecializationInfo searchSpec{
      .mapEntryCount = 1,
      .pMapEntries = &searchEntry,
      .dataSize = sizeof(uint32_t),
      .pData = &p->staticBlockSad,
  };
  p->pipelineSearch = createComputePipeline(
      gpu, ffx_opticalflow_compute_optical_flow_advanced_pass_v5_spv,
      ffx_opticalflow_compute_optical_flow_advanced_pass_v5_spv_size,
      p->layoutSearch, &searchSpec);

  const std::array filterTypes{
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
  };
  p->setLayoutFilter = createSetLayout(gpu, filterTypes);
  p->layoutFilter = createPipelineLayout(gpu, p->setLayoutFilter, 0);
  p->pipelineFilter = createComputePipeline(
      gpu, ffx_opticalflow_filter_optical_flow_pass_v5_spv,
      ffx_opticalflow_filter_optical_flow_pass_v5_spv_size, p->layoutFilter);

  const std::array scaleTypes{
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
  };
  p->setLayoutScale = createSetLayout(gpu, scaleTypes);
  p->layoutScale = createPipelineLayout(gpu, p->setLayoutScale, 0);
  p->pipelineScale = createComputePipeline(
      gpu, ffx_opticalflow_scale_optical_flow_advanced_pass_v5_spv,
      ffx_opticalflow_scale_optical_flow_advanced_pass_v5_spv_size,
      p->layoutScale);

  const std::array interpTypes{
      VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
  };
  p->setLayoutInterpolate = createSetLayout(gpu, interpTypes);
  p->layoutInterpolate =
      createPipelineLayout(gpu, p->setLayoutInterpolate,
                           static_cast<uint32_t>(sizeof(InterpolatePush)));
  p->pipelineInterpolateRgba8 = createComputePipeline(
      gpu, afmf_interpolate_rgba8_spv, afmf_interpolate_rgba8_spv_size,
      p->layoutInterpolate);
  p->pipelineInterpolateRgba16f = createComputePipeline(
      gpu, afmf_interpolate_rgba16f_spv, afmf_interpolate_rgba16f_spv_size,
      p->layoutInterpolate);

  const std::array downsampleTypes{
      VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
  };
  p->setLayoutDownsample = createSetLayout(gpu, downsampleTypes);
  p->layoutDownsample =
      createPipelineLayout(gpu, p->setLayoutDownsample,
                           static_cast<uint32_t>(sizeof(DownsamplePush)));
  p->pipelineDownsampleRgba8 = createComputePipeline(
      gpu, afmf_downsample_rgba8_spv, afmf_downsample_rgba8_spv_size,
      p->layoutDownsample);
  p->pipelineDownsampleRgba16f = createComputePipeline(
      gpu, afmf_downsample_rgba16f_spv, afmf_downsample_rgba16f_spv_size,
      p->layoutDownsample);

  log("afmf pipelines created");
  return p;
}

std::unique_ptr<SwapContext::Impl>
createAfmfImpl(const Gpu &gpu, const AfmfPipelines &pipelines,
               const VkExtent2D extent, const VkFormat transportFormat,
               const size_t generatedFrames, const float flowArg) {
  return std::make_unique<AfmfImpl>(gpu, pipelines, extent, transportFormat,
                                    generatedFrames, flowArg);
}

} // namespace unifg

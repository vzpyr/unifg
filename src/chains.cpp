#include "unifg.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace unifg {
namespace {
constexpr std::array<size_t, 7> alphaHistoryCounts{3, 2, 2, 2, 2, 2, 2};
constexpr size_t commandPhaseCount = [] {
  size_t period = 2;
  for (const size_t count : alphaHistoryCounts) {
    const size_t a = period;
    const size_t b = count;
    size_t x = a;
    size_t y = b;
    while (y != 0) {
      const size_t temp = x % y;
      x = y;
      y = temp;
    }
    period = a / x * b;
  }
  return period;
}();

[[nodiscard]] VkExtent2D shiftExtent(VkExtent2D extent, const uint32_t shift) {
  return {
      .width = std::max(1U, extent.width >> shift),
      .height = std::max(1U, extent.height >> shift),
  };
}

[[nodiscard]] VkExtent2D addShiftExtent(const VkExtent2D extent,
                                        const uint32_t add,
                                        const uint32_t shift) {
  return {
      .width = (extent.width + add) >> shift,
      .height = (extent.height + add) >> shift,
  };
}

template <typename T>
[[nodiscard]] std::span<const T> requiredPrefix(const std::vector<T> &values,
                                                const size_t count,
                                                const std::string &label) {
  if (values.size() < count)
    throw Failure(label + " image set is too small");
  return std::span<const T>{values}.first(count);
}

template <typename T> struct DeltaScratch {
  std::span<const T> primary;
  std::span<const T> spare;
};

template <typename T>
[[nodiscard]] DeltaScratch<T> deltaScratch(const std::vector<T> &gamma0Images,
                                           const std::vector<T> &gamma1Scratch,
                                           const size_t multiplier) {
  if ((multiplier != 1 && multiplier != 2) || &gamma0Images == &gamma1Scratch)
    throw Failure("invalid delta scratch inputs");
  const size_t primaryCount = multiplier == 1 ? 2 : 3;
  const size_t spareCount = 2U * multiplier - primaryCount;
  return {
      .primary =
          requiredPrefix(gamma0Images, primaryCount, "delta gamma0 scratch"),
      .spare = requiredPrefix(gamma1Scratch, multiplier + spareCount,
                              "delta gamma1 scratch")
                   .subspan(multiplier),
  };
}

struct ConstantBuffer {
  std::array<uint32_t, 2> inputOffset;
  uint32_t firstIter;
  uint32_t firstIterS;
  uint32_t advancedColorKind;
  uint32_t hdrSupport;
  float resolutionInvScale;
  float timestamp;
  float uiThreshold;
  std::array<uint32_t, 3> pad;
};

[[nodiscard]] ConstantBuffer defaultConstantBuffer(const size_t index,
                                                   const size_t total,
                                                   const bool hdr,
                                                   const float flow) {
  return ConstantBuffer{
      .advancedColorKind = hdr ? 2U : 0U,
      .hdrSupport = hdr ? 1U : 0U,
      .resolutionInvScale = flow,
      .timestamp =
          static_cast<float>(index + 1) / static_cast<float>(total + 1),
      .uiThreshold = 0.5F,
  };
}

[[nodiscard]] DescriptorLimits descriptorPoolLimits(const size_t count,
                                                    const bool perf) {
  DescriptorLimits base{
      .sets = 51,
      .uniformBuffers = 3,
      .samplers = 51,
      .sampledImages = 165,
      .storageImages = 172,
  };
  DescriptorLimits generation{
      .sets = 93,
      .uniformBuffers = 54,
      .samplers = 147,
      .sampledImages = 567,
      .storageImages = 261,
  };
  if (perf) {
    base.sampledImages = 91;
    base.storageImages = 102;
    generation.sampledImages = 339;
    generation.storageImages = 183;
  }
  const auto multiplier = static_cast<uint32_t>(count);
  base.sets += generation.sets * multiplier;
  base.uniformBuffers += generation.uniformBuffers * multiplier;
  base.samplers += generation.samplers * multiplier;
  base.sampledImages += generation.sampledImages * multiplier;
  base.storageImages += generation.storageImages * multiplier;
  return base;
}

struct ManagedShader {
  const Shader *shader{nullptr};
  std::vector<VkImageMemoryBarrier> barriers;
  DescriptorSet set;

  void dispatch(const Gpu &gpu, const CommandBuffer &commandBuffer,
                const VkExtent2D extent) const {
    commandBuffer.dispatch(gpu, *shader, set.handle(), barriers, extent.width,
                           extent.height, 1);
  }
};

struct ManagedShaderBuilder {
  std::vector<const Image *> sampledImages;
  std::vector<const Image *> storageImages;
  std::vector<VkSampler> samplers;
  std::vector<VkBuffer> buffers;

  [[nodiscard]] ManagedShaderBuilder &sampled(const Image &image) {
    this->sampledImages.push_back(&image);
    return *this;
  }

  [[nodiscard]] ManagedShaderBuilder &
  sampleds(const std::vector<Image> &images) {
    for (const Image &image : images)
      this->sampledImages.push_back(&image);
    return *this;
  }

  [[nodiscard]] ManagedShaderBuilder &
  sampleds(const std::span<const Image> images) {
    for (const Image &image : images)
      this->sampledImages.push_back(&image);
    return *this;
  }

  [[nodiscard]] ManagedShaderBuilder &storage(const Image &image) {
    this->storageImages.push_back(&image);
    return *this;
  }

  [[nodiscard]] ManagedShaderBuilder &
  storages(const std::vector<Image> &images) {
    for (const Image &image : images)
      this->storageImages.push_back(&image);
    return *this;
  }

  [[nodiscard]] ManagedShaderBuilder &
  storages(const std::span<const Image> images) {
    for (const Image &image : images)
      this->storageImages.push_back(&image);
    return *this;
  }

  [[nodiscard]] ManagedShaderBuilder &sampler(const VkSampler handle) {
    this->samplers.push_back(handle);
    return *this;
  }

  [[nodiscard]] ManagedShaderBuilder &buffer(const VkBuffer handle) {
    this->buffers.push_back(handle);
    return *this;
  }

  [[nodiscard]] ManagedShader build(const Gpu &gpu, const DescriptorPool &pool,
                                    const Shader &shader) const {
    std::vector<VkImageMemoryBarrier> barriers;
    barriers.reserve(this->sampledImages.size() + this->storageImages.size());
    for (const Image *const image : this->sampledImages)
      barriers.push_back(
          barrier(image->handle(),
                  VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                  VK_ACCESS_SHADER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL,
                  VK_IMAGE_LAYOUT_GENERAL));
    for (const Image *const image : this->storageImages)
      barriers.push_back(
          barrier(image->handle(),
                  VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                  VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                  VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL));
    return ManagedShader{
        .shader = &shader,
        .barriers = std::move(barriers),
        .set =
            DescriptorSet(gpu, pool.handle(), shader, this->sampledImages,
                          this->storageImages, this->samplers, this->buffers),
    };
  }
};

struct Ctx {
  const Gpu *gpu{nullptr};
  const ModelPipelines *shaders{nullptr};
  std::shared_ptr<ImageMemoryPool> imagePool;
  DescriptorPool pool;
  Buffer constantBuffer;
  std::vector<Buffer> constantBuffers;
  Sampler bnbSampler;
  Sampler bnwSampler;
  Sampler eabSampler;
  VkExtent2D sourceExtent{};
  VkExtent2D flowExtent{};
  bool highPrecision{false};
  bool hdr{false};
  float flow{1.0F};
  bool perf{false};
  size_t count{0};
};

[[nodiscard]] Ctx createCtx(const Gpu &gpu, const ModelPipelines &pipelines,
                            const VkExtent2D extent,
                            const VkFormat transportFormat, const size_t count,
                            const float flowArg, const bool perf) {
  try {
    const bool highPrecision = transportFormat != VK_FORMAT_R8G8B8A8_UNORM;
    std::vector<Buffer> constantBuffers;
    constantBuffers.reserve(count);
    for (size_t index = 0; index < count; ++index) {
      const ConstantBuffer defaults =
          defaultConstantBuffer(index, count, false, flowArg);
      constantBuffers.emplace_back(gpu, &defaults, sizeof(defaults));
    }
    const ConstantBuffer sharedDefaults =
        defaultConstantBuffer(0, 1, false, flowArg);
    return Ctx{
        .gpu = &gpu,
        .shaders = &pipelines,
        .imagePool = std::make_shared<ImageMemoryPool>(gpu),
        .pool = DescriptorPool(gpu, descriptorPoolLimits(count, perf)),
        .constantBuffer = Buffer(gpu, &sharedDefaults, sizeof(sharedDefaults)),
        .constantBuffers = std::move(constantBuffers),
        .bnbSampler = Sampler(gpu, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
                              VK_COMPARE_OP_NEVER, false),
        .bnwSampler = Sampler(gpu, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
                              VK_COMPARE_OP_NEVER, true),
        .eabSampler = Sampler(gpu, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              VK_COMPARE_OP_ALWAYS, false),
        .sourceExtent = extent,
        .flowExtent =
            {
                .width = static_cast<uint32_t>(
                    static_cast<float>(extent.width) / flowArg),
                .height = static_cast<uint32_t>(
                    static_cast<float>(extent.height) / flowArg),
            },
        .highPrecision = highPrecision,
        .hdr = false,
        .flow = flowArg,
        .perf = perf,
        .count = count,
    };
  } catch (const std::exception &error) {
    throw Failure(std::string("unable to create context: ") + error.what());
  }
}

struct Mipmaps {
  std::vector<Image> images;
  std::array<ManagedShader, 2> sets;
  VkExtent2D dispatchExtent{};

  Mipmaps(const Ctx &ctx, const std::pair<Image, Image> &sources) {
    this->images.reserve(7);
    for (uint32_t index = 0; index < 7; ++index)
      this->images.emplace_back(
          *ctx.gpu, shiftExtent(ctx.flowExtent, index), VK_FORMAT_R8_UNORM,
          VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
          ctx.imagePool.get());
    this->sets.at(0) = ManagedShaderBuilder()
                           .sampled(sources.first)
                           .storages(this->images)
                           .sampler(ctx.bnbSampler.handle())
                           .buffer(ctx.constantBuffer.handle())
                           .build(*ctx.gpu, ctx.pool, ctx.shaders->mipmaps);
    this->sets.at(1) = ManagedShaderBuilder()
                           .sampled(sources.second)
                           .storages(this->images)
                           .sampler(ctx.bnbSampler.handle())
                           .buffer(ctx.constantBuffer.handle())
                           .build(*ctx.gpu, ctx.pool, ctx.shaders->mipmaps);
    this->dispatchExtent = addShiftExtent(ctx.flowExtent, 63, 6);
  }

  void collect(std::vector<VkImage> &out) const {
    for (const Image &image : this->images)
      out.push_back(image.handle());
  }

  void render(const Gpu &gpu, const CommandBuffer &commandBuffer,
              const size_t index) const {
    this->sets.at(index % 2).dispatch(gpu, commandBuffer, this->dispatchExtent);
  }
};

struct Alpha0 {
  std::vector<Image> tempImages0;
  std::vector<Image> tempImages1;
  std::vector<Image> images;
  std::array<ManagedShader, 3> sets;
  VkExtent2D dispatchExtent0{};
  VkExtent2D dispatchExtent1{};

  Alpha0(const Ctx &ctx, const Image &sourceImage) {
    const size_t multiplier = ctx.perf ? 1 : 2;
    const VkExtent2D halfExtent =
        addShiftExtent(sourceImage.imageExtent(), 1, 1);
    const VkExtent2D quarterExtent = addShiftExtent(halfExtent, 1, 1);
    this->tempImages0.reserve(multiplier);
    this->tempImages1.reserve(multiplier);
    for (size_t index = 0; index < multiplier; ++index) {
      this->tempImages0.emplace_back(
          *ctx.gpu, halfExtent, VK_FORMAT_R8G8B8A8_UNORM,
          VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
          ctx.imagePool.get());
      this->tempImages1.emplace_back(
          *ctx.gpu, halfExtent, VK_FORMAT_R8G8B8A8_UNORM,
          VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
          ctx.imagePool.get());
    }
    this->images.reserve(2U * multiplier);
    for (size_t index = 0; index < 2U * multiplier; ++index)
      this->images.emplace_back(
          *ctx.gpu, quarterExtent, VK_FORMAT_R8G8B8A8_UNORM,
          VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
          ctx.imagePool.get());
    const ModelPipelines &shaders = *ctx.shaders;
    this->sets.at(0) = ManagedShaderBuilder()
                           .sampled(sourceImage)
                           .storages(this->tempImages0)
                           .sampler(ctx.bnbSampler.handle())
                           .build(*ctx.gpu, ctx.pool, shaders.alpha.at(0));
    this->sets.at(1) = ManagedShaderBuilder()
                           .sampleds(this->tempImages0)
                           .storages(this->tempImages1)
                           .sampler(ctx.bnbSampler.handle())
                           .build(*ctx.gpu, ctx.pool, shaders.alpha.at(1));
    this->sets.at(2) = ManagedShaderBuilder()
                           .sampleds(this->tempImages1)
                           .storages(this->images)
                           .sampler(ctx.bnbSampler.handle())
                           .build(*ctx.gpu, ctx.pool, shaders.alpha.at(2));
    this->dispatchExtent0 = addShiftExtent(halfExtent, 7, 3);
    this->dispatchExtent1 = addShiftExtent(quarterExtent, 7, 3);
  }

  void collect(std::vector<VkImage> &out) const {
    for (size_t index = 0; index < this->tempImages0.size(); ++index) {
      out.push_back(this->tempImages0.at(index).handle());
      out.push_back(this->tempImages1.at(index).handle());
    }
    for (const Image &image : this->images)
      out.push_back(image.handle());
  }

  void render(const Gpu &gpu, const CommandBuffer &commandBuffer) const {
    this->sets.at(0).dispatch(gpu, commandBuffer, this->dispatchExtent0);
    this->sets.at(1).dispatch(gpu, commandBuffer, this->dispatchExtent0);
    this->sets.at(2).dispatch(gpu, commandBuffer, this->dispatchExtent1);
  }
};

struct Alpha1 {
  std::vector<std::vector<Image>> images;
  std::vector<ManagedShader> sets;
  VkExtent2D dispatchExtent{};

  Alpha1(const Ctx &ctx, const size_t temporal,
         const std::vector<Image> &sourceImages) {
    const size_t multiplier = ctx.perf ? 1 : 2;
    const VkExtent2D quarterExtent = sourceImages.at(0).imageExtent();
    this->images.reserve(temporal);
    for (size_t slot = 0; slot < temporal; ++slot) {
      auto &slotImages = this->images.emplace_back();
      slotImages.reserve(2U * multiplier);
      for (size_t index = 0; index < 2U * multiplier; ++index)
        slotImages.emplace_back(
            *ctx.gpu, quarterExtent, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            ctx.imagePool.get());
    }
    this->sets.reserve(temporal);
    for (size_t slot = 0; slot < temporal; ++slot)
      this->sets.push_back(
          ManagedShaderBuilder()
              .sampleds(sourceImages)
              .storages(this->images.at(slot))
              .sampler(ctx.bnbSampler.handle())
              .build(*ctx.gpu, ctx.pool, ctx.shaders->alpha.at(3)));
    this->dispatchExtent = addShiftExtent(quarterExtent, 7, 3);
  }

  void collect(std::vector<VkImage> &out) const {
    for (const auto &slot : this->images)
      for (const Image &image : slot)
        out.push_back(image.handle());
  }

  void render(const Gpu &gpu, const CommandBuffer &commandBuffer,
              const size_t index) const {
    this->sets.at(index % this->sets.size())
        .dispatch(gpu, commandBuffer, this->dispatchExtent);
  }
};

struct Beta0 {
  std::vector<Image> images;
  std::vector<ManagedShader> sets;
  VkExtent2D dispatchExtent{};

  Beta0(const Ctx &ctx, const std::vector<std::vector<Image>> &sourceImages) {
    const VkExtent2D extent = sourceImages.at(0).at(0).imageExtent();
    this->images.reserve(2);
    for (size_t index = 0; index < 2; ++index)
      this->images.emplace_back(*ctx.gpu, extent, VK_FORMAT_R8G8B8A8_UNORM,
                                VK_IMAGE_USAGE_STORAGE_BIT |
                                    VK_IMAGE_USAGE_SAMPLED_BIT,
                                ctx.imagePool.get());
    const size_t slots = sourceImages.size();
    this->sets.reserve(slots);
    for (size_t index = 0; index < slots; ++index)
      this->sets.push_back(
          ManagedShaderBuilder()
              .sampleds(sourceImages.at((index + (slots - 2U)) % slots))
              .sampleds(sourceImages.at((index + (slots - 1U)) % slots))
              .sampleds(sourceImages.at(index % slots))
              .storages(this->images)
              .sampler(ctx.bnwSampler.handle())
              .build(*ctx.gpu, ctx.pool, ctx.shaders->beta.at(0)));
    this->dispatchExtent = addShiftExtent(extent, 7, 3);
  }

  void collect(std::vector<VkImage> &out) const {
    for (const Image &image : this->images)
      out.push_back(image.handle());
  }

  void render(const Gpu &gpu, const CommandBuffer &commandBuffer,
              const size_t index) const {
    this->sets.at(index % this->sets.size())
        .dispatch(gpu, commandBuffer, this->dispatchExtent);
  }
};

struct Beta1 {
  std::vector<Image> tempImages0;
  std::vector<Image> tempImages1;
  std::vector<Image> images;
  std::array<ManagedShader, 4> sets;
  VkExtent2D dispatchExtent0{};
  VkExtent2D dispatchExtent1{};

  Beta1(const Ctx &ctx, const std::vector<Image> &sourceImages) {
    const VkExtent2D extent = sourceImages.at(0).imageExtent();
    this->tempImages0.reserve(2);
    this->tempImages1.reserve(2);
    for (uint32_t index = 0; index < 2; ++index) {
      this->tempImages0.emplace_back(*ctx.gpu, extent, VK_FORMAT_R8G8B8A8_UNORM,
                                     VK_IMAGE_USAGE_STORAGE_BIT |
                                         VK_IMAGE_USAGE_SAMPLED_BIT,
                                     ctx.imagePool.get());
      this->tempImages1.emplace_back(*ctx.gpu, extent, VK_FORMAT_R8G8B8A8_UNORM,
                                     VK_IMAGE_USAGE_STORAGE_BIT |
                                         VK_IMAGE_USAGE_SAMPLED_BIT,
                                     ctx.imagePool.get());
    }
    this->images.reserve(6);
    for (uint32_t index = 0; index < 6; ++index)
      this->images.emplace_back(
          *ctx.gpu, shiftExtent(extent, index), VK_FORMAT_R8_UNORM,
          VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
          ctx.imagePool.get());
    const ModelPipelines &shaders = *ctx.shaders;
    this->sets.at(0) = ManagedShaderBuilder()
                           .sampleds(sourceImages)
                           .storages(this->tempImages0)
                           .sampler(ctx.bnbSampler.handle())
                           .build(*ctx.gpu, ctx.pool, shaders.beta.at(1));
    this->sets.at(1) = ManagedShaderBuilder()
                           .sampleds(this->tempImages0)
                           .storages(this->tempImages1)
                           .sampler(ctx.bnbSampler.handle())
                           .build(*ctx.gpu, ctx.pool, shaders.beta.at(2));
    this->sets.at(2) = ManagedShaderBuilder()
                           .sampleds(this->tempImages1)
                           .storages(this->tempImages0)
                           .sampler(ctx.bnbSampler.handle())
                           .build(*ctx.gpu, ctx.pool, shaders.beta.at(3));
    this->sets.at(3) = ManagedShaderBuilder()
                           .sampleds(this->tempImages0)
                           .storages(this->images)
                           .sampler(ctx.bnbSampler.handle())
                           .buffer(ctx.constantBuffer.handle())
                           .build(*ctx.gpu, ctx.pool, shaders.beta.at(4));
    this->dispatchExtent0 = addShiftExtent(extent, 7, 3);
    this->dispatchExtent1 = addShiftExtent(extent, 31, 5);
  }

  void collect(std::vector<VkImage> &out) const {
    for (size_t index = 0; index < 2; ++index) {
      out.push_back(this->tempImages0.at(index).handle());
      out.push_back(this->tempImages1.at(index).handle());
    }
    for (const Image &image : this->images)
      out.push_back(image.handle());
  }

  void render(const Gpu &gpu, const CommandBuffer &commandBuffer) const {
    this->sets.at(0).dispatch(gpu, commandBuffer, this->dispatchExtent0);
    this->sets.at(1).dispatch(gpu, commandBuffer, this->dispatchExtent0);
    this->sets.at(2).dispatch(gpu, commandBuffer, this->dispatchExtent0);
    this->sets.at(3).dispatch(gpu, commandBuffer, this->dispatchExtent1);
  }
};

struct Gamma0 {
  std::vector<Image> images;
  std::vector<ManagedShader> sets;
  VkExtent2D dispatchExtent{};

  Gamma0(const Ctx &ctx, const size_t index,
         const std::vector<std::vector<Image>> &sourceImages,
         const Image &additionalInput) {
    const VkExtent2D extent = sourceImages.at(0).at(0).imageExtent();
    this->images.reserve(3);
    for (size_t image = 0; image < 3; ++image)
      this->images.emplace_back(*ctx.gpu, extent, VK_FORMAT_R8G8B8A8_UNORM,
                                VK_IMAGE_USAGE_STORAGE_BIT |
                                    VK_IMAGE_USAGE_SAMPLED_BIT,
                                ctx.imagePool.get());
    const size_t slots = sourceImages.size();
    this->sets.reserve(slots);
    for (size_t slot = 0; slot < slots; ++slot)
      this->sets.push_back(
          ManagedShaderBuilder()
              .sampleds(sourceImages.at((slot + (slots - 1U)) % slots))
              .sampleds(sourceImages.at(slot % slots))
              .sampled(additionalInput)
              .storages(this->images)
              .sampler(ctx.bnwSampler.handle())
              .sampler(ctx.eabSampler.handle())
              .buffer(ctx.constantBuffers.at(index).handle())
              .build(*ctx.gpu, ctx.pool, ctx.shaders->gamma.at(0)));
    this->dispatchExtent = addShiftExtent(extent, 7, 3);
  }

  void collect(std::vector<VkImage> &out) const {
    for (const Image &image : this->images)
      out.push_back(image.handle());
  }

  void render(const Gpu &gpu, const CommandBuffer &commandBuffer,
              const size_t index) const {
    this->sets.at(index % this->sets.size())
        .dispatch(gpu, commandBuffer, this->dispatchExtent);
  }
};

struct Gamma1 {
  std::vector<Image> tempImages0;
  std::reference_wrapper<const std::vector<Image>> tempImages1;
  std::optional<Image> image;
  std::array<ManagedShader, 4> sets;
  VkExtent2D dispatchExtent{};

  Gamma1(const Ctx &ctx, const size_t index,
         const std::vector<Image> &sourceImages,
         const std::vector<Image> &prepassScratch,
         const Image &additionalInput0, const Image &additionalInput1)
      : tempImages1(std::cref(prepassScratch)) {
    const size_t multiplier = ctx.perf ? 1 : 2;
    const VkExtent2D extent = sourceImages.at(0).imageExtent();
    const auto scratch =
        requiredPrefix(prepassScratch, 2U * multiplier, "gamma1 scratch");
    for (const Image &image : scratch) {
      const VkExtent2D scratchExtent = image.imageExtent();
      if (scratchExtent.width != extent.width ||
          scratchExtent.height != extent.height)
        throw Failure("gamma1 scratch extent does not match");
    }
    for (size_t image = 0; image < 2U * multiplier; ++image)
      this->tempImages0.emplace_back(*ctx.gpu, extent, VK_FORMAT_R8G8B8A8_UNORM,
                                     VK_IMAGE_USAGE_STORAGE_BIT |
                                         VK_IMAGE_USAGE_SAMPLED_BIT,
                                     ctx.imagePool.get());
    this->image.emplace(*ctx.gpu, extent, VK_FORMAT_R16G16B16A16_SFLOAT,
                        VK_IMAGE_USAGE_STORAGE_BIT |
                            VK_IMAGE_USAGE_SAMPLED_BIT |
                            VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                        ctx.imagePool.get());
    const ModelPipelines &shaders = *ctx.shaders;
    this->sets.at(0) = ManagedShaderBuilder()
                           .sampleds(sourceImages)
                           .storages(this->tempImages0)
                           .sampler(ctx.bnbSampler.handle())
                           .build(*ctx.gpu, ctx.pool, shaders.gamma.at(1));
    this->sets.at(1) = ManagedShaderBuilder()
                           .sampleds(this->tempImages0)
                           .storages(scratch)
                           .sampler(ctx.bnbSampler.handle())
                           .build(*ctx.gpu, ctx.pool, shaders.gamma.at(2));
    this->sets.at(2) = ManagedShaderBuilder()
                           .sampleds(scratch)
                           .storages(this->tempImages0)
                           .sampler(ctx.bnbSampler.handle())
                           .build(*ctx.gpu, ctx.pool, shaders.gamma.at(3));
    this->sets.at(3) = ManagedShaderBuilder()
                           .sampleds(this->tempImages0)
                           .sampled(additionalInput0)
                           .sampled(additionalInput1)
                           .storage(*this->image)
                           .sampler(ctx.bnbSampler.handle())
                           .sampler(ctx.eabSampler.handle())
                           .buffer(ctx.constantBuffers.at(index).handle())
                           .build(*ctx.gpu, ctx.pool, shaders.gamma.at(4));
    this->dispatchExtent = addShiftExtent(extent, 7, 3);
  }

  [[nodiscard]] const std::vector<Image> &getTempImages1() const {
    return this->tempImages1.get();
  }

  [[nodiscard]] const Image &getImage() const { return *this->image; }

  void collect(std::vector<VkImage> &out) const {
    for (const Image &image : this->tempImages0)
      out.push_back(image.handle());
    out.push_back(this->image->handle());
  }

  void render(const Gpu &gpu, const CommandBuffer &commandBuffer) const {
    for (const ManagedShader &set : this->sets)
      set.dispatch(gpu, commandBuffer, this->dispatchExtent);
  }
};

struct Delta0 {
  std::vector<ManagedShader> sets0;
  std::vector<ManagedShader> sets1;
  VkExtent2D dispatchExtent{};

  Delta0(const Ctx &ctx, const size_t index,
         const std::vector<std::vector<Image>> &sourceImages,
         const std::vector<Image> &outputImages0,
         const std::vector<Image> &outputImages1, const Image &additionalInput0,
         const Image &additionalInput1) {
    const size_t multiplier = ctx.perf ? 1 : 2;
    const auto outputs0 = requiredPrefix(outputImages0, 3, "delta0 output 0");
    const auto outputs1 =
        requiredPrefix(outputImages1, multiplier, "delta0 output 1");
    const VkExtent2D extent = outputs0.front().imageExtent();
    const ModelPipelines &shaders = *ctx.shaders;
    const size_t slots = sourceImages.size();
    this->sets0.reserve(slots);
    for (size_t slot = 0; slot < slots; ++slot)
      this->sets0.push_back(
          ManagedShaderBuilder()
              .sampleds(sourceImages.at((slot + (slots - 1U)) % slots))
              .sampleds(sourceImages.at(slot % slots))
              .sampled(additionalInput0)
              .storages(outputs0)
              .sampler(ctx.bnwSampler.handle())
              .sampler(ctx.eabSampler.handle())
              .buffer(ctx.constantBuffers.at(index).handle())
              .build(*ctx.gpu, ctx.pool, shaders.delta.at(0)));
    this->sets1.reserve(slots);
    for (size_t slot = 0; slot < slots; ++slot)
      this->sets1.push_back(
          ManagedShaderBuilder()
              .sampleds(sourceImages.at((slot + (slots - 1U)) % slots))
              .sampleds(sourceImages.at(slot % slots))
              .sampled(additionalInput1)
              .sampled(additionalInput0)
              .storages(outputs1)
              .sampler(ctx.bnwSampler.handle())
              .sampler(ctx.eabSampler.handle())
              .buffer(ctx.constantBuffers.at(index).handle())
              .build(*ctx.gpu, ctx.pool, shaders.delta.at(5)));
    this->dispatchExtent = addShiftExtent(extent, 7, 3);
  }

  void render(const Gpu &gpu, const CommandBuffer &commandBuffer,
              const size_t index) const {
    this->sets0.at(index % this->sets0.size())
        .dispatch(gpu, commandBuffer, this->dispatchExtent);
    this->sets1.at(index % this->sets1.size())
        .dispatch(gpu, commandBuffer, this->dispatchExtent);
  }
};

struct Delta1 {
  std::optional<Image> image0;
  std::optional<Image> image1;
  std::array<ManagedShader, 8> sets;
  VkExtent2D dispatchExtent{};

  Delta1(const Ctx &ctx, const size_t index,
         const std::vector<Image> &sourceImages0,
         const std::vector<Image> &sourceImages1,
         const std::vector<Image> &temporaryImages0,
         const Image &additionalInput0, const Image &additionalInput1,
         const Image &additionalInput2) {
    const size_t multiplier = ctx.perf ? 1 : 2;
    const VkExtent2D extent = sourceImages0.at(0).imageExtent();
    const auto source1 =
        requiredPrefix(sourceImages1, multiplier, "delta1 source 1");
    const auto temporary0 =
        requiredPrefix(temporaryImages0, 2U * multiplier, "delta1 temporary 0");
    const auto scratch = deltaScratch(sourceImages0, sourceImages1, multiplier);
    this->image0.emplace(*ctx.gpu, extent, VK_FORMAT_R16G16B16A16_SFLOAT,
                         VK_IMAGE_USAGE_STORAGE_BIT |
                             VK_IMAGE_USAGE_SAMPLED_BIT,
                         ctx.imagePool.get());
    this->image1.emplace(*ctx.gpu, extent, VK_FORMAT_R16G16B16A16_SFLOAT,
                         VK_IMAGE_USAGE_STORAGE_BIT |
                             VK_IMAGE_USAGE_SAMPLED_BIT,
                         ctx.imagePool.get());
    const ModelPipelines &shaders = *ctx.shaders;
    this->sets.at(0) = ManagedShaderBuilder()
                           .sampleds(sourceImages0)
                           .storages(temporary0)
                           .sampler(ctx.bnbSampler.handle())
                           .build(*ctx.gpu, ctx.pool, shaders.delta.at(1));
    this->sets.at(1) = ManagedShaderBuilder()
                           .sampleds(temporary0)
                           .storages(scratch.primary)
                           .storages(scratch.spare)
                           .sampler(ctx.bnbSampler.handle())
                           .build(*ctx.gpu, ctx.pool, shaders.delta.at(2));
    this->sets.at(2) = ManagedShaderBuilder()
                           .sampleds(scratch.primary)
                           .sampleds(scratch.spare)
                           .storages(temporary0)
                           .sampler(ctx.bnbSampler.handle())
                           .build(*ctx.gpu, ctx.pool, shaders.delta.at(3));
    this->sets.at(3) = ManagedShaderBuilder()
                           .sampleds(temporary0)
                           .sampled(additionalInput0)
                           .sampled(additionalInput1)
                           .storage(*this->image0)
                           .sampler(ctx.bnbSampler.handle())
                           .sampler(ctx.eabSampler.handle())
                           .buffer(ctx.constantBuffers.at(index).handle())
                           .build(*ctx.gpu, ctx.pool, shaders.delta.at(4));
    this->sets.at(4) = ManagedShaderBuilder()
                           .sampleds(source1)
                           .storages(temporary0.first(multiplier))
                           .sampler(ctx.bnbSampler.handle())
                           .build(*ctx.gpu, ctx.pool, shaders.delta.at(6));
    this->sets.at(5) = ManagedShaderBuilder()
                           .sampleds(temporary0.first(multiplier))
                           .storages(scratch.primary.first(multiplier))
                           .sampler(ctx.bnbSampler.handle())
                           .build(*ctx.gpu, ctx.pool, shaders.delta.at(7));
    this->sets.at(6) = ManagedShaderBuilder()
                           .sampleds(scratch.primary.first(multiplier))
                           .storages(temporary0.first(multiplier))
                           .sampler(ctx.bnbSampler.handle())
                           .build(*ctx.gpu, ctx.pool, shaders.delta.at(8));
    this->sets.at(7) = ManagedShaderBuilder()
                           .sampleds(temporary0.first(multiplier))
                           .sampled(additionalInput2)
                           .storage(*this->image1)
                           .sampler(ctx.bnbSampler.handle())
                           .sampler(ctx.eabSampler.handle())
                           .buffer(ctx.constantBuffers.at(index).handle())
                           .build(*ctx.gpu, ctx.pool, shaders.delta.at(9));
    this->dispatchExtent = addShiftExtent(extent, 7, 3);
  }

  [[nodiscard]] const Image &getImage0() const { return *this->image0; }

  [[nodiscard]] const Image &getImage1() const { return *this->image1; }

  void collect(std::vector<VkImage> &out) const {
    out.push_back(this->image0->handle());
    out.push_back(this->image1->handle());
  }

  void render(const Gpu &gpu, const CommandBuffer &commandBuffer) const {
    for (const ManagedShader &set : this->sets)
      set.dispatch(gpu, commandBuffer, this->dispatchExtent);
  }
};

struct Generate {
  std::array<ManagedShader, 2> sets;
  VkExtent2D dispatchExtent{};

  Generate(const Ctx &ctx, const size_t index,
           const std::pair<Image, Image> &sourceImages,
           const Image &inputImage1, const Image &inputImage2,
           const Image &inputImage3, const Image &outputImage) {
    const Shader &shader =
        ctx.highPrecision ? ctx.shaders->generateHdr : ctx.shaders->generate;
    this->sets.at(0) = ManagedShaderBuilder()
                           .sampled(sourceImages.second)
                           .sampled(sourceImages.first)
                           .sampled(inputImage1)
                           .sampled(inputImage2)
                           .sampled(inputImage3)
                           .storage(outputImage)
                           .sampler(ctx.bnbSampler.handle())
                           .sampler(ctx.eabSampler.handle())
                           .buffer(ctx.constantBuffers.at(index).handle())
                           .build(*ctx.gpu, ctx.pool, shader);
    this->sets.at(1) = ManagedShaderBuilder()
                           .sampled(sourceImages.first)
                           .sampled(sourceImages.second)
                           .sampled(inputImage1)
                           .sampled(inputImage2)
                           .sampled(inputImage3)
                           .storage(outputImage)
                           .sampler(ctx.bnbSampler.handle())
                           .sampler(ctx.eabSampler.handle())
                           .buffer(ctx.constantBuffers.at(index).handle())
                           .build(*ctx.gpu, ctx.pool, shader);
    this->dispatchExtent = addShiftExtent(ctx.sourceExtent, 15, 4);
  }

  void render(const Gpu &gpu, const CommandBuffer &commandBuffer,
              const size_t index) const {
    this->sets.at(index % 2).dispatch(gpu, commandBuffer, this->dispatchExtent);
  }
};

struct Pass {
  std::vector<Gamma0> gamma0;
  std::vector<Gamma1> gamma1;
  std::vector<Delta0> delta0;
  std::vector<Delta1> delta1;
  std::optional<Generate> generate;
};
} // namespace

struct LsfgImpl final : SwapContext::Impl {
  const Gpu *gpu{nullptr};
  Ctx ctx;
  std::pair<Image, Image> sourceImages;
  std::vector<Image> destImages;
  Image blackImage;
  TimelineSemaphore syncSemaphore;
  TimelineSemaphore prepassSemaphore;
  std::array<CommandBuffer, SwapContext::inFlightSlots> sourceCommands;
  std::array<std::optional<CommandBuffer>, commandPhaseCount> prepassCommands;
  std::vector<std::array<std::optional<CommandBuffer>, commandPhaseCount>>
      computeCommands;
  std::array<std::vector<CommandBuffer>, SwapContext::inFlightSlots>
      generatedCommands;
  Mipmaps mipmaps;
  std::array<Alpha0, 7> alpha0;
  std::array<Alpha1, 7> alpha1;
  Beta0 beta0;
  Beta1 beta1;
  std::vector<Pass> passes;
  size_t framePhase{0};

  LsfgImpl(const Gpu &gpu, const ModelPipelines &pipelines,
           const VkExtent2D extent, const VkFormat transportFormat,
           const size_t count, const float flowArg, const bool perf)
      : gpu(&gpu), ctx(createCtx(gpu, pipelines, extent, transportFormat, count,
                                 flowArg, perf)),
        sourceImages{
            Image(gpu, extent, transportFormat,
                  VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                      VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                  ctx.imagePool.get()),
            Image(gpu, extent, transportFormat,
                  VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                      VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                  ctx.imagePool.get()),
        },
        blackImage(gpu, VkExtent2D{4, 4}), syncSemaphore(gpu, 0),
        prepassSemaphore(gpu, 0),
        sourceCommands{CommandBuffer(gpu), CommandBuffer(gpu),
                       CommandBuffer(gpu), CommandBuffer(gpu),
                       CommandBuffer(gpu)},
        mipmaps(ctx, this->sourceImages),
        alpha0{
            Alpha0(ctx, this->mipmaps.images.at(0)),
            Alpha0(ctx, this->mipmaps.images.at(1)),
            Alpha0(ctx, this->mipmaps.images.at(2)),
            Alpha0(ctx, this->mipmaps.images.at(3)),
            Alpha0(ctx, this->mipmaps.images.at(4)),
            Alpha0(ctx, this->mipmaps.images.at(5)),
            Alpha0(ctx, this->mipmaps.images.at(6)),
        },
        alpha1{
            Alpha1(ctx, alphaHistoryCounts.at(0), this->alpha0.at(0).images),
            Alpha1(ctx, alphaHistoryCounts.at(1), this->alpha0.at(1).images),
            Alpha1(ctx, alphaHistoryCounts.at(2), this->alpha0.at(2).images),
            Alpha1(ctx, alphaHistoryCounts.at(3), this->alpha0.at(3).images),
            Alpha1(ctx, alphaHistoryCounts.at(4), this->alpha0.at(4).images),
            Alpha1(ctx, alphaHistoryCounts.at(5), this->alpha0.at(5).images),
            Alpha1(ctx, alphaHistoryCounts.at(6), this->alpha0.at(6).images),
        },
        beta0(ctx, this->alpha1.at(0).images), beta1(ctx, this->beta0.images) {
    for (size_t index = 0; index < count; ++index) {
      this->destImages.emplace_back(gpu, extent, transportFormat,
                                    VK_IMAGE_USAGE_STORAGE_BIT |
                                        VK_IMAGE_USAGE_SAMPLED_BIT,
                                    ctx.imagePool.get());
    }
    for (size_t index = 0; index < count; ++index)
      this->computeCommands.emplace_back();
    for (size_t slot = 0; slot < SwapContext::inFlightSlots; ++slot) {
      this->generatedCommands[slot].reserve(count);
      for (size_t index = 0; index < count; ++index)
        this->generatedCommands[slot].emplace_back(gpu);
    }

    for (size_t output = 0; output < this->destImages.size(); ++output) {
      Pass &pass = this->passes.emplace_back();
      pass.gamma0.reserve(7);
      pass.gamma1.reserve(7);
      pass.delta0.reserve(3);
      pass.delta1.reserve(3);
      for (size_t level = 0; level < 7; ++level) {
        if (level == 0) {
          pass.gamma0.emplace_back(
              ctx, output, this->alpha1.at(6 - level).images, this->blackImage);
          pass.gamma1.emplace_back(ctx, output, pass.gamma0.at(level).images,
                                   this->alpha0.at(6 - level).images,
                                   this->blackImage, this->beta1.images.at(5));
        } else {
          pass.gamma0.emplace_back(ctx, output,
                                   this->alpha1.at(6 - level).images,
                                   pass.gamma1.at(level - 1).getImage());
          pass.gamma1.emplace_back(ctx, output, pass.gamma0.at(level).images,
                                   this->alpha0.at(6 - level).images,
                                   pass.gamma1.at(level - 1).getImage(),
                                   this->beta1.images.at(6 - level));
        }
        if (level == 4) {
          pass.delta0.emplace_back(
              ctx, output, this->alpha1.at(6 - level).images,
              pass.gamma0.at(level).images, pass.gamma1.at(level).tempImages0,
              this->blackImage, pass.gamma1.at(level - 1).getImage());
          pass.delta1.emplace_back(
              ctx, output, pass.gamma0.at(level).images,
              pass.gamma1.at(level).tempImages0,
              pass.gamma1.at(level).tempImages1, this->blackImage,
              this->beta1.images.at(6 - level), this->blackImage);
        } else if (level > 4) {
          pass.delta0.emplace_back(
              ctx, output, this->alpha1.at(6 - level).images,
              pass.gamma0.at(level).images, pass.gamma1.at(level).tempImages0,
              pass.delta1.at(level - 5).getImage0(),
              pass.gamma1.at(level - 1).getImage());
          pass.delta1.emplace_back(ctx, output, pass.gamma0.at(level).images,
                                   pass.gamma1.at(level).tempImages0,
                                   pass.gamma1.at(level).tempImages1,
                                   pass.delta1.at(level - 5).getImage0(),
                                   this->beta1.images.at(6 - level),
                                   pass.delta1.at(level - 5).getImage1());
        }
      }
      pass.generate.emplace(
          ctx, output, this->sourceImages, pass.gamma1.at(6).getImage(),
          pass.delta1.at(2).getImage0(), pass.delta1.at(2).getImage1(),
          this->destImages.at(output));
    }

    std::vector<VkImage> images;
    images.push_back(this->blackImage.handle());
    images.push_back(this->sourceImages.first.handle());
    images.push_back(this->sourceImages.second.handle());
    for (const Image &image : this->destImages)
      images.push_back(image.handle());
    this->mipmaps.collect(images);
    for (size_t index = 0; index < 7; ++index) {
      this->alpha0.at(index).collect(images);
      this->alpha1.at(index).collect(images);
    }
    this->beta0.collect(images);
    this->beta1.collect(images);
    for (const Pass &pass : this->passes) {
      for (size_t level = 0; level < 7; ++level) {
        pass.gamma0.at(level).collect(images);
        pass.gamma1.at(level).collect(images);
        if (level < 4)
          continue;
        pass.delta1.at(level - 4).collect(images);
      }
    }

    std::vector<VkImageMemoryBarrier> barriers;
    barriers.reserve(images.size());
    for (const VkImage image : images)
      barriers.push_back(barrier(image, VK_ACCESS_NONE, VK_ACCESS_NONE,
                                 VK_IMAGE_LAYOUT_UNDEFINED,
                                 VK_IMAGE_LAYOUT_GENERAL));

    const CommandBuffer commandBuffer(gpu);
    commandBuffer.begin(gpu);
    commandBuffer.insertBarriers(gpu, barriers);
    commandBuffer.end(gpu);
    Fence fence(gpu);
    commandBuffer.submit(gpu, {}, VK_NULL_HANDLE, 0, {}, VK_NULL_HANDLE, 0,
                         fence.handle());
    if (!fence.wait(gpu, UINT64_MAX))
      throw Failure("context initialization did not complete");
  }

  void recordPrepass() {
    auto &recorded =
        this->prepassCommands.at(this->framePhase % commandPhaseCount);
    if (recorded)
      return;
    recorded.emplace(*this->gpu);
    CommandBuffer &commandBuffer = *recorded;
    commandBuffer.begin(*this->gpu);
    this->mipmaps.render(*this->gpu, commandBuffer, this->framePhase);
    for (size_t index = 0; index < 7; ++index) {
      this->alpha0.at(6 - index).render(*this->gpu, commandBuffer);
      this->alpha1.at(6 - index).render(*this->gpu, commandBuffer,
                                        this->framePhase);
    }
    this->beta0.render(*this->gpu, commandBuffer, this->framePhase);
    this->beta1.render(*this->gpu, commandBuffer);
    commandBuffer.end(*this->gpu);
  }

  void scheduleFrames(SwapContext &context) override {
    this->framePhase = context.frameIndex;
    this->recordPrepass();
    const CommandBuffer &prepass =
        *this->prepassCommands.at(context.frameIndex % commandPhaseCount);
    prepass.submit(*this->gpu, {}, this->syncSemaphore.handle(),
                   context.timelineIndex, {}, this->prepassSemaphore.handle(),
                   context.timelineIndex);

    for (size_t index = 0; index < context.generatedCount; ++index) {
      auto &recorded = this->computeCommands.at(index).at(context.frameIndex %
                                                          commandPhaseCount);
      if (!recorded) {
        recorded.emplace(*this->gpu);
        CommandBuffer &commandBuffer = *recorded;
        commandBuffer.begin(*this->gpu);
        const Pass &pass = this->passes.at(index);
        for (size_t level = 0; level < 7; ++level) {
          pass.gamma0.at(level).render(*this->gpu, commandBuffer,
                                       context.frameIndex);
          pass.gamma1.at(level).render(*this->gpu, commandBuffer);
          if (level < 4)
            continue;
          pass.delta0.at(level - 4).render(*this->gpu, commandBuffer,
                                           context.frameIndex);
          pass.delta1.at(level - 4).render(*this->gpu, commandBuffer);
        }
        pass.generate->render(*this->gpu, commandBuffer, context.frameIndex);
        commandBuffer.end(*this->gpu);
      }
      recorded->submit(*this->gpu, {}, this->prepassSemaphore.handle(),
                       context.timelineIndex, {}, this->syncSemaphore.handle(),
                       context.timelineIndex + 1U + index);
    }
  }

  [[nodiscard]] bool supportsPipelining() const override { return true; }

  void scheduleFrameHistory(SwapContext &context) override {
    this->framePhase = context.frameIndex;
    this->recordPrepass();
    const CommandBuffer &prepass =
        *this->prepassCommands.at(context.frameIndex % commandPhaseCount);
    const size_t slot = context.currentSlot();
    prepass.submit(*this->gpu, {}, this->syncSemaphore.handle(),
                   context.timelineIndex, {}, this->syncSemaphore.handle(),
                   context.timelineIndex + 1U,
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
                VK_ACCESS_MEMORY_READ_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_IMAGE_LAYOUT_PRESENT_SRC_KHR),
        barrier(target.handle(), VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL),
    };
    CommandBuffer &commandBuffer =
        this->sourceCommands.at(context.currentSlot());
    commandBuffer.begin(*this->gpu);
    commandBuffer.blit(*this->gpu, preBarriers, realImage, target.handle(),
                       this->ctx.sourceExtent, postBarriers);
    if (overlay)
      overlay(commandBuffer.handle());
    commandBuffer.end(*this->gpu);
    const VkSemaphore waitTimeline = context.lastCompletedTimeline > 0
                                         ? this->syncSemaphore.handle()
                                         : VK_NULL_HANDLE;
    std::vector<VkSemaphore> signals;
    if (ready != VK_NULL_HANDLE)
      signals.push_back(ready);
    commandBuffer.submit(*this->gpu, waits, waitTimeline,
                         context.lastCompletedTimeline, signals,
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
    const bool debug = config().debugMotionFlow;
    const Image &source = debug ? this->passes.at(index).gamma1.at(6).getImage()
                                : this->destImages.at(index);
    const VkExtent2D sourceExtent =
        debug ? source.imageExtent() : this->ctx.sourceExtent;
    const std::array preBarriers{
        barrier(source.handle(),
                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                VK_ACCESS_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
        barrier(swapImage, VK_ACCESS_NONE, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
    };
    const std::array postBarriers{
        barrier(source.handle(), VK_ACCESS_TRANSFER_READ_BIT,
                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL),
        barrier(swapImage, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_MEMORY_READ_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_PRESENT_SRC_KHR),
    };
    const size_t slot = context.currentSlot();
    CommandBuffer &commandBuffer = this->generatedCommands[slot].at(index);
    commandBuffer.begin(*this->gpu);
    commandBuffer.blit(*this->gpu, preBarriers, source.handle(), swapImage,
                       sourceExtent, this->ctx.sourceExtent, postBarriers);
    static_cast<void>(framebufferIndex);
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
    const VkSemaphore signalTimeline =
        withFence ? this->syncSemaphore.handle() : VK_NULL_HANDLE;
    const uint64_t signalValue =
        withFence ? (context.timelineIndex + 1U + context.generatedCount) : 0U;
    commandBuffer.submit(*this->gpu, waits, this->syncSemaphore.handle(),
                         timelineWait, signals, signalTimeline, signalValue,
                         withFence ? context.renderFences[slot].handle()
                                   : VK_NULL_HANDLE);
    if (withFence)
      context.renderFenceInFlight[slot] = true;
  }

  [[nodiscard]] VkExtent2D flowExtent() const override {
    return this->ctx.flowExtent;
  }
};

std::unique_ptr<SwapContext::Impl>
createLsfgImpl(const Gpu &gpu, const ModelPipelines &pipelines,
               const VkExtent2D extent, const VkFormat transportFormat,
               const size_t generatedFrames, const float flowArg,
               const bool perf) {
  return std::make_unique<LsfgImpl>(gpu, pipelines, extent, transportFormat,
                                    generatedFrames, flowArg, perf);
}

SwapContext::SwapContext(const Gpu &gpu, std::unique_ptr<Impl> impl,
                         const size_t generatedFrames)
    : generatedCount(generatedFrames),
      renderFences{Fence(gpu), Fence(gpu), Fence(gpu), Fence(gpu), Fence(gpu)},
      impl(std::move(impl)) {}

SwapContext::~SwapContext() = default;

bool SwapContext::supportsPipelining() const {
  return this->impl->supportsPipelining();
}

void SwapContext::scheduleFrames() { this->impl->scheduleFrames(*this); }

void SwapContext::scheduleFrameHistory() {
  this->impl->scheduleFrameHistory(*this);
}

void SwapContext::endRound(const uint64_t timelineAdvance,
                           const uint64_t completedTimeline) {
  this->timelineIndex += timelineAdvance;
  this->lastCompletedTimeline = completedTimeline;
  this->frameIndex++;
}

VkExtent2D SwapContext::flowExtent() const { return this->impl->flowExtent(); }

void SwapContext::submitSource(
    const VkImage realImage, const std::span<const VkSemaphore> waits,
    const VkSemaphore ready, const uint64_t timelineValue,
    const std::function<void(VkCommandBuffer)> &overlay) {
  this->impl->submitSource(*this, realImage, waits, ready, timelineValue,
                           overlay);
}

void SwapContext::submitGenerated(
    const size_t index, const VkImage swapImage, const size_t framebufferIndex,
    const VkSemaphore acquire, const VkSemaphore present, const VkSemaphore own,
    const VkSemaphore previous, const uint64_t timelineWait,
    const bool withFence, const std::function<void(VkCommandBuffer)> &overlay) {
  this->impl->submitGenerated(*this, index, swapImage, framebufferIndex,
                              acquire, present, own, previous, timelineWait,
                              withFence, overlay);
}

} // namespace unifg

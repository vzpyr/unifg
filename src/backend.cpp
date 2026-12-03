#include "unifg.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <utility>

namespace unifg {
namespace {
void check(const Gpu &gpu, const VkResult result, const char *function) {
  static_cast<void>(gpu);
  if (result != VK_SUCCESS)
    throw VkFailure(result, function);
}
} // namespace

struct ImageMemoryPool::Impl {
  struct Block {
    Block(const Gpu &gpu, const uint32_t memoryTypeIndex,
          const VkDeviceSize size)
        : gpu(gpu), memoryTypeIndex(memoryTypeIndex), size(size) {
      const VkMemoryAllocateInfo info{
          .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
          .allocationSize = size,
          .memoryTypeIndex = memoryTypeIndex,
      };
      check(gpu,
            gpu.dfn.AllocateMemory(gpu.device, &info, VK_NULL_HANDLE, &memory),
            "vkAllocateMemory()");
      if (memory == VK_NULL_HANDLE)
        throw VkFailure(VK_ERROR_OUT_OF_DEVICE_MEMORY, "vkAllocateMemory()");
    }

    ~Block() {
      if (memory != VK_NULL_HANDLE)
        gpu.dfn.FreeMemory(gpu.device, memory, VK_NULL_HANDLE);
    }

    [[nodiscard]] std::optional<VkDeviceSize>
    allocate(const VkDeviceSize amount, const VkDeviceSize alignment) {
      const VkDeviceSize mask = alignment - 1U;
      const VkDeviceSize offset = (nextOffset + mask) & ~mask;
      if (offset > size || amount > size - offset)
        return std::nullopt;
      nextOffset = offset + amount;
      return offset;
    }

    const Gpu &gpu;
    uint32_t memoryTypeIndex{0};
    VkDeviceSize size{0};
    VkDeviceSize nextOffset{0};
    VkDeviceMemory memory{VK_NULL_HANDLE};
  };

  explicit Impl(const Gpu &gpu) : gpu(gpu) {}

  [[nodiscard]] std::shared_ptr<void>
  bind(const VkImage image, const VkMemoryRequirements &requirements) {
    const uint32_t memoryTypeIndex = this->gpu.findMemoryType(
        requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    std::shared_ptr<Block> selected;
    VkDeviceSize offset{0};
    for (const auto &block : this->blocks) {
      if (block->memoryTypeIndex != memoryTypeIndex)
        continue;
      const auto candidate =
          block->allocate(requirements.size, requirements.alignment);
      if (candidate) {
        selected = block;
        offset = *candidate;
        break;
      }
    }
    if (!selected) {
      VkDeviceSize blockSize = requirements.size;
      constexpr VkDeviceSize growth = 32ULL * 1024ULL * 1024ULL;
      if (requirements.size <= growth / 4U)
        blockSize = std::max(growth, requirements.size * 4U);
      else if (requirements.size < growth)
        blockSize = growth;
      const VkDeviceSize mask = requirements.alignment - 1U;
      blockSize = (blockSize + mask) & ~mask;
      selected = std::make_shared<Block>(this->gpu, memoryTypeIndex, blockSize);
      const auto candidate =
          selected->allocate(requirements.size, requirements.alignment);
      if (!candidate)
        throw Failure("image pool block is too small");
      offset = *candidate;
      this->blocks.push_back(selected);
    }
    check(this->gpu,
          this->gpu.dfn.BindImageMemory(this->gpu.device, image,
                                        selected->memory, offset),
          "vkBindImageMemory()");
    Block *owner = selected.get();
    return std::shared_ptr<void>{std::move(selected), owner};
  }

  const Gpu &gpu;
  std::vector<std::shared_ptr<Block>> blocks;
};
Gpu::~Gpu() {
  if (this->device != VK_NULL_HANDLE && this->pool != VK_NULL_HANDLE)
    this->dfn.DestroyCommandPool(this->device, this->pool, VK_NULL_HANDLE);
}

void Gpu::bindQueue(const VkQueue presentQueue) {
  if (this->queue == presentQueue && this->pool != VK_NULL_HANDLE)
    return;
  if (presentQueue == VK_NULL_HANDLE)
    throw Failure("the presentation queue is null");

  uint32_t family = UINT32_MAX;
  for (const auto &[queueFamily, queueCount] : this->createdQueues) {
    for (uint32_t index = 0; index < queueCount; ++index) {
      VkQueue candidate{VK_NULL_HANDLE};
      this->dfn.GetDeviceQueue(this->device, queueFamily, index, &candidate);
      if (candidate == presentQueue) {
        family = queueFamily;
        break;
      }
    }
    if (family != UINT32_MAX)
      break;
  }
  if (family == UINT32_MAX)
    throw Failure("the presentation queue was not created by the application");

  uint32_t familyCount{0};
  this->ifn.GetPhysicalDeviceQueueFamilyProperties(this->physical, &familyCount,
                                                   VK_NULL_HANDLE);
  std::vector<VkQueueFamilyProperties> families(familyCount);
  this->ifn.GetPhysicalDeviceQueueFamilyProperties(this->physical, &familyCount,
                                                   families.data());
  if (family >= familyCount)
    throw Failure("presentation queue family index is out of range");
  const VkQueueFlags required = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
  if ((families.at(family).queueFlags & required) != required)
    throw Failure("the presentation queue family lacks graphics and compute "
                  "support");

  if (this->pool != VK_NULL_HANDLE && this->queueFamily != family) {
    this->dfn.DestroyCommandPool(this->device, this->pool, VK_NULL_HANDLE);
    this->pool = VK_NULL_HANDLE;
  }
  if (this->pool == VK_NULL_HANDLE) {
    const VkCommandPoolCreateInfo poolInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = family,
    };
    check(*this,
          this->dfn.CreateCommandPool(this->device, &poolInfo, VK_NULL_HANDLE,
                                      &this->pool),
          "vkCreateCommandPool()");
    if (this->setLoaderData) {
      const VkResult result = this->setLoaderData(this->device, this->pool);
      if (result != VK_SUCCESS)
        throw VkFailure(result, "vkSetDeviceLoaderData()");
    }
  }
  this->queue = presentQueue;
  this->queueFamily = family;
  log("presentation queue bound: family=" + std::to_string(family));
}

[[nodiscard]] uint32_t
Gpu::findMemoryType(const uint32_t bits,
                    const VkMemoryPropertyFlags properties) const {
  for (uint32_t index = 0; index < this->memoryProps.memoryTypeCount; ++index) {
    if ((bits & (1U << index)) &&
        (this->memoryProps.memoryTypes[index].propertyFlags & properties) ==
            properties)
      return index;
  }
  throw Failure("no suitable memory type found");
}

ImageMemoryPool::ImageMemoryPool(const Gpu &gpu)
    : impl(std::make_unique<Impl>(gpu)) {}

ImageMemoryPool::~ImageMemoryPool() = default;

std::shared_ptr<void>
ImageMemoryPool::bind(const VkImage image,
                      const VkMemoryRequirements &requirements) {
  return this->impl->bind(image, requirements);
}

namespace {
[[nodiscard]] VkImage createImage(const Gpu &gpu, const VkExtent2D extent,
                                  const VkFormat format,
                                  const VkImageUsageFlags usage) {
  VkImage handle{VK_NULL_HANDLE};
  const VkImageCreateInfo info{
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = {extent.width, extent.height, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .usage = usage,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
  };
  check(gpu, gpu.dfn.CreateImage(gpu.device, &info, VK_NULL_HANDLE, &handle),
        "vkCreateImage()");
  return handle;
}

[[nodiscard]] VkDeviceMemory allocateImageMemory(const Gpu &gpu,
                                                 const VkImage image) {
  VkMemoryRequirements requirements{};
  gpu.dfn.GetImageMemoryRequirements(gpu.device, image, &requirements);
  const uint32_t memoryTypeIndex = gpu.findMemoryType(
      requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  const VkMemoryDedicatedAllocateInfo dedicatedInfo{
      .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
      .image = image,
  };
  const VkMemoryAllocateInfo info{
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &dedicatedInfo,
      .allocationSize = requirements.size,
      .memoryTypeIndex = memoryTypeIndex,
  };
  VkDeviceMemory handle{VK_NULL_HANDLE};
  check(gpu, gpu.dfn.AllocateMemory(gpu.device, &info, VK_NULL_HANDLE, &handle),
        "vkAllocateMemory()");
  if (handle == VK_NULL_HANDLE)
    throw VkFailure(VK_ERROR_OUT_OF_DEVICE_MEMORY, "vkAllocateMemory()");
  const VkResult bindResult =
      gpu.dfn.BindImageMemory(gpu.device, image, handle, 0);
  if (bindResult != VK_SUCCESS) {
    gpu.dfn.FreeMemory(gpu.device, handle, VK_NULL_HANDLE);
    throw VkFailure(bindResult, "vkBindImageMemory()");
  }
  return handle;
}

[[nodiscard]] VkImageView createImageView(const Gpu &gpu, const VkImage image,
                                          const VkFormat format) {
  VkImageView handle{VK_NULL_HANDLE};
  const VkImageViewCreateInfo info{
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = format,
      .subresourceRange =
          {
              .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
              .baseMipLevel = 0,
              .levelCount = 1,
              .baseArrayLayer = 0,
              .layerCount = 1,
          },
  };
  check(gpu,
        gpu.dfn.CreateImageView(gpu.device, &info, VK_NULL_HANDLE, &handle),
        "vkCreateImageView()");
  return handle;
}
} // namespace

Image::Image(const Gpu &gpu, const VkExtent2D extent, const VkFormat format,
             const VkImageUsageFlags usage, ImageMemoryPool *pool)
    : gpu(&gpu), extent(extent), format(format) {
  this->image = createImage(gpu, extent, format, usage);
  try {
    if (pool) {
      VkMemoryRequirements requirements{};
      gpu.dfn.GetImageMemoryRequirements(gpu.device, this->image,
                                         &requirements);
      this->pooledMemory = pool->bind(this->image, requirements);
    } else {
      this->memory = allocateImageMemory(gpu, this->image);
    }
    this->view = createImageView(gpu, this->image, format);
  } catch (...) {
    if (this->memory != VK_NULL_HANDLE)
      gpu.dfn.FreeMemory(gpu.device, this->memory, VK_NULL_HANDLE);
    gpu.dfn.DestroyImage(gpu.device, this->image, VK_NULL_HANDLE);
    this->image = VK_NULL_HANDLE;
    throw;
  }
}

Image::Image(Image &&other) noexcept
    : gpu(other.gpu), image(other.image), view(other.view),
      memory(other.memory), pooledMemory(std::move(other.pooledMemory)),
      extent(other.extent), format(other.format) {
  other.gpu = nullptr;
  other.image = VK_NULL_HANDLE;
  other.view = VK_NULL_HANDLE;
  other.memory = VK_NULL_HANDLE;
}

Image &Image::operator=(Image &&other) noexcept {
  if (this != &other) {
    if (this->gpu) {
      if (this->view != VK_NULL_HANDLE)
        this->gpu->dfn.DestroyImageView(this->gpu->device, this->view,
                                        VK_NULL_HANDLE);
      if (this->image != VK_NULL_HANDLE)
        this->gpu->dfn.DestroyImage(this->gpu->device, this->image,
                                    VK_NULL_HANDLE);
      if (this->memory != VK_NULL_HANDLE)
        this->gpu->dfn.FreeMemory(this->gpu->device, this->memory,
                                  VK_NULL_HANDLE);
    }
    gpu = other.gpu;
    image = other.image;
    view = other.view;
    memory = other.memory;
    pooledMemory = std::move(other.pooledMemory);
    extent = other.extent;
    format = other.format;
    other.gpu = nullptr;
    other.image = VK_NULL_HANDLE;
    other.view = VK_NULL_HANDLE;
    other.memory = VK_NULL_HANDLE;
  }
  return *this;
}

Image::~Image() {
  if (!this->gpu)
    return;
  if (this->view != VK_NULL_HANDLE)
    this->gpu->dfn.DestroyImageView(this->gpu->device, this->view,
                                    VK_NULL_HANDLE);
  if (this->image != VK_NULL_HANDLE)
    this->gpu->dfn.DestroyImage(this->gpu->device, this->image, VK_NULL_HANDLE);
  if (this->memory != VK_NULL_HANDLE)
    this->gpu->dfn.FreeMemory(this->gpu->device, this->memory, VK_NULL_HANDLE);
}

namespace {
[[nodiscard]] VkBuffer createBuffer(const Gpu &gpu, const size_t size,
                                    const VkBufferUsageFlags usage) {
  VkBuffer handle{VK_NULL_HANDLE};
  const VkBufferCreateInfo info{
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = size,
      .usage = usage,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
  };
  check(gpu, gpu.dfn.CreateBuffer(gpu.device, &info, VK_NULL_HANDLE, &handle),
        "vkCreateBuffer()");
  return handle;
}

void copyToBuffer(const Gpu &gpu, const VkDeviceMemory memory, const void *data,
                  const size_t size) {
  if (!data || size == 0)
    return;
  void *mapped{nullptr};
  check(gpu, gpu.dfn.MapMemory(gpu.device, memory, 0, size, 0, &mapped),
        "vkMapMemory()");
  std::memcpy(mapped, data, size);
  gpu.dfn.UnmapMemory(gpu.device, memory);
}
} // namespace

Buffer::Buffer(const Gpu &gpu, const void *data, const size_t size,
               const VkBufferUsageFlags usage)
    : gpu(&gpu), buffer(createBuffer(gpu, size, usage)), size(size) {
  try {
    VkMemoryRequirements requirements{};
    gpu.dfn.GetBufferMemoryRequirements(gpu.device, this->buffer,
                                        &requirements);
    const uint32_t memoryTypeIndex = gpu.findMemoryType(
        requirements.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    const VkMemoryAllocateInfo info{
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = requirements.size,
        .memoryTypeIndex = memoryTypeIndex,
    };
    check(gpu,
          gpu.dfn.AllocateMemory(gpu.device, &info, VK_NULL_HANDLE,
                                 &this->memory),
          "vkAllocateMemory()");
    if (this->memory == VK_NULL_HANDLE)
      throw VkFailure(VK_ERROR_OUT_OF_DEVICE_MEMORY, "vkAllocateMemory()");
    check(gpu,
          gpu.dfn.BindBufferMemory(gpu.device, this->buffer, this->memory, 0),
          "vkBindBufferMemory()");
    copyToBuffer(gpu, this->memory, data, size);
  } catch (...) {
    if (this->memory != VK_NULL_HANDLE)
      gpu.dfn.FreeMemory(gpu.device, this->memory, VK_NULL_HANDLE);
    gpu.dfn.DestroyBuffer(gpu.device, this->buffer, VK_NULL_HANDLE);
    this->buffer = VK_NULL_HANDLE;
    this->memory = VK_NULL_HANDLE;
    throw;
  }
}

Buffer::Buffer(Buffer &&other) noexcept
    : gpu(other.gpu), buffer(other.buffer), memory(other.memory),
      size(other.size) {
  other.gpu = nullptr;
  other.buffer = VK_NULL_HANDLE;
  other.memory = VK_NULL_HANDLE;
}

Buffer &Buffer::operator=(Buffer &&other) noexcept {
  if (this != &other) {
    if (this->gpu) {
      if (this->buffer != VK_NULL_HANDLE)
        this->gpu->dfn.DestroyBuffer(this->gpu->device, this->buffer,
                                     VK_NULL_HANDLE);
      if (this->memory != VK_NULL_HANDLE)
        this->gpu->dfn.FreeMemory(this->gpu->device, this->memory,
                                  VK_NULL_HANDLE);
    }
    gpu = other.gpu;
    buffer = other.buffer;
    memory = other.memory;
    size = other.size;
    other.gpu = nullptr;
    other.buffer = VK_NULL_HANDLE;
    other.memory = VK_NULL_HANDLE;
  }
  return *this;
}

Buffer::~Buffer() {
  if (!this->gpu)
    return;
  if (this->buffer != VK_NULL_HANDLE)
    this->gpu->dfn.DestroyBuffer(this->gpu->device, this->buffer,
                                 VK_NULL_HANDLE);
  if (this->memory != VK_NULL_HANDLE)
    this->gpu->dfn.FreeMemory(this->gpu->device, this->memory, VK_NULL_HANDLE);
}

void Buffer::write(const Gpu &gpu, const void *data, const size_t length) {
  if (length > this->size)
    throw Failure("buffer write exceeds allocation size");
  copyToBuffer(gpu, this->memory, data, length);
}

Sampler::Sampler(const Gpu &gpu, const VkSamplerAddressMode mode,
                 const VkCompareOp compare, const bool white)
    : gpu(&gpu) {
  const VkSamplerCreateInfo info{
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = VK_FILTER_LINEAR,
      .minFilter = VK_FILTER_LINEAR,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
      .addressModeU = mode,
      .addressModeV = mode,
      .addressModeW = mode,
      .compareOp = compare,
      .maxLod = VK_LOD_CLAMP_NONE,
      .borderColor = white ? VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE
                           : VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
  };
  check(
      gpu,
      gpu.dfn.CreateSampler(gpu.device, &info, VK_NULL_HANDLE, &this->sampler),
      "vkCreateSampler()");
}

Sampler::Sampler(Sampler &&other) noexcept
    : gpu(other.gpu), sampler(other.sampler) {
  other.gpu = nullptr;
  other.sampler = VK_NULL_HANDLE;
}

Sampler &Sampler::operator=(Sampler &&other) noexcept {
  if (this != &other) {
    if (this->gpu && this->sampler != VK_NULL_HANDLE)
      this->gpu->dfn.DestroySampler(this->gpu->device, this->sampler,
                                    VK_NULL_HANDLE);
    gpu = other.gpu;
    sampler = other.sampler;
    other.gpu = nullptr;
    other.sampler = VK_NULL_HANDLE;
  }
  return *this;
}

Sampler::~Sampler() {
  if (this->gpu && this->sampler != VK_NULL_HANDLE)
    this->gpu->dfn.DestroySampler(this->gpu->device, this->sampler,
                                  VK_NULL_HANDLE);
}

DescriptorPool::DescriptorPool(const Gpu &gpu, const DescriptorLimits &limits)
    : gpu(&gpu) {
  const std::array<VkDescriptorPoolSize, 4> sizes{{
      {.type = VK_DESCRIPTOR_TYPE_SAMPLER, .descriptorCount = limits.samplers},
      {.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
       .descriptorCount = limits.sampledImages},
      {.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
       .descriptorCount = limits.storageImages},
      {.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
       .descriptorCount = limits.uniformBuffers},
  }};
  const VkDescriptorPoolCreateInfo info{
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
      .maxSets = limits.sets,
      .poolSizeCount = static_cast<uint32_t>(sizes.size()),
      .pPoolSizes = sizes.data(),
  };
  check(gpu,
        gpu.dfn.CreateDescriptorPool(gpu.device, &info, VK_NULL_HANDLE,
                                     &this->pool),
        "vkCreateDescriptorPool()");
}

DescriptorPool::DescriptorPool(DescriptorPool &&other) noexcept
    : gpu(other.gpu), pool(other.pool) {
  other.gpu = nullptr;
  other.pool = VK_NULL_HANDLE;
}

DescriptorPool &DescriptorPool::operator=(DescriptorPool &&other) noexcept {
  if (this != &other) {
    if (this->gpu && this->pool != VK_NULL_HANDLE)
      this->gpu->dfn.DestroyDescriptorPool(this->gpu->device, this->pool,
                                           VK_NULL_HANDLE);
    gpu = other.gpu;
    pool = other.pool;
    other.gpu = nullptr;
    other.pool = VK_NULL_HANDLE;
  }
  return *this;
}

DescriptorPool::~DescriptorPool() {
  if (this->gpu && this->pool != VK_NULL_HANDLE)
    this->gpu->dfn.DestroyDescriptorPool(this->gpu->device, this->pool,
                                         VK_NULL_HANDLE);
}

Shader::Shader(const Gpu &gpu, const std::vector<uint8_t> &code,
               const ShaderContract &contract)
    : gpu(&gpu), shaderContract(contract) {
  VkShaderModule module{VK_NULL_HANDLE};
  const VkShaderModuleCreateInfo moduleInfo{
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = code.size(),
      .pCode = reinterpret_cast<const uint32_t *>(code.data()),
  };
  check(gpu,
        gpu.dfn.CreateShaderModule(gpu.device, &moduleInfo, VK_NULL_HANDLE,
                                   &module),
        "vkCreateShaderModule()");
  try {
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    bindings.reserve(contract.uniformBuffers + contract.samplers +
                     contract.sampledImages + contract.storageImages);
    for (size_t index = 0; index < contract.uniformBuffers; ++index)
      bindings.push_back({
          .binding = static_cast<uint32_t>(index),
          .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
          .descriptorCount = 1,
          .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      });
    for (size_t index = 0; index < contract.samplers; ++index)
      bindings.push_back({
          .binding = static_cast<uint32_t>(index + 16U),
          .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
          .descriptorCount = 1,
          .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      });
    for (size_t index = 0; index < contract.sampledImages; ++index)
      bindings.push_back({
          .binding = static_cast<uint32_t>(index + 32U),
          .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
          .descriptorCount = 1,
          .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      });
    for (size_t index = 0; index < contract.storageImages; ++index)
      bindings.push_back({
          .binding = static_cast<uint32_t>(index + 48U),
          .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
          .descriptorCount = 1,
          .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      });
    const VkDescriptorSetLayoutCreateInfo setLayoutInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = static_cast<uint32_t>(bindings.size()),
        .pBindings = bindings.data(),
    };
    check(gpu,
          gpu.dfn.CreateDescriptorSetLayout(gpu.device, &setLayoutInfo,
                                            VK_NULL_HANDLE,
                                            &this->setLayoutHandle),
          "vkCreateDescriptorSetLayout()");

    const VkPipelineLayoutCreateInfo pipelineLayoutInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &this->setLayoutHandle,
    };
    check(gpu,
          gpu.dfn.CreatePipelineLayout(gpu.device, &pipelineLayoutInfo,
                                       VK_NULL_HANDLE, &this->layout),
          "vkCreatePipelineLayout()");

    const VkPipelineShaderStageCreateInfo stageInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_COMPUTE_BIT,
        .module = module,
        .pName = "main",
    };
    const VkComputePipelineCreateInfo pipelineInfo{
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = stageInfo,
        .layout = this->layout,
    };
    const VkResult result = gpu.dfn.CreateComputePipelines(
        gpu.device, VK_NULL_HANDLE, 1, &pipelineInfo, VK_NULL_HANDLE,
        &this->pipelineHandle);
    gpu.dfn.DestroyShaderModule(gpu.device, module, VK_NULL_HANDLE);
    module = VK_NULL_HANDLE;
    check(gpu, result, "vkCreateComputePipelines()");
  } catch (...) {
    if (module != VK_NULL_HANDLE)
      gpu.dfn.DestroyShaderModule(gpu.device, module, VK_NULL_HANDLE);
    if (this->layout != VK_NULL_HANDLE)
      gpu.dfn.DestroyPipelineLayout(gpu.device, this->layout, VK_NULL_HANDLE);
    if (this->setLayoutHandle != VK_NULL_HANDLE)
      gpu.dfn.DestroyDescriptorSetLayout(gpu.device, this->setLayoutHandle,
                                         VK_NULL_HANDLE);
    throw;
  }
}

Shader::Shader(Shader &&other) noexcept
    : gpu(other.gpu), setLayoutHandle(other.setLayoutHandle),
      layout(other.layout), pipelineHandle(other.pipelineHandle),
      shaderContract(other.shaderContract) {
  other.gpu = nullptr;
  other.setLayoutHandle = VK_NULL_HANDLE;
  other.layout = VK_NULL_HANDLE;
  other.pipelineHandle = VK_NULL_HANDLE;
}

Shader &Shader::operator=(Shader &&other) noexcept {
  if (this != &other) {
    if (this->gpu) {
      if (this->pipelineHandle != VK_NULL_HANDLE)
        this->gpu->dfn.DestroyPipeline(this->gpu->device, this->pipelineHandle,
                                       VK_NULL_HANDLE);
      if (this->layout != VK_NULL_HANDLE)
        this->gpu->dfn.DestroyPipelineLayout(this->gpu->device, this->layout,
                                             VK_NULL_HANDLE);
      if (this->setLayoutHandle != VK_NULL_HANDLE)
        this->gpu->dfn.DestroyDescriptorSetLayout(
            this->gpu->device, this->setLayoutHandle, VK_NULL_HANDLE);
    }
    gpu = other.gpu;
    setLayoutHandle = other.setLayoutHandle;
    layout = other.layout;
    pipelineHandle = other.pipelineHandle;
    shaderContract = other.shaderContract;
    other.gpu = nullptr;
    other.setLayoutHandle = VK_NULL_HANDLE;
    other.layout = VK_NULL_HANDLE;
    other.pipelineHandle = VK_NULL_HANDLE;
  }
  return *this;
}

Shader::~Shader() {
  if (!this->gpu)
    return;
  if (this->pipelineHandle != VK_NULL_HANDLE)
    this->gpu->dfn.DestroyPipeline(this->gpu->device, this->pipelineHandle,
                                   VK_NULL_HANDLE);
  if (this->layout != VK_NULL_HANDLE)
    this->gpu->dfn.DestroyPipelineLayout(this->gpu->device, this->layout,
                                         VK_NULL_HANDLE);
  if (this->setLayoutHandle != VK_NULL_HANDLE)
    this->gpu->dfn.DestroyDescriptorSetLayout(
        this->gpu->device, this->setLayoutHandle, VK_NULL_HANDLE);
}

DescriptorSet::DescriptorSet(const Gpu &gpu, const VkDescriptorPool pool,
                             const Shader &shader,
                             const std::span<const Image *const> sampledImages,
                             const std::span<const Image *const> storageImages,
                             const std::span<const VkSampler> samplers,
                             const std::span<const VkBuffer> uniformBuffers)
    : gpu(&gpu), ownerPool(pool) {
  const VkDescriptorSetLayout setLayout = shader.setLayout();
  const VkDescriptorSetAllocateInfo allocateInfo{
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = pool,
      .descriptorSetCount = 1,
      .pSetLayouts = &setLayout,
  };
  check(gpu,
        gpu.dfn.AllocateDescriptorSets(gpu.device, &allocateInfo, &this->set),
        "vkAllocateDescriptorSets()");

  std::vector<VkDescriptorBufferInfo> bufferInfos;
  bufferInfos.reserve(uniformBuffers.size());
  for (const VkBuffer buffer : uniformBuffers)
    bufferInfos.push_back({
        .buffer = buffer,
        .offset = 0,
        .range = VK_WHOLE_SIZE,
    });

  std::vector<VkDescriptorImageInfo> imageInfos;
  imageInfos.reserve(samplers.size() + sampledImages.size() +
                     storageImages.size());
  for (const VkSampler sampler : samplers)
    imageInfos.push_back({
        .sampler = sampler,
        .imageView = VK_NULL_HANDLE,
        .imageLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    });
  const size_t samplerCount = samplers.size();
  for (const Image *const image : sampledImages)
    imageInfos.push_back({
        .sampler = VK_NULL_HANDLE,
        .imageView = image->imageView(),
        .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
    });
  const size_t sampledCount = sampledImages.size();
  for (const Image *const image : storageImages)
    imageInfos.push_back({
        .sampler = VK_NULL_HANDLE,
        .imageView = image->imageView(),
        .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
    });

  std::vector<VkWriteDescriptorSet> writes;
  writes.reserve(bufferInfos.size() + imageInfos.size());
  for (size_t index = 0; index < bufferInfos.size(); ++index)
    writes.push_back({
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = this->set,
        .dstBinding = static_cast<uint32_t>(index),
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        .pBufferInfo = &bufferInfos.at(index),
    });
  for (size_t index = 0; index < samplerCount; ++index)
    writes.push_back({
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = this->set,
        .dstBinding = static_cast<uint32_t>(16U + index),
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
        .pImageInfo = &imageInfos.at(index),
    });
  for (size_t index = 0; index < sampledCount; ++index)
    writes.push_back({
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = this->set,
        .dstBinding = static_cast<uint32_t>(32U + index),
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
        .pImageInfo = &imageInfos.at(samplerCount + index),
    });
  for (size_t index = 0; index < storageImages.size(); ++index)
    writes.push_back({
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = this->set,
        .dstBinding = static_cast<uint32_t>(48U + index),
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        .pImageInfo = &imageInfos.at(samplerCount + sampledCount + index),
    });

  gpu.dfn.UpdateDescriptorSets(gpu.device, static_cast<uint32_t>(writes.size()),
                               writes.data(), 0, VK_NULL_HANDLE);
}

DescriptorSet::DescriptorSet(DescriptorSet &&other) noexcept
    : gpu(other.gpu), ownerPool(other.ownerPool), set(other.set) {
  other.gpu = nullptr;
  other.set = VK_NULL_HANDLE;
}

DescriptorSet &DescriptorSet::operator=(DescriptorSet &&other) noexcept {
  if (this != &other) {
    if (this->gpu && this->set != VK_NULL_HANDLE)
      this->gpu->dfn.FreeDescriptorSets(this->gpu->device, this->ownerPool, 1,
                                        &this->set);
    gpu = other.gpu;
    ownerPool = other.ownerPool;
    set = other.set;
    other.gpu = nullptr;
    other.set = VK_NULL_HANDLE;
  }
  return *this;
}

DescriptorSet::~DescriptorSet() {
  if (this->gpu && this->set != VK_NULL_HANDLE)
    this->gpu->dfn.FreeDescriptorSets(this->gpu->device, this->ownerPool, 1,
                                      &this->set);
}

Fence::Fence(const Gpu &gpu) : gpu(&gpu) {
  const VkFenceCreateInfo info{
      .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
  };
  check(gpu,
        gpu.dfn.CreateFence(gpu.device, &info, VK_NULL_HANDLE, &this->fence),
        "vkCreateFence()");
}

Fence::Fence(Fence &&other) noexcept : gpu(other.gpu), fence(other.fence) {
  other.gpu = nullptr;
  other.fence = VK_NULL_HANDLE;
}

Fence &Fence::operator=(Fence &&other) noexcept {
  if (this != &other) {
    if (this->gpu && this->fence != VK_NULL_HANDLE)
      this->gpu->dfn.DestroyFence(this->gpu->device, this->fence,
                                  VK_NULL_HANDLE);
    gpu = other.gpu;
    fence = other.fence;
    other.gpu = nullptr;
    other.fence = VK_NULL_HANDLE;
  }
  return *this;
}

Fence::~Fence() {
  if (this->gpu && this->fence != VK_NULL_HANDLE)
    this->gpu->dfn.DestroyFence(this->gpu->device, this->fence, VK_NULL_HANDLE);
}

void Fence::reset(const Gpu &gpu) {
  check(gpu, gpu.dfn.ResetFences(gpu.device, 1, &this->fence),
        "vkResetFences()");
}

bool Fence::wait(const Gpu &gpu, const uint64_t timeoutNs) const {
  const VkResult result =
      gpu.dfn.WaitForFences(gpu.device, 1, &this->fence, VK_TRUE, timeoutNs);
  if (result == VK_TIMEOUT)
    return false;
  check(gpu, result, "vkWaitForFences()");
  return true;
}

TimelineSemaphore::TimelineSemaphore(const Gpu &gpu, const uint64_t initial)
    : gpu(&gpu) {
  const VkSemaphoreTypeCreateInfo typeInfo{
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
      .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
      .initialValue = initial,
  };
  const VkSemaphoreCreateInfo info{
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
      .pNext = &typeInfo,
  };
  check(gpu,
        gpu.dfn.CreateSemaphore(gpu.device, &info, VK_NULL_HANDLE,
                                &this->semaphore),
        "vkCreateSemaphore()");
}

TimelineSemaphore::TimelineSemaphore(TimelineSemaphore &&other) noexcept
    : gpu(other.gpu), semaphore(other.semaphore) {
  other.gpu = nullptr;
  other.semaphore = VK_NULL_HANDLE;
}

TimelineSemaphore &
TimelineSemaphore::operator=(TimelineSemaphore &&other) noexcept {
  if (this != &other) {
    if (this->gpu && this->semaphore != VK_NULL_HANDLE)
      this->gpu->dfn.DestroySemaphore(this->gpu->device, this->semaphore,
                                      VK_NULL_HANDLE);
    gpu = other.gpu;
    semaphore = other.semaphore;
    other.gpu = nullptr;
    other.semaphore = VK_NULL_HANDLE;
  }
  return *this;
}

TimelineSemaphore::~TimelineSemaphore() {
  if (this->gpu && this->semaphore != VK_NULL_HANDLE)
    this->gpu->dfn.DestroySemaphore(this->gpu->device, this->semaphore,
                                    VK_NULL_HANDLE);
}

namespace {
[[nodiscard]] VkCommandBuffer allocateCommandBuffer(const Gpu &gpu) {
  VkCommandBuffer handle{VK_NULL_HANDLE};
  const VkCommandBufferAllocateInfo info{
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = gpu.pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
  };
  check(gpu, gpu.dfn.AllocateCommandBuffers(gpu.device, &info, &handle),
        "vkAllocateCommandBuffers()");
  if (gpu.setLoaderData) {
    const VkResult result = gpu.setLoaderData(gpu.device, handle);
    if (result != VK_SUCCESS)
      throw VkFailure(result, "vkSetDeviceLoaderData()");
  }
  return handle;
}
} // namespace

CommandBuffer::CommandBuffer(const Gpu &gpu)
    : gpu(&gpu), commandBuffer(allocateCommandBuffer(gpu)) {}

CommandBuffer::CommandBuffer(CommandBuffer &&other) noexcept
    : gpu(other.gpu), commandBuffer(other.commandBuffer) {
  other.gpu = nullptr;
  other.commandBuffer = VK_NULL_HANDLE;
}

CommandBuffer &CommandBuffer::operator=(CommandBuffer &&other) noexcept {
  if (this != &other) {
    if (this->gpu && this->commandBuffer != VK_NULL_HANDLE)
      this->gpu->dfn.FreeCommandBuffers(this->gpu->device, this->gpu->pool, 1,
                                        &this->commandBuffer);
    gpu = other.gpu;
    commandBuffer = other.commandBuffer;
    other.gpu = nullptr;
    other.commandBuffer = VK_NULL_HANDLE;
  }
  return *this;
}

CommandBuffer::~CommandBuffer() {
  if (this->gpu && this->commandBuffer != VK_NULL_HANDLE)
    this->gpu->dfn.FreeCommandBuffers(this->gpu->device, this->gpu->pool, 1,
                                      &this->commandBuffer);
}

void CommandBuffer::begin(const Gpu &gpu) const {
  // Cached prepass/compute buffers are recorded once and resubmitted many
  // times while a previous submission may still be pending, so ONE_TIME_SUBMIT
  // would violate vkCmdBuffer usage rules.
  const VkCommandBufferBeginInfo info{
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT,
  };
  check(gpu, gpu.dfn.BeginCommandBuffer(this->commandBuffer, &info),
        "vkBeginCommandBuffer()");
}

void CommandBuffer::end(const Gpu &gpu) const {
  check(gpu, gpu.dfn.EndCommandBuffer(this->commandBuffer),
        "vkEndCommandBuffer()");
}

void CommandBuffer::insertBarriers(
    const Gpu &gpu,
    const std::span<const VkImageMemoryBarrier> barriers) const {
  gpu.dfn.CmdPipelineBarrier(
      this->commandBuffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
      VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, VK_NULL_HANDLE, 0,
      VK_NULL_HANDLE, static_cast<uint32_t>(barriers.size()), barriers.data());
}

void CommandBuffer::blit(
    const Gpu &gpu, const std::span<const VkImageMemoryBarrier> preBarriers,
    const VkImage source, const VkImage destination, const VkExtent2D extent,
    const std::span<const VkImageMemoryBarrier> postBarriers) const {
  this->blit(gpu, preBarriers, source, destination, extent, extent,
             postBarriers);
}

void CommandBuffer::blit(
    const Gpu &gpu, const std::span<const VkImageMemoryBarrier> preBarriers,
    const VkImage source, const VkImage destination, const VkExtent2D srcExtent,
    const VkExtent2D dstExtent,
    const std::span<const VkImageMemoryBarrier> postBarriers) const {
  gpu.dfn.CmdPipelineBarrier(
      this->commandBuffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
      VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, VK_NULL_HANDLE, 0, VK_NULL_HANDLE,
      static_cast<uint32_t>(preBarriers.size()), preBarriers.data());

  const VkImageBlit region{
      .srcSubresource =
          {
              .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
              .layerCount = 1,
          },
      .srcOffsets =
          {
              {0, 0, 0},
              {static_cast<int32_t>(srcExtent.width),
               static_cast<int32_t>(srcExtent.height), 1},
          },
      .dstSubresource =
          {
              .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
              .layerCount = 1,
          },
      .dstOffsets =
          {
              {0, 0, 0},
              {static_cast<int32_t>(dstExtent.width),
               static_cast<int32_t>(dstExtent.height), 1},
          },
  };
  gpu.dfn.CmdBlitImage(this->commandBuffer, source,
                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, destination,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region,
                       VK_FILTER_LINEAR);

  gpu.dfn.CmdPipelineBarrier(
      this->commandBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, VK_NULL_HANDLE, 0,
      VK_NULL_HANDLE, static_cast<uint32_t>(postBarriers.size()),
      postBarriers.data());
}

void CommandBuffer::dispatch(
    const Gpu &gpu, const Shader &shader, const VkDescriptorSet set,
    const std::span<const VkImageMemoryBarrier> barriers, const uint32_t x,
    const uint32_t y, const uint32_t z) const {
  gpu.dfn.CmdPipelineBarrier(
      this->commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, VK_NULL_HANDLE, 0,
      VK_NULL_HANDLE, static_cast<uint32_t>(barriers.size()), barriers.data());
  gpu.dfn.CmdBindPipeline(this->commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                          shader.pipeline());
  gpu.dfn.CmdBindDescriptorSets(
      this->commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
      shader.pipelineLayout(), 0, 1, &set, 0, VK_NULL_HANDLE);
  gpu.dfn.CmdDispatch(this->commandBuffer, x, y, z);
}

void CommandBuffer::submit(const Gpu &gpu,
                           const std::span<const VkSemaphore> waitSemaphores,
                           const VkSemaphore waitTimeline,
                           const uint64_t waitValue,
                           const std::span<const VkSemaphore> signalSemaphores,
                           const VkSemaphore signalTimeline,
                           const uint64_t signalValue,
                           const VkFence fence) const {
  std::vector<VkSemaphore> waits(waitSemaphores.begin(), waitSemaphores.end());
  std::vector<uint64_t> waitValues(waits.size(), 0U);
  std::vector<VkPipelineStageFlags> stages(waits.size(),
                                           VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
  if (waitTimeline != VK_NULL_HANDLE) {
    waits.push_back(waitTimeline);
    waitValues.push_back(waitValue);
    stages.push_back(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
  }

  std::vector<VkSemaphore> signals(signalSemaphores.begin(),
                                   signalSemaphores.end());
  std::vector<uint64_t> signalValues(signals.size(), 0U);
  if (signalTimeline != VK_NULL_HANDLE) {
    signals.push_back(signalTimeline);
    signalValues.push_back(signalValue);
  }

  const VkTimelineSemaphoreSubmitInfo timelineInfo{
      .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
      .waitSemaphoreValueCount = static_cast<uint32_t>(waitValues.size()),
      .pWaitSemaphoreValues = waitValues.data(),
      .signalSemaphoreValueCount = static_cast<uint32_t>(signalValues.size()),
      .pSignalSemaphoreValues = signalValues.data(),
  };
  const VkSubmitInfo info{
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .pNext =
          (waitTimeline != VK_NULL_HANDLE || signalTimeline != VK_NULL_HANDLE)
              ? &timelineInfo
              : nullptr,
      .waitSemaphoreCount = static_cast<uint32_t>(waits.size()),
      .pWaitSemaphores = waits.data(),
      .pWaitDstStageMask = stages.data(),
      .commandBufferCount = 1,
      .pCommandBuffers = &this->commandBuffer,
      .signalSemaphoreCount = static_cast<uint32_t>(signals.size()),
      .pSignalSemaphores = signals.data(),
  };
  {
    const std::lock_guard lock(gpu.queueMutex);
    check(gpu, gpu.dfn.QueueSubmit(gpu.queue, 1, &info, fence),
          "vkQueueSubmit()");
  }
}

[[nodiscard]] VkImageMemoryBarrier barrier(const VkImage image,
                                           const VkAccessFlags srcAccess,
                                           const VkAccessFlags dstAccess,
                                           const VkImageLayout oldLayout,
                                           const VkImageLayout newLayout) {
  return VkImageMemoryBarrier{
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
      .srcAccessMask = srcAccess,
      .dstAccessMask = dstAccess,
      .oldLayout = oldLayout,
      .newLayout = newLayout,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = image,
      .subresourceRange =
          {
              .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
              .baseMipLevel = 0,
              .levelCount = 1,
              .baseArrayLayer = 0,
              .layerCount = 1,
          },
  };
}

[[nodiscard]] std::unique_ptr<ModelPipelines>
buildModelPipelines(const Gpu &gpu, const ModelShaders &shaders) {
  auto pipeline = std::make_unique<ModelPipelines>(ModelPipelines{
      .mipmaps = Shader(gpu, shaders.mipmaps.spirv, shaders.mipmaps.contract),
      .generate =
          Shader(gpu, shaders.generate.spirv, shaders.generate.contract),
      .generateHdr =
          Shader(gpu, shaders.generateHdr.spirv, shaders.generateHdr.contract),
      .alpha =
          {
              Shader(gpu, shaders.alpha[0].spirv, shaders.alpha[0].contract),
              Shader(gpu, shaders.alpha[1].spirv, shaders.alpha[1].contract),
              Shader(gpu, shaders.alpha[2].spirv, shaders.alpha[2].contract),
              Shader(gpu, shaders.alpha[3].spirv, shaders.alpha[3].contract),
          },
      .beta =
          {
              Shader(gpu, shaders.beta[0].spirv, shaders.beta[0].contract),
              Shader(gpu, shaders.beta[1].spirv, shaders.beta[1].contract),
              Shader(gpu, shaders.beta[2].spirv, shaders.beta[2].contract),
              Shader(gpu, shaders.beta[3].spirv, shaders.beta[3].contract),
              Shader(gpu, shaders.beta[4].spirv, shaders.beta[4].contract),
          },
      .gamma =
          {
              Shader(gpu, shaders.gamma[0].spirv, shaders.gamma[0].contract),
              Shader(gpu, shaders.gamma[1].spirv, shaders.gamma[1].contract),
              Shader(gpu, shaders.gamma[2].spirv, shaders.gamma[2].contract),
              Shader(gpu, shaders.gamma[3].spirv, shaders.gamma[3].contract),
              Shader(gpu, shaders.gamma[4].spirv, shaders.gamma[4].contract),
          },
      .delta =
          {
              Shader(gpu, shaders.delta[0].spirv, shaders.delta[0].contract),
              Shader(gpu, shaders.delta[1].spirv, shaders.delta[1].contract),
              Shader(gpu, shaders.delta[2].spirv, shaders.delta[2].contract),
              Shader(gpu, shaders.delta[3].spirv, shaders.delta[3].contract),
              Shader(gpu, shaders.delta[4].spirv, shaders.delta[4].contract),
              Shader(gpu, shaders.delta[5].spirv, shaders.delta[5].contract),
              Shader(gpu, shaders.delta[6].spirv, shaders.delta[6].contract),
              Shader(gpu, shaders.delta[7].spirv, shaders.delta[7].contract),
              Shader(gpu, shaders.delta[8].spirv, shaders.delta[8].contract),
              Shader(gpu, shaders.delta[9].spirv, shaders.delta[9].contract),
          },
  });
  log("model pipelines created");
  return pipeline;
}

} // namespace unifg

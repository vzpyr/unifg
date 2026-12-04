#pragma once

#ifndef VK_USE_PLATFORM_XLIB_KHR
#define VK_USE_PLATFORM_XLIB_KHR
#endif
#ifndef VK_USE_PLATFORM_XCB_KHR
#define VK_USE_PLATFORM_XCB_KHR
#endif

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>
#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>

namespace unifg {

constexpr std::string_view unifgVersion = "0.1.0";

struct Failure : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct VkFailure : Failure {
  VkFailure(const VkResult result, const std::string &message)
      : Failure(message + " (error " + std::to_string(result) + ")"),
        result(result) {}
  [[nodiscard]] VkResult error() const { return this->result; }

private:
  VkResult result;
};

enum class Model : uint8_t {
  Quality,
  Performance,
  Afmf,
};

[[nodiscard]] constexpr bool isLsfgModel(const Model model) noexcept {
  return model == Model::Quality || model == Model::Performance;
}

[[nodiscard]] constexpr bool isAfmfModel(const Model model) noexcept {
  return model == Model::Afmf;
}

enum class Encoding : uint8_t {
  Sdr8,
  SdrHighPrecision,
};

enum class AfmfPerformanceMode : uint8_t {
  Auto,
  Quality,
  Performance,
};

enum class AfmfSearchMode : uint8_t {
  Auto,
  Standard,
  High,
};

enum class AfmfFastMotion : uint8_t {
  Blend,
  Repeat,
};

struct Config {
  AfmfFastMotion afmfFastMotion{AfmfFastMotion::Blend};
  bool afmfGovernor{true};
  bool afmfHudDetection{true};
  AfmfPerformanceMode afmfPerformanceMode{AfmfPerformanceMode::Auto};
  AfmfSearchMode afmfSearchMode{AfmfSearchMode::Auto};
  uint32_t afmfStaticBlockSad{128};
  bool debugMotionFlow{false};
  std::string dll;
  float flow{0.8F};
  bool fpsOverlay{true};
  bool frameGeneration{false};
  float minFps{0.0F};
  Model model{Model::Quality};
  size_t multiplier{2};
};

enum class StatusKind : uint8_t {
  Off,
  On,
  Error,
};

struct LayerStatus {
  StatusKind kind{StatusKind::Off};
  std::string message;
};

void log(const std::string &message);
[[noreturn]] void fatal(const std::string &message);

Config &config();
void loadConfig();
void saveConfig();
void validateConfig();

LayerStatus status();
void setStatus(const StatusKind kind, const std::string &message = {});
void reportError(const std::string &message);

std::mutex &stateMutex();
std::atomic<uint64_t> &realPresentCount();
std::atomic<uint64_t> &generatedPresentCount();
std::atomic<bool> &recreationRequested();
std::atomic<uint64_t> &configRevision();

struct ShaderSpec {
  uint32_t logicalId;
  size_t sampledImages;
  size_t storageImages;
  size_t uniformBuffers;
  size_t samplers;
};

struct ShaderContract {
  size_t sampledImages{0};
  size_t storageImages{0};
  size_t uniformBuffers{0};
  size_t samplers{0};
};

struct LoadedShader {
  std::vector<uint8_t> spirv;
  ShaderContract contract;
};

struct ModelShaders {
  LoadedShader mipmaps;
  LoadedShader generate;
  LoadedShader generateHdr;
  std::array<LoadedShader, 4> alpha;
  std::array<LoadedShader, 5> beta;
  std::array<LoadedShader, 5> gamma;
  std::array<LoadedShader, 10> delta;
};

std::span<const ShaderSpec> shaderSpecs(const Model model);
void validateModel(const std::string &dll);
ModelShaders loadModelShaders(const std::string &dll, const Model model);

struct InstanceFuncs {
  PFN_vkDestroyInstance DestroyInstance;
  PFN_vkEnumeratePhysicalDevices EnumeratePhysicalDevices;
  PFN_vkEnumeratePhysicalDeviceGroups EnumeratePhysicalDeviceGroups;
  PFN_vkGetPhysicalDeviceQueueFamilyProperties
      GetPhysicalDeviceQueueFamilyProperties;
  PFN_vkGetPhysicalDeviceProperties GetPhysicalDeviceProperties;
  PFN_vkGetPhysicalDeviceFeatures2 GetPhysicalDeviceFeatures2;
  PFN_vkGetPhysicalDeviceProperties2 GetPhysicalDeviceProperties2;
  PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties;
  PFN_vkGetPhysicalDeviceFormatProperties GetPhysicalDeviceFormatProperties;
  PFN_vkEnumerateDeviceExtensionProperties EnumerateDeviceExtensionProperties;
  PFN_vkCreateDevice CreateDevice;
  PFN_vkGetDeviceProcAddr GetDeviceProcAddr;
  PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR
      GetPhysicalDeviceSurfaceCapabilitiesKHR;
  PFN_vkGetPhysicalDeviceSurfacePresentModesKHR
      GetPhysicalDeviceSurfacePresentModesKHR;
  PFN_vkDestroySurfaceKHR DestroySurfaceKHR;
  PFN_vkCreateXlibSurfaceKHR CreateXlibSurfaceKHR;
  PFN_vkCreateXcbSurfaceKHR CreateXcbSurfaceKHR;
};

struct DeviceFuncs {
  PFN_vkGetDeviceQueue GetDeviceQueue;
  PFN_vkDeviceWaitIdle DeviceWaitIdle;
  PFN_vkCreateCommandPool CreateCommandPool;
  PFN_vkDestroyCommandPool DestroyCommandPool;
  PFN_vkCreateDescriptorPool CreateDescriptorPool;
  PFN_vkDestroyDescriptorPool DestroyDescriptorPool;
  PFN_vkAllocateDescriptorSets AllocateDescriptorSets;
  PFN_vkFreeDescriptorSets FreeDescriptorSets;
  PFN_vkUpdateDescriptorSets UpdateDescriptorSets;
  PFN_vkCreateDescriptorSetLayout CreateDescriptorSetLayout;
  PFN_vkDestroyDescriptorSetLayout DestroyDescriptorSetLayout;
  PFN_vkCreateBuffer CreateBuffer;
  PFN_vkDestroyBuffer DestroyBuffer;
  PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements;
  PFN_vkAllocateMemory AllocateMemory;
  PFN_vkFreeMemory FreeMemory;
  PFN_vkBindBufferMemory BindBufferMemory;
  PFN_vkMapMemory MapMemory;
  PFN_vkUnmapMemory UnmapMemory;
  PFN_vkCreateImage CreateImage;
  PFN_vkDestroyImage DestroyImage;
  PFN_vkGetImageMemoryRequirements GetImageMemoryRequirements;
  PFN_vkBindImageMemory BindImageMemory;
  PFN_vkCreateImageView CreateImageView;
  PFN_vkDestroyImageView DestroyImageView;
  PFN_vkCreateSampler CreateSampler;
  PFN_vkDestroySampler DestroySampler;
  PFN_vkCreateSemaphore CreateSemaphore;
  PFN_vkDestroySemaphore DestroySemaphore;
  PFN_vkCreateFence CreateFence;
  PFN_vkDestroyFence DestroyFence;
  PFN_vkResetFences ResetFences;
  PFN_vkWaitForFences WaitForFences;
  PFN_vkCreateShaderModule CreateShaderModule;
  PFN_vkDestroyShaderModule DestroyShaderModule;
  PFN_vkCreatePipelineLayout CreatePipelineLayout;
  PFN_vkDestroyPipelineLayout DestroyPipelineLayout;
  PFN_vkCreateComputePipelines CreateComputePipelines;
  PFN_vkDestroyPipeline DestroyPipeline;
  PFN_vkAllocateCommandBuffers AllocateCommandBuffers;
  PFN_vkFreeCommandBuffers FreeCommandBuffers;
  PFN_vkBeginCommandBuffer BeginCommandBuffer;
  PFN_vkEndCommandBuffer EndCommandBuffer;
  PFN_vkCmdPipelineBarrier CmdPipelineBarrier;
  PFN_vkCmdClearColorImage CmdClearColorImage;
  PFN_vkCmdBlitImage CmdBlitImage;
  PFN_vkCmdBindPipeline CmdBindPipeline;
  PFN_vkCmdBindDescriptorSets CmdBindDescriptorSets;
  PFN_vkCmdPushConstants CmdPushConstants;
  PFN_vkCmdDispatch CmdDispatch;
  PFN_vkCmdBeginRenderPass CmdBeginRenderPass;
  PFN_vkCmdEndRenderPass CmdEndRenderPass;
  PFN_vkCreateRenderPass CreateRenderPass;
  PFN_vkDestroyRenderPass DestroyRenderPass;
  PFN_vkCreateFramebuffer CreateFramebuffer;
  PFN_vkDestroyFramebuffer DestroyFramebuffer;
  PFN_vkQueueSubmit QueueSubmit;
  PFN_vkQueueSubmit2 QueueSubmit2;
  PFN_vkQueueSubmit2KHR QueueSubmit2KHR;
  PFN_vkQueueWaitIdle QueueWaitIdle;
  PFN_vkGetDeviceQueue2 GetDeviceQueue2;
  PFN_vkCreateSwapchainKHR CreateSwapchainKHR;
  PFN_vkDestroySwapchainKHR DestroySwapchainKHR;
  PFN_vkGetSwapchainImagesKHR GetSwapchainImagesKHR;
  PFN_vkAcquireNextImageKHR AcquireNextImageKHR;
  PFN_vkAcquireNextImage2KHR AcquireNextImage2KHR;
  PFN_vkQueuePresentKHR QueuePresentKHR;
};

struct Gpu {
  VkInstance instance{VK_NULL_HANDLE};
  VkDevice device{VK_NULL_HANDLE};
  VkPhysicalDevice physical{VK_NULL_HANDLE};
  InstanceFuncs ifn{};
  DeviceFuncs dfn{};
  uint32_t apiVersion{0};
  VkPhysicalDeviceMemoryProperties memoryProps{};
  bool shaderFloat16{false};
  bool extendedFormats{false};
  VkQueue queue{VK_NULL_HANDLE};
  uint32_t queueFamily{UINT32_MAX};
  VkCommandPool pool{VK_NULL_HANDLE};
  PFN_vkSetDeviceLoaderData setLoaderData{nullptr};
  std::vector<std::pair<uint32_t, uint32_t>> createdQueues;
  mutable std::mutex queueMutex;
  bool frameGenSupported{false};
  std::string unsupportedReason;

  ~Gpu();

  void bindQueue(VkQueue presentQueue);
  [[nodiscard]] uint32_t
  findMemoryType(const uint32_t bits,
                 const VkMemoryPropertyFlags properties) const;
};

struct ImageMemoryPool;
class Gpu;

class Image {
public:
  Image() = default;
  Image(const Gpu &gpu, VkExtent2D extent,
        VkFormat format = VK_FORMAT_R8G8B8A8_UNORM,
        VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT |
                                  VK_IMAGE_USAGE_SAMPLED_BIT,
        ImageMemoryPool *pool = nullptr);
  Image(const Image &) = delete;
  Image &operator=(const Image &) = delete;
  Image(Image &&other) noexcept;
  Image &operator=(Image &&other) noexcept;
  ~Image();

  [[nodiscard]] VkImage handle() const { return this->image; }
  [[nodiscard]] VkImageView imageView() const { return this->view; }
  [[nodiscard]] VkExtent2D imageExtent() const { return this->extent; }
  [[nodiscard]] VkFormat imageFormat() const { return this->format; }

private:
  const Gpu *gpu{nullptr};
  VkImage image{VK_NULL_HANDLE};
  VkImageView view{VK_NULL_HANDLE};
  VkDeviceMemory memory{VK_NULL_HANDLE};
  std::shared_ptr<void> pooledMemory;
  VkExtent2D extent{};
  VkFormat format{VK_FORMAT_UNDEFINED};
};

class ImageMemoryPool {
public:
  explicit ImageMemoryPool(const Gpu &gpu);
  ImageMemoryPool(const ImageMemoryPool &) = delete;
  ImageMemoryPool &operator=(const ImageMemoryPool &) = delete;
  ~ImageMemoryPool();

  [[nodiscard]] std::shared_ptr<void>
  bind(VkImage image, const VkMemoryRequirements &requirements);

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
};

class Buffer {
public:
  Buffer(const Gpu &gpu, const void *data, size_t size,
         VkBufferUsageFlags usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
  Buffer(Buffer &&other) noexcept;
  Buffer &operator=(Buffer &&other) noexcept;
  ~Buffer();

  void write(const Gpu &gpu, const void *data, size_t length);
  [[nodiscard]] VkBuffer handle() const { return this->buffer; }
  [[nodiscard]] size_t length() const { return this->size; }

private:
  const Gpu *gpu{nullptr};
  VkBuffer buffer{VK_NULL_HANDLE};
  VkDeviceMemory memory{VK_NULL_HANDLE};
  size_t size{0};
};

class Sampler {
public:
  Sampler() = default;
  Sampler(const Gpu &gpu, VkSamplerAddressMode mode, VkCompareOp compare,
          bool white);
  Sampler(const Sampler &) = delete;
  Sampler &operator=(const Sampler &) = delete;
  Sampler(Sampler &&other) noexcept;
  Sampler &operator=(Sampler &&other) noexcept;
  ~Sampler();

  [[nodiscard]] VkSampler handle() const { return sampler; }

private:
  const Gpu *gpu{nullptr};
  VkSampler sampler{VK_NULL_HANDLE};
};

struct DescriptorLimits {
  uint32_t sets{0};
  uint32_t uniformBuffers{0};
  uint32_t samplers{0};
  uint32_t sampledImages{0};
  uint32_t storageImages{0};
};

class DescriptorPool {
public:
  DescriptorPool(const Gpu &gpu, const DescriptorLimits &limits);
  DescriptorPool(const DescriptorPool &) = delete;
  DescriptorPool &operator=(const DescriptorPool &) = delete;
  DescriptorPool(DescriptorPool &&other) noexcept;
  DescriptorPool &operator=(DescriptorPool &&other) noexcept;
  ~DescriptorPool();

  [[nodiscard]] VkDescriptorPool handle() const { return pool; }

private:
  const Gpu *gpu{nullptr};
  VkDescriptorPool pool{VK_NULL_HANDLE};
};

class Shader {
public:
  Shader(const Gpu &gpu, const std::vector<uint8_t> &code,
         const ShaderContract &contract);
  Shader(const Shader &) = delete;
  Shader &operator=(const Shader &) = delete;
  Shader(Shader &&other) noexcept;
  Shader &operator=(Shader &&other) noexcept;
  ~Shader();

  [[nodiscard]] VkPipeline pipeline() const { return this->pipelineHandle; }
  [[nodiscard]] VkPipelineLayout pipelineLayout() const { return layout; }
  [[nodiscard]] VkDescriptorSetLayout setLayout() const {
    return setLayoutHandle;
  }
  [[nodiscard]] const ShaderContract &contract() const {
    return this->shaderContract;
  }

private:
  const Gpu *gpu{nullptr};
  VkDescriptorSetLayout setLayoutHandle{VK_NULL_HANDLE};
  VkPipelineLayout layout{VK_NULL_HANDLE};
  VkPipeline pipelineHandle{VK_NULL_HANDLE};
  ShaderContract shaderContract;
};

class DescriptorSet {
public:
  DescriptorSet() = default;
  DescriptorSet(const Gpu &gpu, VkDescriptorPool pool, const Shader &shader,
                std::span<const Image *const> sampledImages,
                std::span<const Image *const> storageImages,
                std::span<const VkSampler> samplers,
                std::span<const VkBuffer> uniformBuffers);
  DescriptorSet(const DescriptorSet &) = delete;
  DescriptorSet &operator=(const DescriptorSet &) = delete;
  DescriptorSet(DescriptorSet &&other) noexcept;
  DescriptorSet &operator=(DescriptorSet &&other) noexcept;
  ~DescriptorSet();

  [[nodiscard]] VkDescriptorSet handle() const { return set; }

private:
  const Gpu *gpu{nullptr};
  VkDescriptorPool ownerPool{VK_NULL_HANDLE};
  VkDescriptorSet set{VK_NULL_HANDLE};
};

class Fence {
public:
  Fence() = default;
  explicit Fence(const Gpu &gpu);
  Fence(const Fence &) = delete;
  Fence &operator=(const Fence &) = delete;
  Fence(Fence &&other) noexcept;
  Fence &operator=(Fence &&other) noexcept;
  ~Fence();

  void reset(const Gpu &gpu);
  [[nodiscard]] bool wait(const Gpu &gpu, uint64_t timeoutNs) const;
  [[nodiscard]] VkFence handle() const { return fence; }

private:
  const Gpu *gpu{nullptr};
  VkFence fence{VK_NULL_HANDLE};
};

class TimelineSemaphore {
public:
  TimelineSemaphore() = default;
  TimelineSemaphore(const Gpu &gpu, uint64_t initial);
  TimelineSemaphore(const TimelineSemaphore &) = delete;
  TimelineSemaphore &operator=(const TimelineSemaphore &) = delete;
  TimelineSemaphore(TimelineSemaphore &&other) noexcept;
  TimelineSemaphore &operator=(TimelineSemaphore &&other) noexcept;
  ~TimelineSemaphore();

  [[nodiscard]] VkSemaphore handle() const { return semaphore; }

private:
  const Gpu *gpu{nullptr};
  VkSemaphore semaphore{VK_NULL_HANDLE};
};

class CommandBuffer {
public:
  CommandBuffer() = default;
  explicit CommandBuffer(const Gpu &gpu);
  CommandBuffer(const CommandBuffer &) = delete;
  CommandBuffer &operator=(const CommandBuffer &) = delete;
  CommandBuffer(CommandBuffer &&other) noexcept;
  CommandBuffer &operator=(CommandBuffer &&other) noexcept;
  ~CommandBuffer();

  void begin(const Gpu &gpu) const;
  void end(const Gpu &gpu) const;
  void insertBarriers(const Gpu &gpu,
                      std::span<const VkImageMemoryBarrier> barriers) const;
  void blit(const Gpu &gpu, std::span<const VkImageMemoryBarrier> preBarriers,
            VkImage source, VkImage destination, VkExtent2D extent,
            std::span<const VkImageMemoryBarrier> postBarriers) const;
  void blit(const Gpu &gpu, std::span<const VkImageMemoryBarrier> preBarriers,
            VkImage source, VkImage destination, VkExtent2D srcExtent,
            VkExtent2D dstExtent,
            std::span<const VkImageMemoryBarrier> postBarriers) const;
  void dispatch(const Gpu &gpu, const Shader &shader, VkDescriptorSet set,
                std::span<const VkImageMemoryBarrier> barriers, uint32_t x,
                uint32_t y, uint32_t z) const;
  void submit(const Gpu &gpu, std::span<const VkSemaphore> waitSemaphores,
              VkSemaphore waitTimeline, uint64_t waitValue,
              std::span<const VkSemaphore> signalSemaphores,
              VkSemaphore signalTimeline, uint64_t signalValue,
              VkFence fence = VK_NULL_HANDLE) const;
  [[nodiscard]] VkCommandBuffer handle() const { return commandBuffer; }

private:
  const Gpu *gpu{nullptr};
  VkCommandBuffer commandBuffer{VK_NULL_HANDLE};
};

[[nodiscard]] VkImageMemoryBarrier
barrier(VkImage image, VkAccessFlags srcAccess, VkAccessFlags dstAccess,
        VkImageLayout oldLayout, VkImageLayout newLayout);

struct ModelPipelines {
  Shader mipmaps;
  Shader generate;
  Shader generateHdr;
  std::array<Shader, 4> alpha;
  std::array<Shader, 5> beta;
  std::array<Shader, 5> gamma;
  std::array<Shader, 10> delta;
};

[[nodiscard]] std::unique_ptr<ModelPipelines>
buildModelPipelines(const Gpu &gpu, const ModelShaders &shaders);

struct OverlayTargets {
  VkRenderPass renderPass{VK_NULL_HANDLE};
  VkFormat format{VK_FORMAT_UNDEFINED};
  uint32_t minImageCount{0};
  std::vector<VkImageView> views;
  std::vector<VkFramebuffer> framebuffers;
};

struct AfmfPipelines;

struct SwapContext {
  static constexpr size_t inFlightSlots = 5;

  struct Impl {
    virtual ~Impl() = default;
    [[nodiscard]] virtual bool supportsPipelining() const { return false; }
    virtual void scheduleFrames(SwapContext &context) = 0;
    virtual void scheduleFrameHistory(SwapContext &context) = 0;
    virtual void
    submitSource(SwapContext &context, VkImage realImage,
                 std::span<const VkSemaphore> waits, VkSemaphore ready,
                 uint64_t timelineValue,
                 const std::function<void(VkCommandBuffer)> &overlay) = 0;
    virtual void
    submitGenerated(SwapContext &context, size_t index, VkImage swapImage,
                    size_t framebufferIndex, VkSemaphore acquire,
                    VkSemaphore present, VkSemaphore own, VkSemaphore previous,
                    uint64_t timelineWait, bool withFence,
                    const std::function<void(VkCommandBuffer)> &overlay) = 0;
    [[nodiscard]] virtual VkExtent2D flowExtent() const = 0;
    [[nodiscard]] virtual VkSemaphore syncSemaphoreHandle() const {
      return VK_NULL_HANDLE;
    }
  };

  explicit SwapContext(const Gpu &gpu, std::unique_ptr<Impl> impl,
                       size_t generatedFrames);
  ~SwapContext();
  SwapContext(const SwapContext &) = delete;
  SwapContext &operator=(const SwapContext &) = delete;

  [[nodiscard]] bool supportsPipelining() const;
  [[nodiscard]] size_t currentSlot() const { return this->activeSlot; }
  [[nodiscard]] VkSemaphore syncSemaphoreHandle() const {
    return this->impl->syncSemaphoreHandle();
  }
  void setActiveSlot(const size_t slot) { this->activeSlot = slot; }
  void scheduleFrames();
  void scheduleFrameHistory();
  void endRound(uint64_t timelineAdvance, uint64_t completedTimeline);
  [[nodiscard]] VkExtent2D flowExtent() const;
  void submitSource(VkImage realImage, std::span<const VkSemaphore> waits,
                    VkSemaphore ready, uint64_t timelineValue,
                    const std::function<void(VkCommandBuffer)> &overlay);
  void submitGenerated(size_t index, VkImage swapImage, size_t framebufferIndex,
                       VkSemaphore acquire, VkSemaphore present,
                       VkSemaphore own, VkSemaphore previous,
                       uint64_t timelineWait, bool withFence,
                       const std::function<void(VkCommandBuffer)> &overlay);

  uint64_t timelineIndex{1};
  uint64_t lastCompletedTimeline{0};
  size_t backendFrameIndex{0};
  size_t frameIndex{0};
  size_t activeSlot{0};
  size_t generatedCount{0};
  bool historyPrimed{false};
  std::array<bool, inFlightSlots> renderFenceInFlight{};
  std::array<Fence, inFlightSlots> renderFences;

private:
  std::unique_ptr<Impl> impl;
};

[[nodiscard]] std::unique_ptr<SwapContext::Impl>
createLsfgImpl(const Gpu &gpu, const ModelPipelines &pipelines,
               VkExtent2D extent, VkFormat transportFormat,
               size_t generatedFrames, float flowArg, bool perf);

// App-owned extension structs from VkPresentInfoKHR::pNext that must stay
// attached to the real present performed by the presenter thread. The app
// stack memory the original chain lives in is gone once its present call
// returns, so these are deep copies. Only present-retirement structures are
// forwarded; everything else keeps the real present's chain empty.
struct AppPresentChain {
  std::vector<VkFence> fences;
  std::vector<uint64_t> presentIds;
  std::vector<uint64_t> presentIds2;
  VkSwapchainPresentFenceInfoEXT fenceInfo{
      .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_EXT};
  VkPresentIdKHR presentId{.sType = VK_STRUCTURE_TYPE_PRESENT_ID_KHR};
#ifdef VK_STRUCTURE_TYPE_PRESENT_ID2_KHR
  VkPresentId2KHR presentId2{.sType = VK_STRUCTURE_TYPE_PRESENT_ID2_KHR};
#endif

  [[nodiscard]] const void *chain() {
#ifdef VK_STRUCTURE_TYPE_PRESENT_ID2_KHR
    if (presentId2.swapchainCount != 0) {
      presentId2.pNext = presentId.swapchainCount != 0 ? &presentId
                         : fenceInfo.swapchainCount != 0 ? &fenceInfo
                                                         : nullptr;
      presentId.pNext =
          fenceInfo.swapchainCount != 0 ? &fenceInfo : nullptr;
      return &presentId2;
    }
#endif
    if (presentId.swapchainCount != 0) {
      presentId.pNext =
          fenceInfo.swapchainCount != 0 ? &fenceInfo : nullptr;
      return &presentId;
    }
    return fenceInfo.swapchainCount != 0 ? &fenceInfo : nullptr;
  }
};

struct PendingPresentFrame {
  uint32_t virtualIndex{0};
  uint64_t sequence{0};
  uint64_t sourceTimeline{0};
  uint64_t genDoneTimeline{0};
  size_t generatedCount{0};
  bool warmup{false};
  bool hasAppDoneSemaphore{false};
  uint64_t gameFrameNs{16'666'666};
  std::shared_ptr<AppPresentChain> appChain;
};

struct PresenterState {
  std::mutex mutex;
  std::condition_variable queueCv;
  std::condition_variable virtualCv;
  std::deque<PendingPresentFrame> queue;
  bool stop{false};
  std::atomic<bool> outOfDate{false};
  std::atomic<int> acquireWaiters{0};
  std::thread thread;

  ~PresenterState() {
    {
      std::lock_guard lock(mutex);
      stop = true;
    }
    queueCv.notify_all();
    while (this->acquireWaiters.load(std::memory_order_acquire) != 0) {
      virtualCv.notify_all();
      std::this_thread::yield();
    }
    virtualCv.notify_all();
    if (thread.joinable())
      thread.join();
  }
};

struct SwapchainState {
  VkSwapchainKHR handle{VK_NULL_HANDLE};
  VkDevice device{VK_NULL_HANDLE};
  VkSurfaceKHR surface{VK_NULL_HANDLE};
  VkFormat format{VK_FORMAT_UNDEFINED};
  VkColorSpaceKHR colorSpace{VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
  VkExtent2D extent{};
  std::vector<VkImage> images;
  uint32_t minImageCount{0};
  bool provisioned{false};
  bool virtualized{false};
  bool formatSupported{false};
  std::string unsupportedReason;
  OverlayTargets overlay;
  std::unique_ptr<SwapContext> context;
  bool contextAttempted{false};
  uint64_t sequence{0};
  std::chrono::steady_clock::time_point prevPresentArrival{};
  uint64_t smoothedGameFrameNs{16'666'666};
  std::vector<VkSemaphore> acquireSemaphores;
  std::vector<VkSemaphore> retiredSemaphores;
  std::vector<std::pair<VkSemaphore, VkSemaphore>> postCopy;
  std::vector<VkSemaphore> realReady;
  std::vector<CommandBuffer> overlayCommands;

  std::vector<Image> virtualImages;
  std::vector<bool> virtualBusy;
  std::vector<Fence> virtualFences;
  std::vector<bool> virtualFenceInFlight;
  std::vector<VkSemaphore> virtualAppDoneSemaphores;
  size_t nextVirtualAcquire{0};
  std::vector<std::vector<Image>> stagingGenImages;
  std::vector<std::vector<CommandBuffer>> presenterGenCommands;
  std::vector<CommandBuffer> presenterRealCommands;
  std::vector<std::vector<VkSemaphore>> presenterGenAcqSemaphores;
  std::vector<std::vector<VkSemaphore>> presenterGenPresSemaphores;
  std::vector<VkSemaphore> presenterRealAcqSemaphores;
  std::vector<VkSemaphore> presenterRealPresSemaphores;
  std::unique_ptr<PresenterState> presenter;

  bool initialized{false};
};

struct SurfaceWindow {
  unsigned long xlibWindow{0};
  uint32_t xcbWindow{0};
  VkInstance instance{VK_NULL_HANDLE};
};

struct LayerInfo {
  std::unordered_map<std::string, PFN_vkVoidFunction> map;
  PFN_vkGetInstanceProcAddr nextGetInstanceProcAddr{nullptr};
};

struct InstanceData {
  VkInstance handle{VK_NULL_HANDLE};
  PFN_vkGetInstanceProcAddr nextGetInstanceProcAddr{nullptr};
  InstanceFuncs funcs{};
  uint32_t apiVersion{0};
};

struct InstanceState {
  std::unordered_map<VkInstance, InstanceData> instances;
  std::unordered_map<VkPhysicalDevice, VkInstance> physicalToInstance;
  std::unordered_map<VkDevice, std::unique_ptr<Gpu>> devices;
  std::unordered_map<VkSurfaceKHR, SurfaceWindow> surfaces;
  bool inputInitialized{false};
  bool overlayInitialized{false};
  VkDevice overlayDevice{VK_NULL_HANDLE};
  VkDevice pipelineDevice{VK_NULL_HANDLE};
  std::unique_ptr<ModelPipelines> pipelines;
  std::unique_ptr<AfmfPipelines> afmfPipelines;
  uint64_t pipelineRevision{0};
};

[[nodiscard]] LayerInfo *layerInfo();
[[nodiscard]] InstanceState *instanceState();

void initializeLayer();
[[nodiscard]] VkResult
enumeratePhysicalDevices(VkInstance instance, uint32_t *pPhysicalDeviceCount,
                         VkPhysicalDevice *pPhysicalDevices);
[[nodiscard]] VkResult enumeratePhysicalDeviceGroups(
    VkInstance instance, uint32_t *pPhysicalDeviceGroupCount,
    VkPhysicalDeviceGroupProperties *pPhysicalDeviceGroupProperties);
[[nodiscard]] VkResult createInstance(const VkInstanceCreateInfo *info,
                                      const VkAllocationCallbacks *allocator,
                                      VkInstance *instance);
void destroyInstance(VkInstance instance,
                     const VkAllocationCallbacks *allocator);
[[nodiscard]] VkResult createDevice(VkPhysicalDevice physical,
                                    const VkDeviceCreateInfo *info,
                                    const VkAllocationCallbacks *allocator,
                                    VkDevice *device);
void destroyDevice(VkDevice device, const VkAllocationCallbacks *allocator);

[[nodiscard]] SwapchainState *findSwapchain(VkSwapchainKHR swapchain);
[[nodiscard]] std::unordered_map<VkSwapchainKHR, SwapchainState> &
swapchainStates();
void teardownSwapchain(VkSwapchainKHR swapchain);
void initializeSwapchainState(Gpu &gpu, SwapchainState &state, VkQueue queue);
[[nodiscard]] VkResult createSwapchain(VkDevice device,
                                       const VkSwapchainCreateInfoKHR *info,
                                       const VkAllocationCallbacks *allocator,
                                       VkSwapchainKHR *swapchain);
void destroySwapchain(VkDevice device, VkSwapchainKHR swapchain,
                      const VkAllocationCallbacks *allocator);

[[nodiscard]] VkResult getSwapchainImages(VkDevice device,
                                          VkSwapchainKHR swapchain,
                                          uint32_t *imageCount,
                                          VkImage *images);
[[nodiscard]] VkResult acquireNextImage(VkDevice device,
                                        VkSwapchainKHR swapchain,
                                        uint64_t timeout, VkSemaphore semaphore,
                                        VkFence fence, uint32_t *imageIndex);
[[nodiscard]] VkResult
acquireNextImage2(VkDevice device, const VkAcquireNextImageInfoKHR *acquireInfo,
                  uint32_t *imageIndex);
void startPresenter(Gpu &gpu, SwapchainState &state);
void stopPresenter(SwapchainState &state);
[[nodiscard]] VkResult presentFrames(VkQueue queue,
                                     const VkPresentInfoKHR *info);

void overlayInitialize(const Gpu &gpu, SwapchainState &state);
void overlayShutdown();
void overlayBuildUi(const Gpu &gpu, SwapchainState &state);
[[nodiscard]] bool overlayActive();
void overlayRecord(const Gpu &gpu, SwapchainState &state,
                   VkCommandBuffer commandBuffer, uint32_t imageIndex);

void inputInitialize();
void inputShutdown();
void inputSetWindow(const SurfaceWindow &window, VkExtent2D extent);
[[nodiscard]] bool inputPoll(bool overlayOpen);

} // namespace unifg

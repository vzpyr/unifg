#include "afmf.hpp"
#include "unifg.hpp"

#include <algorithm>
#include <array>
#include <string>
#include <vector>

namespace unifg {
namespace {
std::unordered_map<VkSwapchainKHR, SwapchainState> states;

[[nodiscard]] bool supportsFormat(const VkFormat format,
                                  const VkColorSpaceKHR colorSpace) {
  if (colorSpace != VK_COLOR_SPACE_SRGB_NONLINEAR_KHR)
    return false;
  switch (format) {
  case VK_FORMAT_R8G8B8A8_UNORM:
  case VK_FORMAT_R8G8B8A8_SRGB:
  case VK_FORMAT_B8G8R8A8_UNORM:
  case VK_FORMAT_B8G8R8A8_SRGB:
  case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
  case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
  case VK_FORMAT_R16G16B16A16_SFLOAT:
    return true;
  default:
    return false;
  }
}

[[nodiscard]] Encoding encodingFor(const VkFormat format) {
  switch (format) {
  case VK_FORMAT_R8G8B8A8_UNORM:
  case VK_FORMAT_R8G8B8A8_SRGB:
  case VK_FORMAT_B8G8R8A8_UNORM:
  case VK_FORMAT_B8G8R8A8_SRGB:
    return Encoding::Sdr8;
  default:
    return Encoding::SdrHighPrecision;
  }
}

[[nodiscard]] VkFormat transportFormat(const Encoding encoding) {
  return encoding == Encoding::Sdr8 ? VK_FORMAT_R8G8B8A8_UNORM
                                    : VK_FORMAT_R16G16B16A16_SFLOAT;
}

[[nodiscard]] const char *formatName(const VkFormat format) {
  switch (format) {
  case VK_FORMAT_R8G8B8A8_UNORM:
    return "r8g8b8a8-unorm";
  case VK_FORMAT_R8G8B8A8_SRGB:
    return "r8g8b8a8-srgb";
  case VK_FORMAT_B8G8R8A8_UNORM:
    return "b8g8r8a8-unorm";
  case VK_FORMAT_B8G8R8A8_SRGB:
    return "b8g8r8a8-srgb";
  case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
    return "a2b10g10r10-unorm";
  case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
    return "a2r10g10b10-unorm";
  case VK_FORMAT_R16G16B16A16_SFLOAT:
    return "r16g16b16a16-float";
  default:
    return "unsupported";
  }
}

[[nodiscard]] bool surfaceSupportsPresentMode(
    const Gpu &gpu, const VkSurfaceKHR surface, const VkPresentModeKHR mode) {
  if (!gpu.ifn.GetPhysicalDeviceSurfacePresentModesKHR)
    return false;
  uint32_t count{0};
  if (gpu.ifn.GetPhysicalDeviceSurfacePresentModesKHR(gpu.physical, surface,
                                                      &count, nullptr) !=
          VK_SUCCESS ||
      count == 0)
    return false;
  std::vector<VkPresentModeKHR> modes(count);
  if (gpu.ifn.GetPhysicalDeviceSurfacePresentModesKHR(
          gpu.physical, surface, &count, modes.data()) != VK_SUCCESS)
    return false;
  modes.resize(count);
  return std::find(modes.begin(), modes.end(), mode) != modes.end();
}

// Chooses the real swapchain's present mode without touching the caller's
// pNext chain: a chained VkSwapchainPresentModesCreateInfoEXT stays forwarded
// (mutating it would be UB and corrupt Unity's cached create params), so when
// it is present the created mode must be the app's requested mode or one from
// its list. Without it any supported mode is allowed.
[[nodiscard]] VkPresentModeKHR
chooseRealPresentMode(const Gpu &gpu, const VkSurfaceKHR surface,
                      const VkSwapchainCreateInfoKHR &info) {
  std::vector<VkPresentModeKHR> allowed{info.presentMode};
  bool listPresent = false;
  for (const VkBaseInStructure *node =
           static_cast<const VkBaseInStructure *>(info.pNext);
       node; node = node->pNext) {
    if (node->sType ==
        VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODES_CREATE_INFO_EXT) {
      listPresent = true;
      const auto *modes = reinterpret_cast<
          const VkSwapchainPresentModesCreateInfoEXT *>(node);
      for (uint32_t i = 0; i < modes->presentModeCount; ++i)
        allowed.push_back(modes->pPresentModes[i]);
    }
  }
  const auto listed = [&allowed](const VkPresentModeKHR mode) {
    return std::find(allowed.begin(), allowed.end(), mode) != allowed.end();
  };
  if (listed(VK_PRESENT_MODE_MAILBOX_KHR) &&
      surfaceSupportsPresentMode(gpu, surface, VK_PRESENT_MODE_MAILBOX_KHR))
    return VK_PRESENT_MODE_MAILBOX_KHR;
  if (listed(VK_PRESENT_MODE_IMMEDIATE_KHR) &&
      surfaceSupportsPresentMode(gpu, surface, VK_PRESENT_MODE_IMMEDIATE_KHR))
    return VK_PRESENT_MODE_IMMEDIATE_KHR;
  if (!listPresent) {
    if (surfaceSupportsPresentMode(gpu, surface, VK_PRESENT_MODE_MAILBOX_KHR))
      return VK_PRESENT_MODE_MAILBOX_KHR;
    if (surfaceSupportsPresentMode(gpu, surface, VK_PRESENT_MODE_IMMEDIATE_KHR))
      return VK_PRESENT_MODE_IMMEDIATE_KHR;
  }
  return info.presentMode;
}

void prebindDefaultQueue(Gpu &gpu) {
  if (gpu.queue != VK_NULL_HANDLE && gpu.pool != VK_NULL_HANDLE)
    return;
  uint32_t familyCount{0};
  gpu.ifn.GetPhysicalDeviceQueueFamilyProperties(gpu.physical, &familyCount,
                                                   VK_NULL_HANDLE);
  std::vector<VkQueueFamilyProperties> families(familyCount);
  gpu.ifn.GetPhysicalDeviceQueueFamilyProperties(gpu.physical, &familyCount,
                                                   families.data());
  const VkQueueFlags required = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
  for (const auto &[family, count] : gpu.createdQueues) {
    if (count == 0 || family >= families.size())
      continue;
    if ((families.at(family).queueFlags & required) != required)
      continue;
    VkQueue q{VK_NULL_HANDLE};
    gpu.dfn.GetDeviceQueue(gpu.device, family, 0, &q);
    if (q != VK_NULL_HANDLE) {
      gpu.bindQueue(q);
      return;
    }
  }
  throw Failure("no graphics+compute queue available for virtual swapchain");
}

[[nodiscard]] VkSemaphore createBinarySemaphore(const Gpu &gpu) {
  const VkSemaphoreCreateInfo info{
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
  };
  VkSemaphore handle{VK_NULL_HANDLE};
  const VkResult result =
      gpu.dfn.CreateSemaphore(gpu.device, &info, VK_NULL_HANDLE, &handle);
  if (result != VK_SUCCESS)
    throw VkFailure(result, "vkCreateSemaphore()");
  return handle;
}

[[nodiscard]] VkRenderPass createRenderPass(const Gpu &gpu,
                                            const VkFormat format) {
  const std::array<VkAttachmentDescription, 1> attachments{{
      {
          .flags = 0,
          .format = format,
          .samples = VK_SAMPLE_COUNT_1_BIT,
          .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
          .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
          .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
          .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
          .initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
          .finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
      },
  }};
  const std::array<VkAttachmentReference, 1> references{{
      {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
  }};
  const VkSubpassDescription subpass{
      .flags = 0,
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .inputAttachmentCount = 0,
      .pInputAttachments = nullptr,
      .colorAttachmentCount = 1,
      .pColorAttachments = references.data(),
      .pResolveAttachments = nullptr,
      .pDepthStencilAttachment = nullptr,
      .preserveAttachmentCount = 0,
      .pPreserveAttachments = nullptr,
  };
  const std::array<VkSubpassDependency, 2> dependencies{{
      {
          .srcSubpass = VK_SUBPASS_EXTERNAL,
          .dstSubpass = 0,
          .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
          .dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
          .srcAccessMask = 0,
          .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                           VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
          .dependencyFlags = 0,
      },
      {
          .srcSubpass = 0,
          .dstSubpass = VK_SUBPASS_EXTERNAL,
          .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
          .dstStageMask = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
          .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
          .dstAccessMask = 0,
          .dependencyFlags = 0,
      },
  }};
  const VkRenderPassCreateInfo info{
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = static_cast<uint32_t>(attachments.size()),
      .pAttachments = attachments.data(),
      .subpassCount = 1,
      .pSubpasses = &subpass,
      .dependencyCount = static_cast<uint32_t>(dependencies.size()),
      .pDependencies = dependencies.data(),
  };
  VkRenderPass handle{VK_NULL_HANDLE};
  const VkResult result =
      gpu.dfn.CreateRenderPass(gpu.device, &info, VK_NULL_HANDLE, &handle);
  if (result != VK_SUCCESS)
    throw VkFailure(result, "vkCreateRenderPass()");
  return handle;
}

void createOverlayTargets(const Gpu &gpu, SwapchainState &state) {
  state.overlay.renderPass = createRenderPass(gpu, state.format);
  state.overlay.format = state.format;
  state.overlay.minImageCount = static_cast<uint32_t>(state.images.size());
  state.overlay.views.reserve(state.images.size());
  state.overlay.framebuffers.reserve(state.images.size());
  for (const VkImage image : state.images) {
    VkImageView view{VK_NULL_HANDLE};
    const VkImageViewCreateInfo viewInfo{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = state.format,
        .subresourceRange =
            {
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
    };
    const VkResult viewResult =
        gpu.dfn.CreateImageView(gpu.device, &viewInfo, VK_NULL_HANDLE, &view);
    if (viewResult != VK_SUCCESS)
      throw VkFailure(viewResult, "vkCreateImageView()");
    state.overlay.views.push_back(view);

    const VkFramebufferCreateInfo framebufferInfo{
        .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        .renderPass = state.overlay.renderPass,
        .attachmentCount = 1,
        .pAttachments = &view,
        .width = state.extent.width,
        .height = state.extent.height,
        .layers = 1,
    };
    VkFramebuffer framebuffer{VK_NULL_HANDLE};
    const VkResult framebufferResult = gpu.dfn.CreateFramebuffer(
        gpu.device, &framebufferInfo, VK_NULL_HANDLE, &framebuffer);
    if (framebufferResult != VK_SUCCESS)
      throw VkFailure(framebufferResult, "vkCreateFramebuffer()");
    state.overlay.framebuffers.push_back(framebuffer);
  }
}

void createRings(const Gpu &gpu, SwapchainState &state) {
  if (state.virtualized)
    return;
  const size_t imageCount = state.images.size();
  const size_t generatedFrames =
      state.provisioned ? config().multiplier - 1U : 0U;
  const size_t acquireTotal = SwapContext::inFlightSlots * generatedFrames;
  state.acquireSemaphores.reserve(acquireTotal);
  for (size_t index = 0; index < acquireTotal; ++index) {
    const VkSemaphoreCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
    };
    VkSemaphore handle{VK_NULL_HANDLE};
    const VkResult result =
        gpu.dfn.CreateSemaphore(gpu.device, &info, VK_NULL_HANDLE, &handle);
    if (result != VK_SUCCESS)
      throw VkFailure(result, "vkCreateSemaphore()");
    state.acquireSemaphores.push_back(handle);
  }
  const auto createBinary = [&gpu] {
    const VkSemaphoreCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
    };
    VkSemaphore handle{VK_NULL_HANDLE};
    const VkResult result =
        gpu.dfn.CreateSemaphore(gpu.device, &info, VK_NULL_HANDLE, &handle);
    if (result != VK_SUCCESS)
      throw VkFailure(result, "vkCreateSemaphore()");
    return handle;
  };
  const size_t postCopyTotal =
      (imageCount + 1U) * std::max<size_t>(1U, generatedFrames);
  state.postCopy.reserve(postCopyTotal);
  for (size_t index = 0; index < postCopyTotal; ++index)
    state.postCopy.emplace_back(createBinary(), createBinary());
  state.realReady.reserve(imageCount + 1U);
  for (size_t index = 0; index < imageCount + 1U; ++index)
    state.realReady.push_back(createBinary());
  state.overlayCommands.reserve(imageCount + 1U);
  for (size_t index = 0; index < imageCount + 1U; ++index)
    state.overlayCommands.emplace_back(gpu);
}

void destroyRings(const Gpu &gpu, SwapchainState &state) {
  for (const VkSemaphore handle : state.acquireSemaphores)
    gpu.dfn.DestroySemaphore(gpu.device, handle, VK_NULL_HANDLE);
  for (const auto &[first, second] : state.postCopy) {
    gpu.dfn.DestroySemaphore(gpu.device, first, VK_NULL_HANDLE);
    gpu.dfn.DestroySemaphore(gpu.device, second, VK_NULL_HANDLE);
  }
  for (const VkSemaphore handle : state.realReady)
    gpu.dfn.DestroySemaphore(gpu.device, handle, VK_NULL_HANDLE);
  state.acquireSemaphores.clear();
  state.postCopy.clear();
  state.realReady.clear();
  state.overlayCommands.clear();
}

void destroyVirtualResources(const Gpu &gpu, SwapchainState &state) {
  for (const VkSemaphore handle : state.virtualAppDoneSemaphores)
    gpu.dfn.DestroySemaphore(gpu.device, handle, VK_NULL_HANDLE);
  for (const auto &list : state.presenterGenAcqSemaphores)
    for (const VkSemaphore handle : list)
      gpu.dfn.DestroySemaphore(gpu.device, handle, VK_NULL_HANDLE);
  for (const auto &list : state.presenterGenPresSemaphores)
    for (const VkSemaphore handle : list)
      gpu.dfn.DestroySemaphore(gpu.device, handle, VK_NULL_HANDLE);
  for (const VkSemaphore handle : state.presenterRealAcqSemaphores)
    gpu.dfn.DestroySemaphore(gpu.device, handle, VK_NULL_HANDLE);
  for (const VkSemaphore handle : state.presenterRealPresSemaphores)
    gpu.dfn.DestroySemaphore(gpu.device, handle, VK_NULL_HANDLE);
  for (const VkSemaphore handle : state.retiredSemaphores)
    gpu.dfn.DestroySemaphore(gpu.device, handle, VK_NULL_HANDLE);

  state.virtualAppDoneSemaphores.clear();
  state.presenterGenAcqSemaphores.clear();
  state.presenterGenPresSemaphores.clear();
  state.presenterRealAcqSemaphores.clear();
  state.presenterRealPresSemaphores.clear();
  state.retiredSemaphores.clear();
  state.presenterGenCommands.clear();
  state.presenterRealCommands.clear();
  state.stagingGenImages.clear();
  state.virtualFences.clear();
  state.virtualFenceInFlight.clear();
  state.virtualBusy.clear();
  state.virtualImages.clear();
  state.nextVirtualAcquire = 0;
  state.presenter.reset();
}

void createVirtualResources(Gpu &gpu, SwapchainState &state,
                            const VkImageUsageFlags appUsage,
                            const size_t virtualCount) {
  prebindDefaultQueue(gpu);
  const size_t generatedFrames = std::max<size_t>(1U, config().multiplier - 1U);
  const VkImageUsageFlags virtualUsage =
      appUsage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
      VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
  const VkImageUsageFlags stagingUsage =
      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

  state.virtualImages.reserve(virtualCount);
  state.virtualBusy.assign(virtualCount, false);
  state.virtualFences.reserve(virtualCount);
  state.virtualFenceInFlight.assign(virtualCount, false);
  state.virtualAppDoneSemaphores.reserve(virtualCount);
  state.stagingGenImages.resize(virtualCount);
  state.presenterGenCommands.resize(virtualCount);
  state.presenterRealCommands.reserve(virtualCount);
  state.presenterGenAcqSemaphores.resize(virtualCount);
  state.presenterGenPresSemaphores.resize(virtualCount);
  state.presenterRealAcqSemaphores.reserve(virtualCount);
  state.presenterRealPresSemaphores.reserve(virtualCount);

  std::vector<VkImageMemoryBarrier> initBarriers;
  initBarriers.reserve(virtualCount * (1U + generatedFrames));

  for (size_t i = 0; i < virtualCount; ++i) {
    state.virtualImages.emplace_back(gpu, state.extent, state.format,
                                     virtualUsage);
    initBarriers.push_back(barrier(state.virtualImages.back().handle(),
                                   VK_ACCESS_NONE, VK_ACCESS_MEMORY_READ_BIT,
                                   VK_IMAGE_LAYOUT_UNDEFINED,
                                   VK_IMAGE_LAYOUT_PRESENT_SRC_KHR));
    state.virtualFences.emplace_back(gpu);
    state.virtualAppDoneSemaphores.push_back(createBinarySemaphore(gpu));
    state.presenterRealCommands.emplace_back(gpu);
    state.presenterRealAcqSemaphores.push_back(createBinarySemaphore(gpu));
    state.presenterRealPresSemaphores.push_back(createBinarySemaphore(gpu));

    state.stagingGenImages[i].reserve(generatedFrames);
    state.presenterGenCommands[i].reserve(generatedFrames);
    state.presenterGenAcqSemaphores[i].reserve(generatedFrames);
    state.presenterGenPresSemaphores[i].reserve(generatedFrames);
    for (size_t g = 0; g < generatedFrames; ++g) {
      state.stagingGenImages[i].emplace_back(gpu, state.extent, state.format,
                                             stagingUsage);
      initBarriers.push_back(barrier(state.stagingGenImages[i].back().handle(),
                                     VK_ACCESS_NONE, VK_ACCESS_MEMORY_READ_BIT,
                                     VK_IMAGE_LAYOUT_UNDEFINED,
                                     VK_IMAGE_LAYOUT_PRESENT_SRC_KHR));
      state.presenterGenCommands[i].emplace_back(gpu);
      state.presenterGenAcqSemaphores[i].push_back(createBinarySemaphore(gpu));
      state.presenterGenPresSemaphores[i].push_back(createBinarySemaphore(gpu));
    }
  }

  CommandBuffer initCmd(gpu);
  Fence initFence(gpu);
  initCmd.begin(gpu);
  initCmd.insertBarriers(gpu, initBarriers);
  initCmd.end(gpu);
  initCmd.submit(gpu, {}, VK_NULL_HANDLE, 0, {}, VK_NULL_HANDLE, 0,
                 initFence.handle());
  if (!initFence.wait(gpu, 2'000'000'000ULL))
    throw Failure("timed out initializing virtual swapchain images");
}

void destroyOverlayTargets(const Gpu &gpu, SwapchainState &state) {
  for (const VkFramebuffer framebuffer : state.overlay.framebuffers)
    gpu.dfn.DestroyFramebuffer(gpu.device, framebuffer, VK_NULL_HANDLE);
  for (const VkImageView view : state.overlay.views)
    gpu.dfn.DestroyImageView(gpu.device, view, VK_NULL_HANDLE);
  if (state.overlay.renderPass != VK_NULL_HANDLE)
    gpu.dfn.DestroyRenderPass(gpu.device, state.overlay.renderPass,
                              VK_NULL_HANDLE);
  state.overlay = OverlayTargets{};
}
} // namespace

std::unordered_map<VkSwapchainKHR, SwapchainState> &swapchainStates() {
  return states;
}

SwapchainState *findSwapchain(const VkSwapchainKHR swapchain) {
  const auto found = states.find(swapchain);
  return found == states.end() ? nullptr : &found->second;
}

void teardownSwapchain(const VkSwapchainKHR swapchain) {
  const auto found = states.find(swapchain);
  if (found == states.end())
    return;
  SwapchainState &state = found->second;
  if (state.virtualized) {
    log("virtual swapchain stats: real=" +
        std::to_string(realPresentCount().load(std::memory_order_relaxed)) +
        " generated=" +
        std::to_string(
            generatedPresentCount().load(std::memory_order_relaxed)));
  }
  stopPresenter(state);
  InstanceState *instance = instanceState();
  if (instance) {
    const auto device = instance->devices.find(state.device);
    if (device != instance->devices.end()) {
      Gpu &gpu = *device->second;
      {
        const std::lock_guard queueLock(gpu.queueMutex);
        gpu.dfn.DeviceWaitIdle(state.device);
      }
      state.context.reset();
      destroyVirtualResources(gpu, state);
      destroyRings(gpu, state);
      destroyOverlayTargets(gpu, state);
    }
  }
  states.erase(found);
}

void initializeSwapchainState(Gpu &gpu, SwapchainState &state,
                              const VkQueue queue) {
  if (state.initialized)
    return;
  state.initialized = true;
  try {
    gpu.bindQueue(queue);
    createRings(gpu, state);
    overlayInitialize(gpu, state);

    const bool contextReady = state.provisioned && config().frameGeneration &&
                              status().kind != StatusKind::Error &&
                              gpu.frameGenSupported;
    if (!contextReady)
      return;

    InstanceState *instance = instanceState();
    if (!instance)
      throw Failure("vulkan instance state is unavailable");
    if (isAfmfModel(config().model)) {
      if (!instance->afmfPipelines || instance->pipelineDevice != gpu.device ||
          instance->pipelineRevision != configRevision()) {
        {
          const std::lock_guard queueLock(gpu.queueMutex);
          gpu.dfn.DeviceWaitIdle(gpu.device);
        }
        for (auto &[handle, other] : states)
          if (&other != &state)
            other.context.reset();
        instance->pipelines.reset();
        instance->afmfPipelines.reset();
        instance->afmfPipelines =
            buildAfmfPipelines(gpu, config().afmfStaticBlockSad);
        instance->pipelineDevice = gpu.device;
        instance->pipelineRevision = configRevision();
      }
    } else {
      if (!instance->pipelines || instance->pipelineDevice != gpu.device ||
          instance->pipelineRevision != configRevision()) {
        {
          const std::lock_guard queueLock(gpu.queueMutex);
          gpu.dfn.DeviceWaitIdle(gpu.device);
        }
        for (auto &[handle, other] : states)
          if (&other != &state)
            other.context.reset();
        instance->afmfPipelines.reset();
        instance->pipelines.reset();
        const ModelShaders shaders =
            loadModelShaders(config().dll, config().model);
        instance->pipelines = buildModelPipelines(gpu, shaders);
        instance->pipelineDevice = gpu.device;
        instance->pipelineRevision = configRevision();
      }
    }

    if (state.context)
      return;
    const Encoding encoding = encodingFor(state.format);
    if (isAfmfModel(config().model)) {
      auto impl =
          createAfmfImpl(gpu, *instance->afmfPipelines, state.extent,
                         transportFormat(encoding), config().multiplier - 1U,
                         1.0F / config().flow);
      state.context = std::make_unique<SwapContext>(gpu, std::move(impl),
                                                    config().multiplier - 1U);
    } else {
      auto impl = createLsfgImpl(gpu, *instance->pipelines, state.extent,
                                 transportFormat(encoding),
                                 config().multiplier - 1U, 1.0F / config().flow,
                                 config().model == Model::Performance);
      state.context = std::make_unique<SwapContext>(gpu, std::move(impl),
                                                    config().multiplier - 1U);
    }
    const VkExtent2D flow = state.context->flowExtent();
    log("frame generation context created: extent=" +
        std::to_string(state.extent.width) + "x" +
        std::to_string(state.extent.height) +
        " multiplier=" + std::to_string(config().multiplier) +
        " flow=" + std::to_string(config().flow) +
        " flow_extent=" + std::to_string(flow.width) + "x" +
        std::to_string(flow.height) + " model=" +
        std::string(config().model == Model::Afmf
                        ? "afmf"
                        : (config().model == Model::Quality ? "quality"
                                                            : "performance")));
  } catch (const std::exception &error) {
    state.context.reset();
    reportError(error.what());
  }
}

VkResult createSwapchain(const VkDevice device,
                         const VkSwapchainCreateInfoKHR *info,
                         const VkAllocationCallbacks *allocator,
                         VkSwapchainKHR *swapchain) {
  const std::lock_guard lock(stateMutex());
  InstanceState *instance = instanceState();
  if (!instance)
    return VK_ERROR_INITIALIZATION_FAILED;
  const auto deviceFound = instance->devices.find(device);
  if (deviceFound == instance->devices.end())
    return VK_ERROR_INITIALIZATION_FAILED;
  Gpu &gpu = *deviceFound->second;

  if (info->oldSwapchain != VK_NULL_HANDLE && findSwapchain(info->oldSwapchain)) {
    teardownSwapchain(info->oldSwapchain);
  }

  VkSwapchainCreateInfoKHR newInfo = *info;
  bool provisioned = false;
  bool shouldVirtualize = false;
  bool formatSupported = true;
  std::string unsupportedReason;
  const bool frameGenerationRequested =
      config().frameGeneration && status().kind != StatusKind::Error;
  if (frameGenerationRequested) {
    if (!gpu.frameGenSupported) {
      formatSupported = false;
      unsupportedReason = gpu.unsupportedReason.empty()
                              ? "device does not support frame generation"
                              : gpu.unsupportedReason;
    } else {
      formatSupported =
          supportsFormat(info->imageFormat, info->imageColorSpace);
      if (!formatSupported)
        unsupportedReason =
            "the swapchain format has no frame generation transport";
    }
    if (formatSupported) {
      VkSurfaceCapabilitiesKHR capabilities{};
      bool capabilitiesKnown = false;
      if (gpu.ifn.GetPhysicalDeviceSurfaceCapabilitiesKHR) {
        const VkResult capsResult =
            gpu.ifn.GetPhysicalDeviceSurfaceCapabilitiesKHR(
                gpu.physical, info->surface, &capabilities);
        capabilitiesKnown = capsResult == VK_SUCCESS;
      }
      if (!capabilitiesKnown) {
        formatSupported = false;
        unsupportedReason = "unable to query surface capabilities";
      } else {
        shouldVirtualize = isLsfgModel(config().model);
        if (shouldVirtualize) {
          newInfo.imageUsage =
              (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT | info->imageUsage) &
              capabilities.supportedUsageFlags;
          if ((newInfo.imageUsage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) == 0 ||
              (newInfo.imageUsage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) == 0) {
            shouldVirtualize = false;
          }
        }
        if (shouldVirtualize) {
          const uint32_t desiredReal =
              std::max<uint32_t>(capabilities.minImageCount, 4U);
          newInfo.minImageCount =
              capabilities.maxImageCount != 0 &&
                      desiredReal > capabilities.maxImageCount
                  ? capabilities.maxImageCount
                  : desiredReal;
          newInfo.presentMode =
              chooseRealPresentMode(gpu, info->surface, *info);
        } else {
          newInfo.imageUsage |=
              VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
          const uint64_t desired =
              static_cast<uint64_t>(newInfo.minImageCount) +
              config().multiplier;
          newInfo.minImageCount =
              static_cast<uint32_t>(capabilities.maxImageCount != 0 &&
                                            desired > capabilities.maxImageCount
                                        ? capabilities.maxImageCount
                                        : desired);
          newInfo.presentMode = VK_PRESENT_MODE_FIFO_KHR;
        }
        provisioned = true;
      }
    }
  }

  const VkResult result =
      gpu.dfn.CreateSwapchainKHR(device, &newInfo, allocator, swapchain);
  if (result != VK_SUCCESS) {
    log("vkCreateSwapchainKHR failed: " + std::to_string(result));
    return result;
  }

  uint32_t imageCount{0};
  const VkResult countResult =
      gpu.dfn.GetSwapchainImagesKHR(device, *swapchain, &imageCount, nullptr);
  if (countResult != VK_SUCCESS || imageCount == 0) {
    gpu.dfn.DestroySwapchainKHR(device, *swapchain, allocator);
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  std::vector<VkImage> images(imageCount);
  const VkResult imageResult = gpu.dfn.GetSwapchainImagesKHR(
      device, *swapchain, &imageCount, images.data());
  if (imageResult != VK_SUCCESS) {
    gpu.dfn.DestroySwapchainKHR(device, *swapchain, allocator);
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  images.resize(imageCount);

  if (!formatSupported && frameGenerationRequested)
    reportError(unsupportedReason);

  try {
    SwapchainState &state =
        states.emplace(*swapchain, SwapchainState{}).first->second;
    state.handle = *swapchain;
    state.device = device;
    state.surface = info->surface;
    state.format = newInfo.imageFormat;
    state.colorSpace = newInfo.imageColorSpace;
    state.extent = newInfo.imageExtent;
    state.images = std::move(images);
    state.minImageCount = newInfo.minImageCount;
    state.provisioned = provisioned;
    state.virtualized = shouldVirtualize;
    state.formatSupported = formatSupported;
    state.unsupportedReason = unsupportedReason;
    createOverlayTargets(gpu, state);
    if (shouldVirtualize) {
      const size_t virtualCount = std::max<size_t>(
          SwapContext::inFlightSlots, static_cast<size_t>(info->minImageCount));
      createVirtualResources(gpu, state, info->imageUsage, virtualCount);
    }

    log("swapchain created: extent=" + std::to_string(state.extent.width) +
        "x" + std::to_string(state.extent.height) +
        " format=" + std::string(formatName(state.format)) +
        " images=" + std::to_string(state.images.size()) +
        " present_mode=" + std::to_string(newInfo.presentMode) +
        " virtual=" + std::string(shouldVirtualize ? "on" : "off") +
        " frame_generation=" + std::string(provisioned ? "on" : "off"));
  } catch (const std::exception &error) {
    teardownSwapchain(*swapchain);
    gpu.dfn.DestroySwapchainKHR(device, *swapchain, allocator);
    *swapchain = VK_NULL_HANDLE;
    reportError(error.what());
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  return VK_SUCCESS;
}

void destroySwapchain(const VkDevice device, const VkSwapchainKHR swapchain,
                      const VkAllocationCallbacks *allocator) {
  const std::lock_guard lock(stateMutex());
  InstanceState *instance = instanceState();
  teardownSwapchain(swapchain);
  if (instance) {
    const auto deviceFound = instance->devices.find(device);
    if (deviceFound != instance->devices.end()) {
      deviceFound->second->dfn.DestroySwapchainKHR(device, swapchain,
                                                   allocator);
      return;
    }
  }
  log("vkDestroySwapchainKHR reached without device state");
}

VkResult getSwapchainImages(const VkDevice device,
                            const VkSwapchainKHR swapchain,
                            uint32_t *const imageCount,
                            VkImage *const images) {
  if (!imageCount)
    return VK_ERROR_INITIALIZATION_FAILED;
  PFN_vkGetSwapchainImagesKHR passthrough = nullptr;
  {
    const std::lock_guard lock(stateMutex());
    InstanceState *instance = instanceState();
    if (!instance)
      return VK_ERROR_INITIALIZATION_FAILED;
    const auto deviceFound = instance->devices.find(device);
    if (deviceFound == instance->devices.end())
      return VK_ERROR_INITIALIZATION_FAILED;
    Gpu &gpu = *deviceFound->second;
    SwapchainState *const state = findSwapchain(swapchain);
    if (state && state->virtualized) {
      const uint32_t total = static_cast<uint32_t>(state->virtualImages.size());
      if (!images) {
        *imageCount = total;
        return VK_SUCCESS;
      }
      const uint32_t toCopy = std::min(total, *imageCount);
      for (uint32_t i = 0; i < toCopy; ++i)
        images[i] = state->virtualImages.at(i).handle();
      *imageCount = toCopy;
      return toCopy < total ? VK_INCOMPLETE : VK_SUCCESS;
    }
    passthrough = gpu.dfn.GetSwapchainImagesKHR;
  }
  if (!passthrough)
    return VK_ERROR_INITIALIZATION_FAILED;
  return passthrough(device, swapchain, imageCount, images);
}

VkResult acquireNextImage(const VkDevice device, const VkSwapchainKHR swapchain,
                          const uint64_t timeout, const VkSemaphore semaphore,
                          const VkFence fence, uint32_t *const imageIndex) {
  if (!imageIndex)
    return VK_ERROR_INITIALIZATION_FAILED;
  PFN_vkAcquireNextImageKHR passthrough = nullptr;
  {
    std::unique_lock lock(stateMutex());
    InstanceState *instance = instanceState();
    if (!instance)
      return VK_ERROR_INITIALIZATION_FAILED;
    const auto deviceFound = instance->devices.find(device);
    if (deviceFound == instance->devices.end())
      return VK_ERROR_INITIALIZATION_FAILED;
    Gpu *gpu = deviceFound->second.get();
    SwapchainState *state = findSwapchain(swapchain);
    if (!state || !state->virtualized) {
      passthrough = gpu->dfn.AcquireNextImageKHR;
    } else {
      if (state->virtualImages.empty())
        return VK_ERROR_INITIALIZATION_FAILED;
      const size_t vIdx = state->nextVirtualAcquire % state->virtualImages.size();
      PresenterState *const pres = state->presenter.get();
      if (pres) {
        if (pres->outOfDate.load(std::memory_order_relaxed))
          return VK_ERROR_OUT_OF_DATE_KHR;
        bool busy = false;
        {
          std::unique_lock pLock(pres->mutex);
          busy = !pres->stop && state->virtualBusy.at(vIdx);
          if (busy) {
            if (timeout == 0)
              return VK_NOT_READY;
            // Register as a waiter so teardown cannot destroy the presenter
            // state while this thread is blocked on its condition variable.
            pres->acquireWaiters.fetch_add(1, std::memory_order_acq_rel);
            lock.unlock();
            bool ready = false;
            if (timeout == UINT64_MAX) {
              pres->virtualCv.wait(pLock, [&] {
                return pres->stop || pres->outOfDate.load(std::memory_order_relaxed) ||
                       !state->virtualBusy.at(vIdx);
              });
              ready = !pres->stop && !state->virtualBusy.at(vIdx);
            } else {
              ready = pres->virtualCv.wait_for(
                  pLock, std::chrono::nanoseconds(timeout), [&] {
                    return pres->stop ||
                           pres->outOfDate.load(std::memory_order_relaxed) ||
                           !state->virtualBusy.at(vIdx);
                  });
            }
            pres->acquireWaiters.fetch_sub(1, std::memory_order_acq_rel);
            pres->virtualCv.notify_all();
            pLock.unlock();
            lock.lock();
            state = findSwapchain(swapchain);
            if (!state || !state->virtualized)
              return VK_ERROR_OUT_OF_DATE_KHR;
            if (!ready) {
              if (state->presenter && state->presenter->outOfDate.load(
                                          std::memory_order_relaxed))
                return VK_ERROR_OUT_OF_DATE_KHR;
              return VK_TIMEOUT;
            }
          }
        }
        if (state->presenter &&
            (state->presenter->stop ||
             state->presenter->outOfDate.load(std::memory_order_relaxed)))
          return VK_ERROR_OUT_OF_DATE_KHR;
      }

      if (state->virtualFenceInFlight.at(vIdx)) {
        const uint64_t fenceTimeout =
            timeout == UINT64_MAX ? 1'000'000'000ULL : timeout;
        if (!state->virtualFences.at(vIdx).wait(*gpu, fenceTimeout))
          return timeout == 0 ? VK_NOT_READY : VK_TIMEOUT;
        state->virtualFences.at(vIdx).reset(*gpu);
        state->virtualFenceInFlight.at(vIdx) = false;
      }

      if (semaphore != VK_NULL_HANDLE || fence != VK_NULL_HANDLE) {
        const VkSubmitInfo signalInfo{
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .signalSemaphoreCount = semaphore != VK_NULL_HANDLE ? 1U : 0U,
            .pSignalSemaphores =
                semaphore != VK_NULL_HANDLE ? &semaphore : nullptr,
        };
        const std::lock_guard qLock(gpu->queueMutex);
        const VkResult subRes =
            gpu->dfn.QueueSubmit(gpu->queue, 1, &signalInfo, fence);
        if (subRes != VK_SUCCESS)
          return subRes;
      }
      state->nextVirtualAcquire++;
      *imageIndex = static_cast<uint32_t>(vIdx);
      return VK_SUCCESS;
    }
  }
  if (!passthrough)
    return VK_ERROR_INITIALIZATION_FAILED;
  return passthrough(device, swapchain, timeout, semaphore, fence, imageIndex);
}

VkResult acquireNextImage2(const VkDevice device,
                           const VkAcquireNextImageInfoKHR *const acquireInfo,
                           uint32_t *const imageIndex) {
  if (!acquireInfo)
    return VK_ERROR_INITIALIZATION_FAILED;
  PFN_vkAcquireNextImage2KHR passthrough = nullptr;
  {
    const std::lock_guard lock(stateMutex());
    InstanceState *instance = instanceState();
    if (!instance)
      return VK_ERROR_INITIALIZATION_FAILED;
    const auto deviceFound = instance->devices.find(device);
    if (deviceFound == instance->devices.end())
      return VK_ERROR_INITIALIZATION_FAILED;
    const SwapchainState *const state = findSwapchain(acquireInfo->swapchain);
    if (!state || !state->virtualized)
      passthrough = deviceFound->second->dfn.AcquireNextImage2KHR;
  }
  if (passthrough)
    return passthrough(device, acquireInfo, imageIndex);
  return acquireNextImage(device, acquireInfo->swapchain, acquireInfo->timeout,
                          acquireInfo->semaphore, acquireInfo->fence,
                          imageIndex);
}

} // namespace unifg

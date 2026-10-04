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

void filterPresentModes(VkSwapchainCreateInfoKHR &info) {
  const VkBaseInStructure **link =
      reinterpret_cast<const VkBaseInStructure **>(&info.pNext);
  while (*link) {
    if ((*link)->sType ==
        VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODES_CREATE_INFO_EXT) {
      *link = (*link)->pNext;
      continue;
    }
    link = const_cast<const VkBaseInStructure **>(&(*link)->pNext);
  }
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
  const size_t imageCount = state.images.size();
  const size_t generatedFrames =
      state.provisioned ? config().multiplier - 1U : 0U;
  state.acquireSemaphores.reserve(generatedFrames);
  for (size_t index = 0; index < generatedFrames; ++index) {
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
  state.postCopy.reserve(imageCount + 1U);
  for (size_t index = 0; index < imageCount + 1U; ++index)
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
  InstanceState *instance = instanceState();
  if (instance) {
    const auto device = instance->devices.find(state.device);
    if (device != instance->devices.end()) {
      Gpu &gpu = *device->second;
      state.context.reset();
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
        gpu.dfn.DeviceWaitIdle(gpu.device);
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
        gpu.dfn.DeviceWaitIdle(gpu.device);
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

  VkSwapchainCreateInfoKHR newInfo = *info;
  bool provisioned = false;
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
      newInfo.imageUsage |=
          VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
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
        const uint64_t desired =
            static_cast<uint64_t>(newInfo.minImageCount) + config().multiplier;
        newInfo.minImageCount =
            static_cast<uint32_t>(capabilities.maxImageCount != 0 &&
                                          desired > capabilities.maxImageCount
                                      ? capabilities.maxImageCount
                                      : desired);
        newInfo.presentMode = VK_PRESENT_MODE_FIFO_KHR;
        filterPresentModes(newInfo);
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
    state.formatSupported = formatSupported;
    state.unsupportedReason = unsupportedReason;
    createOverlayTargets(gpu, state);

    log("swapchain created: extent=" + std::to_string(state.extent.width) +
        "x" + std::to_string(state.extent.height) +
        " format=" + std::string(formatName(state.format)) +
        " images=" + std::to_string(state.images.size()) +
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
  if (instance) {
    const auto deviceFound = instance->devices.find(device);
    if (deviceFound != instance->devices.end())
      deviceFound->second->dfn.DeviceWaitIdle(device);
  }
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

} // namespace unifg

#include "unifg.hpp"

#include "imgui.h"
#include "imgui_impl_vulkan.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <string>

namespace unifg {
namespace {
ImGuiContext *imguiContext{nullptr};
const Gpu *imguiGpu{nullptr};
bool menuOpen{false};
char dllBuffer[512]{};
bool dllBufferLoaded{false};
bool fpsInitialized{false};
double fpsSampleTime{0.0};
uint64_t fpsSampleReal{0};
uint64_t fpsSampleGenerated{0};
float displayedGameFps{0.0F};
float displayedOutputFps{0.0F};
int multiplierValue{2};
int modelIndex{0};
int precisionIndex{0};
float flowValue{0.8F};
bool fieldValueLoaded{false};

[[nodiscard]] double nowSeconds() {
  return static_cast<double>(
             std::chrono::steady_clock::now().time_since_epoch().count()) /
         static_cast<double>(std::chrono::steady_clock::period::den);
}

void updateFps() {
  const uint64_t real = realPresentCount().load(std::memory_order_relaxed);
  const uint64_t generated =
      generatedPresentCount().load(std::memory_order_relaxed);
  const double now = nowSeconds();
  if (!fpsInitialized) {
    fpsInitialized = true;
    fpsSampleTime = now;
    fpsSampleReal = real;
    fpsSampleGenerated = generated;
    return;
  }
  const double elapsed = now - fpsSampleTime;
  if (elapsed < 0.5)
    return;
  const double gameFps = static_cast<double>(real - fpsSampleReal) / elapsed;
  const double outputFps =
      static_cast<double>((real + generated) -
                          (fpsSampleReal + fpsSampleGenerated)) /
      elapsed;
  displayedGameFps = static_cast<float>(gameFps);
  displayedOutputFps = static_cast<float>(outputFps);
  fpsSampleTime = now;
  fpsSampleReal = real;
  fpsSampleGenerated = generated;
}

[[nodiscard]] std::string fpsLine(const bool frameGenerationActive) {
  const std::string game =
      std::to_string(static_cast<int>(displayedGameFps + 0.5F));
  if (!frameGenerationActive)
    return "unifg - " + game + " fps";
  const std::string output =
      std::to_string(static_cast<int>(displayedOutputFps + 0.5F));
  return "unifg - " + game + " -> " + output + " fps";
}

[[nodiscard]] std::string statusLine() {
  const LayerStatus current = status();
  switch (current.kind) {
  case StatusKind::Off:
    return "status: off";
  case StatusKind::On:
    return "status: on";
  case StatusKind::Error:
    return "status: error: " + current.message;
  }
  return "status: off";
}

void applyConfiguration(const bool pipelinesChanged) {
  try {
    validateConfig();
  } catch (const Failure &error) {
    reportError(error.what());
    return;
  }
  if (config().enabled) {
    try {
      validateModel(config().dll, config().precision);
    } catch (const Failure &error) {
      saveConfig();
      if (pipelinesChanged)
        configRevision().fetch_add(1, std::memory_order_relaxed);
      recreationRequested().store(true, std::memory_order_relaxed);
      reportError(error.what());
      return;
    }
  }
  saveConfig();
  if (pipelinesChanged)
    configRevision().fetch_add(1, std::memory_order_relaxed);
  recreationRequested().store(true, std::memory_order_relaxed);
  const bool enabled = config().enabled;
  setStatus(enabled ? StatusKind::On : StatusKind::Off);
  log("configuration applied: enabled=" + std::string(enabled ? "on" : "off") +
      " multiplier=" + std::to_string(config().multiplier) +
      " flow=" + std::to_string(config().flow) + " model=" +
      std::string(config().model == Model::Quality ? "quality"
                                                   : "performance") +
      " precision=" +
      std::string(config().precision == Precision::Fp16 ? "fp16" : "fp32"));
}

void buildMenu() {
  if (!menuOpen)
    return;
  ImGui::SetNextWindowPos(ImVec2(0.0F, 28.0F), ImGuiCond_FirstUseEver);
  if (!ImGui::Begin("unifg", &menuOpen)) {
    ImGui::End();
    return;
  }
  if (!dllBufferLoaded) {
    dllBufferLoaded = true;
    std::snprintf(dllBuffer, sizeof(dllBuffer), "%s", config().dll.c_str());
  }
  if (!fieldValueLoaded) {
    fieldValueLoaded = true;
    multiplierValue = static_cast<int>(config().multiplier);
    modelIndex = config().model == Model::Performance ? 1 : 0;
    precisionIndex = config().precision == Precision::Fp16 ? 1 : 0;
    flowValue = config().flow;
  }

  bool pipelinesChanged = false;
  bool applied = false;

  static_cast<void>(ImGui::InputText("dll", dllBuffer, sizeof(dllBuffer)));
  if (ImGui::IsItemDeactivatedAfterEdit()) {
    config().dll = dllBuffer;
    pipelinesChanged = true;
    applied = true;
  }
  static_cast<void>(ImGui::SliderInt("multiplier", &multiplierValue, 2, 5));
  if (ImGui::IsItemDeactivatedAfterEdit()) {
    config().multiplier = static_cast<size_t>(multiplierValue);
    applied = true;
  }
  constexpr const char *models[]{"quality", "performance"};
  if (ImGui::Combo("model", &modelIndex, models, 2)) {
    config().model = modelIndex == 1 ? Model::Performance : Model::Quality;
    pipelinesChanged = true;
    applied = true;
  }
  static_cast<void>(ImGui::InputFloat("flow", &flowValue, 0.0F, 0.0F, "%.2f"));
  if (ImGui::IsItemDeactivatedAfterEdit()) {
    config().flow = flowValue;
    applied = true;
  }
  constexpr const char *precisions[]{"fp32", "fp16"};
  if (ImGui::Combo("precision", &precisionIndex, precisions, 2)) {
    config().precision =
        precisionIndex == 1 ? Precision::Fp16 : Precision::Fp32;
    pipelinesChanged = true;
    applied = true;
  }
  bool enabled = config().enabled;
  if (ImGui::Checkbox("frame generation", &enabled)) {
    config().enabled = enabled;
    applied = true;
  }
  if (applied)
    applyConfiguration(pipelinesChanged);

  const LayerStatus current = status();
  if (current.kind == StatusKind::Error)
    ImGui::TextColored(ImVec4(1.0F, 0.35F, 0.35F, 1.0F), "%s",
                       statusLine().c_str());
  else
    ImGui::TextUnformatted(statusLine().c_str());
}
}

void overlayInitialize(const Gpu &gpu, SwapchainState &state) {
  InstanceState *instance = instanceState();
  if (!instance)
    throw Failure("vulkan instance state is unavailable");
  imguiGpu = &gpu;
  if (instance->overlayInitialized && instance->overlayDevice != gpu.device)
    throw Failure("multiple vulkan devices are not supported");
  if (instance->overlayInitialized) {
    gpu.dfn.DeviceWaitIdle(gpu.device);
    ImGui_ImplVulkan_Shutdown();
    instance->overlayInitialized = false;
  }
  inputInitialize();

  if (!imguiContext) {
    imguiContext = ImGui::CreateContext();
    ImGuiIO &io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    ImFontConfig fontConfig{};
    fontConfig.SizePixels = 16.0F;
    io.Fonts->AddFontDefault(&fontConfig);
    ImGui::StyleColorsDark();
  }

  static void *vulkanLibrary{nullptr};
  if (!vulkanLibrary) {
    vulkanLibrary = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_NOLOAD);
    if (!vulkanLibrary)
      vulkanLibrary = dlopen("libvulkan.so.1", RTLD_NOW);
    if (!vulkanLibrary)
      throw Failure("unable to load libvulkan.so.1");
  }
  static const char *missingFunction{nullptr};
  missingFunction = nullptr;
  const bool functionsLoaded = ImGui_ImplVulkan_LoadFunctions(
      gpu.apiVersion,
      +[](const char *functionName, void *) -> PFN_vkVoidFunction {
        if (imguiGpu) {
          if (!std::strcmp(functionName, "vkGetPhysicalDeviceProperties"))
            return reinterpret_cast<PFN_vkVoidFunction>(
                +[](VkPhysicalDevice, VkPhysicalDeviceProperties *properties) {
                  imguiGpu->ifn.GetPhysicalDeviceProperties(imguiGpu->physical,
                                                            properties);
                });
          if (!std::strcmp(functionName, "vkGetPhysicalDeviceMemoryProperties"))
            return reinterpret_cast<PFN_vkVoidFunction>(
                +[](VkPhysicalDevice,
                    VkPhysicalDeviceMemoryProperties *properties) {
                  imguiGpu->ifn.GetPhysicalDeviceMemoryProperties(
                      imguiGpu->physical, properties);
                });
          if (!std::strcmp(functionName,
                           "vkGetPhysicalDeviceQueueFamilyProperties"))
            return reinterpret_cast<PFN_vkVoidFunction>(
                +[](VkPhysicalDevice, uint32_t *count,
                    VkQueueFamilyProperties *properties) {
                  imguiGpu->ifn.GetPhysicalDeviceQueueFamilyProperties(
                      imguiGpu->physical, count, properties);
                });
          if (!std::strcmp(functionName,
                           "vkGetPhysicalDeviceSurfaceCapabilitiesKHR") &&
              imguiGpu->ifn.GetPhysicalDeviceSurfaceCapabilitiesKHR)
            return reinterpret_cast<PFN_vkVoidFunction>(
                +[](VkPhysicalDevice, VkSurfaceKHR surface,
                    VkSurfaceCapabilitiesKHR *capabilities) -> VkResult {
                  return imguiGpu->ifn.GetPhysicalDeviceSurfaceCapabilitiesKHR(
                      imguiGpu->physical, surface, capabilities);
                });
        }
        const auto function = reinterpret_cast<PFN_vkVoidFunction>(
            dlsym(vulkanLibrary, functionName));
        if (!function)
          missingFunction = functionName;
        return function;
      },
      nullptr);
  if (!functionsLoaded)
    throw Failure(std::string("imgui vulkan function is unavailable: ") +
                  (missingFunction ? missingFunction : "unknown"));
  ImGui_ImplVulkan_InitInfo info{};
  info.ApiVersion = gpu.apiVersion;
  info.Instance = gpu.instance;
  info.PhysicalDevice = gpu.physical;
  info.Device = gpu.device;
  info.QueueFamily = gpu.queueFamily;
  info.Queue = gpu.queue;
  info.DescriptorPool = VK_NULL_HANDLE;
  info.DescriptorPoolSize = 64;
  info.MinImageCount = std::max(2U, state.overlay.minImageCount);
  info.ImageCount = static_cast<uint32_t>(state.images.size());
  info.PipelineCache = VK_NULL_HANDLE;
  info.PipelineInfoMain.RenderPass = state.overlay.renderPass;
  info.PipelineInfoMain.Subpass = 0;
  info.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
  info.UseDynamicRendering = false;
  info.Allocator = nullptr;
  info.CheckVkResultFn = nullptr;
  info.MinAllocationSize = 1024U * 1024U;
  if (!ImGui_ImplVulkan_Init(&info))
    throw Failure("imgui vulkan initialization failed");
  instance->overlayInitialized = true;
  instance->overlayDevice = gpu.device;
  log("overlay initialized: images=" + std::to_string(state.images.size()));
}

void overlayShutdown() {
  InstanceState *instance = instanceState();
  if (!instance)
    return;
  if (instance->overlayInitialized) {
    ImGui_ImplVulkan_Shutdown();
    instance->overlayInitialized = false;
    instance->overlayDevice = VK_NULL_HANDLE;
    log("overlay shut down");
  }
  imguiGpu = nullptr;
  if (imguiContext) {
    ImGui::DestroyContext(imguiContext);
    imguiContext = nullptr;
    dllBufferLoaded = false;
    fieldValueLoaded = false;
    fpsInitialized = false;
  }
}

void overlayBuildUi(const Gpu &gpu, SwapchainState &state) {
  static_cast<void>(gpu);
  static_cast<void>(state);
  InstanceState *instance = instanceState();
  if (!instance || !instance->overlayInitialized || !imguiContext)
    return;

  if (inputPoll(menuOpen))
    menuOpen = !menuOpen;
  updateFps();

  ImGuiIO &io = ImGui::GetIO();
  io.DisplaySize = ImVec2(static_cast<float>(state.extent.width),
                          static_cast<float>(state.extent.height));
  io.DisplayFramebufferScale = ImVec2(1.0F, 1.0F);
  static std::chrono::steady_clock::time_point previousFrame{};
  const auto currentFrame = std::chrono::steady_clock::now();
  if (previousFrame.time_since_epoch().count() == 0)
    previousFrame = currentFrame - std::chrono::milliseconds(16);
  const auto frameTime =
      std::chrono::duration_cast<std::chrono::duration<float>>(currentFrame -
                                                               previousFrame);
  previousFrame = currentFrame;
  io.DeltaTime = std::max(frameTime.count(), 1.0e-4F);

  ImGui_ImplVulkan_NewFrame();
  ImGui::NewFrame();

  const bool frameGenerationActive = state.provisioned && state.context &&
                                     config().enabled &&
                                     status().kind != StatusKind::Error;
  const std::string fps = fpsLine(frameGenerationActive);
  ImGui::SetNextWindowPos(ImVec2(4.0F, 4.0F), ImGuiCond_Always);
  ImGui::SetNextWindowBgAlpha(0.6F);
  constexpr ImGuiWindowFlags statusFlags =
      ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
      ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
      ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoInputs |
      ImGuiWindowFlags_NoBackground;
  if (ImGui::Begin("##unifgstatus", nullptr, statusFlags)) {
    const LayerStatus current = status();
    if (current.kind == StatusKind::Error)
      ImGui::TextColored(ImVec4(1.0F, 0.35F, 0.35F, 1.0F), "%s", fps.c_str());
    else
      ImGui::TextUnformatted(fps.c_str());
  }
  ImGui::End();

  buildMenu();

  ImGui::EndFrame();
  ImGui::Render();
}

void overlayRecord(const Gpu &gpu, SwapchainState &state,
                   const VkCommandBuffer commandBuffer,
                   const uint32_t imageIndex) {
  InstanceState *instance = instanceState();
  if (!instance || !instance->overlayInitialized || !imguiContext)
    return;
  if (imageIndex >= state.overlay.framebuffers.size())
    return;
  if (!ImGui::GetDrawData())
    return;

  const VkImageMemoryBarrier transition =
      barrier(state.images.at(imageIndex), 0,
              VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                  VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
              VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
              VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
  gpu.dfn.CmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
                             0, VK_NULL_HANDLE, 0, VK_NULL_HANDLE, 1,
                             &transition);

  const VkRenderPassBeginInfo passInfo{
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = state.overlay.renderPass,
      .framebuffer = state.overlay.framebuffers.at(imageIndex),
      .renderArea =
          {
              .offset = {0, 0},
              .extent = state.extent,
          },
      .clearValueCount = 0,
      .pClearValues = nullptr,
  };
  gpu.dfn.CmdBeginRenderPass(commandBuffer, &passInfo,
                             VK_SUBPASS_CONTENTS_INLINE);
  ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), commandBuffer);
  gpu.dfn.CmdEndRenderPass(commandBuffer);
}

}

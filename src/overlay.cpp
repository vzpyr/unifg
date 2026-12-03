#include "unifg.hpp"

#include "font.hpp"
#include "imgui.h"
#include "imgui_impl_vulkan.h"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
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
float minFpsValue{0.0F};
int modelIndex{0};
float flowValue{0.8F};
int afmfPerformanceModeIndex{0};
int afmfSearchModeIndex{0};
int afmfFastMotionIndex{0};
int afmfStaticBlockSadValue{128};
bool afmfGovernorValue{true};
bool afmfHudDetectionValue{true};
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
    return "unifg | " + game + " fps";
  const std::string output =
      std::to_string(static_cast<int>(displayedOutputFps + 0.5F));
  return "unifg | " + game + " -> " + output + " fps";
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
  if (config().frameGeneration && isLsfgModel(config().model)) {
    try {
      validateModel(config().dll);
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
  const bool frameGeneration = config().frameGeneration;
  setStatus(frameGeneration ? StatusKind::On : StatusKind::Off);
  log("configuration applied: frameGeneration=" +
      std::string(frameGeneration ? "on" : "off") +
      " multiplier=" + std::to_string(config().multiplier) +
      " flow=" + std::to_string(config().flow) + " model=" +
      std::string(config().model == Model::Afmf
                      ? "afmf"
                      : (config().model == Model::Quality ? "quality"
                                                          : "performance")));
}

void buildMenu() {
  if (!menuOpen)
    return;
  ImGui::SetNextWindowPos(ImVec2(0.0F, 6.0F + ImGui::GetFontSize() + 6.0F),
                          ImGuiCond_FirstUseEver);
  ImGui::SetNextWindowSizeConstraints(ImVec2(420.0F, -1.0F),
                                      ImVec2(420.0F, -1.0F));
  const std::string title = "unifg | " + std::string(unifgVersion);
  if (!ImGui::Begin(title.c_str(), &menuOpen,
                    ImGuiWindowFlags_AlwaysAutoResize)) {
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
    minFpsValue = config().minFps;
    modelIndex = config().model == Model::Afmf
                     ? 2
                     : (config().model == Model::Performance ? 1 : 0);
    flowValue = config().flow;
    afmfPerformanceModeIndex =
        config().afmfPerformanceMode == AfmfPerformanceMode::Performance
            ? 2
            : (config().afmfPerformanceMode == AfmfPerformanceMode::Quality
                   ? 1
                   : 0);
    afmfSearchModeIndex =
        config().afmfSearchMode == AfmfSearchMode::High
            ? 2
            : (config().afmfSearchMode == AfmfSearchMode::Standard ? 1 : 0);
    afmfFastMotionIndex =
        config().afmfFastMotion == AfmfFastMotion::Repeat ? 1 : 0;
    afmfGovernorValue = config().afmfGovernor;
    afmfStaticBlockSadValue = static_cast<int>(config().afmfStaticBlockSad);
    afmfHudDetectionValue = config().afmfHudDetection;
  }

  bool pipelinesChanged = false;
  bool applied = false;

  bool frameGeneration = config().frameGeneration;
  if (ImGui::Checkbox("frame generation", &frameGeneration)) {
    config().frameGeneration = frameGeneration;
    applied = true;
  }
  bool fpsOverlay = config().fpsOverlay;
  if (ImGui::Checkbox("fps overlay", &fpsOverlay)) {
    config().fpsOverlay = fpsOverlay;
    applied = true;
  }

  const bool minFpsNegative = minFpsValue < 0.0F;
  if (minFpsNegative)
    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0F, 0.35F, 0.35F, 1.0F));
  const bool minFpsEdited =
      ImGui::InputFloat("min fps (0=\u221E)", &minFpsValue, 0.0F, 0.0F, "%.0f");
  if (minFpsNegative)
    ImGui::PopStyleColor();
  if (minFpsEdited) {
    config().minFps = minFpsValue;
    applied = true;
  }

  constexpr const char *models[]{"lsfg quality", "lsfg performance", "afmf"};
  if (ImGui::Combo("model", &modelIndex, models, 3)) {
    if (modelIndex == 2)
      config().model = Model::Afmf;
    else if (modelIndex == 1)
      config().model = Model::Performance;
    else
      config().model = Model::Quality;
    pipelinesChanged = true;
    applied = true;
  }

  if (isLsfgModel(config().model)) {
    bool debugMotionFlow = config().debugMotionFlow;
    if (ImGui::Checkbox("debug motion flow", &debugMotionFlow)) {
      config().debugMotionFlow = debugMotionFlow;
      saveConfig();
    }
    static_cast<void>(ImGui::SliderInt("multiplier", &multiplierValue, 2, 5));
    if (ImGui::IsItemDeactivatedAfterEdit()) {
      config().multiplier = static_cast<size_t>(multiplierValue);
      applied = true;
    }
    static_cast<void>(
        ImGui::SliderFloat("flow", &flowValue, 0.25F, 1.0F, "%.2f"));
    if (ImGui::IsItemDeactivatedAfterEdit()) {
      config().flow = flowValue;
      applied = true;
    }
    static_cast<void>(ImGui::InputText("dll", dllBuffer, sizeof(dllBuffer)));
    if (ImGui::IsItemDeactivatedAfterEdit()) {
      config().dll = dllBuffer;
      pipelinesChanged = true;
      applied = true;
    }
  } else if (isAfmfModel(config().model)) {
    constexpr const char *perfModes[]{"auto", "quality", "performance"};
    if (ImGui::Combo("performance mode", &afmfPerformanceModeIndex, perfModes,
                     3)) {
      if (afmfPerformanceModeIndex == 2)
        config().afmfPerformanceMode = AfmfPerformanceMode::Performance;
      else if (afmfPerformanceModeIndex == 1)
        config().afmfPerformanceMode = AfmfPerformanceMode::Quality;
      else
        config().afmfPerformanceMode = AfmfPerformanceMode::Auto;
      pipelinesChanged = true;
      applied = true;
    }
    constexpr const char *searchModes[]{"auto", "standard", "high"};
    if (ImGui::Combo("search mode", &afmfSearchModeIndex, searchModes, 3)) {
      if (afmfSearchModeIndex == 2)
        config().afmfSearchMode = AfmfSearchMode::High;
      else if (afmfSearchModeIndex == 1)
        config().afmfSearchMode = AfmfSearchMode::Standard;
      else
        config().afmfSearchMode = AfmfSearchMode::Auto;
      pipelinesChanged = true;
      applied = true;
    }
    constexpr const char *motionResponses[]{"blend", "repeat"};
    if (ImGui::Combo("fast motion", &afmfFastMotionIndex, motionResponses, 2)) {
      config().afmfFastMotion = afmfFastMotionIndex == 1
                                    ? AfmfFastMotion::Repeat
                                    : AfmfFastMotion::Blend;
      applied = true;
    }
    if (ImGui::Checkbox("governor", &afmfGovernorValue)) {
      config().afmfGovernor = afmfGovernorValue;
      applied = true;
    }
    if (ImGui::Checkbox("hud detection", &afmfHudDetectionValue)) {
      config().afmfHudDetection = afmfHudDetectionValue;
      applied = true;
    }
    static_cast<void>(
        ImGui::SliderInt("static block sad", &afmfStaticBlockSadValue, 0, 512));
    if (ImGui::IsItemDeactivatedAfterEdit()) {
      config().afmfStaticBlockSad =
          static_cast<uint32_t>(afmfStaticBlockSadValue);
      pipelinesChanged = true;
      applied = true;
    }
  }

  if (applied)
    applyConfiguration(pipelinesChanged);

  const LayerStatus current = status();
  if (current.kind == StatusKind::Error)
    ImGui::TextColored(ImVec4(1.0F, 0.35F, 0.35F, 1.0F), "%s",
                       statusLine().c_str());
  else
    ImGui::TextUnformatted(statusLine().c_str());
  ImGui::End();
}
} // namespace

void overlayInitialize(const Gpu &gpu, SwapchainState &state) {
  InstanceState *instance = instanceState();
  if (!instance)
    throw Failure("vulkan instance state is unavailable");
  if (instance->overlayInitialized && instance->overlayDevice != gpu.device) {
    log("overlay already active on another device; skipping for this device");
    return;
  }
  imguiGpu = &gpu;
  if (instance->overlayInitialized) {
    {
      const std::lock_guard qLock(gpu.queueMutex);
      gpu.dfn.DeviceWaitIdle(gpu.device);
    }
    ImGui_ImplVulkan_Shutdown();
    instance->overlayInitialized = false;
  }
  inputInitialize();

  if (!imguiContext) {
    imguiContext = ImGui::CreateContext();
    ImGuiIO &io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.IniFilename = nullptr;

    ImFontConfig fontConfig{};
    fontConfig.FontDataOwnedByAtlas = false;
    io.Fonts->AddFontFromMemoryTTF(const_cast<uint8_t *>(stackSansTextTtf),
                                   static_cast<int>(sizeof(stackSansTextTtf)),
                                   16.0F, &fontConfig);

    ImGuiStyle &style = ImGui::GetStyle();
    style.WindowRounding = 8.0F;
    style.ChildRounding = 6.0F;
    style.FrameRounding = 6.0F;
    style.PopupRounding = 6.0F;
    style.ScrollbarRounding = 6.0F;
    style.GrabRounding = 6.0F;
    style.TabRounding = 6.0F;

    style.WindowPadding = ImVec2(12.0F, 12.0F);
    style.FramePadding = ImVec2(8.0F, 5.0F);
    style.ItemSpacing = ImVec2(8.0F, 8.0F);
    style.ItemInnerSpacing = ImVec2(6.0F, 6.0F);
    style.WindowBorderSize = 1.0F;
    style.FrameBorderSize = 0.0F;
    style.PopupBorderSize = 1.0F;

    ImVec4 *colors = style.Colors;
    colors[ImGuiCol_Text] = ImVec4(0.92F, 0.92F, 0.92F, 1.00F);
    colors[ImGuiCol_TextDisabled] = ImVec4(0.50F, 0.50F, 0.50F, 1.00F);
    colors[ImGuiCol_WindowBg] = ImVec4(0.08F, 0.08F, 0.09F, 0.92F);
    colors[ImGuiCol_ChildBg] = ImVec4(0.00F, 0.00F, 0.00F, 0.00F);
    colors[ImGuiCol_PopupBg] = ImVec4(0.12F, 0.12F, 0.13F, 0.96F);
    colors[ImGuiCol_Border] = ImVec4(0.22F, 0.22F, 0.24F, 0.60F);
    colors[ImGuiCol_BorderShadow] = ImVec4(0.00F, 0.00F, 0.00F, 0.00F);
    colors[ImGuiCol_FrameBg] = ImVec4(0.16F, 0.16F, 0.18F, 0.80F);
    colors[ImGuiCol_FrameBgHovered] = ImVec4(0.24F, 0.24F, 0.26F, 0.80F);
    colors[ImGuiCol_FrameBgActive] = ImVec4(0.30F, 0.30F, 0.32F, 0.90F);
    colors[ImGuiCol_TitleBg] = ImVec4(0.08F, 0.08F, 0.09F, 1.00F);
    colors[ImGuiCol_TitleBgActive] = ImVec4(0.12F, 0.12F, 0.14F, 1.00F);
    colors[ImGuiCol_TitleBgCollapsed] = ImVec4(0.08F, 0.08F, 0.09F, 0.75F);
    colors[ImGuiCol_MenuBarBg] = ImVec4(0.10F, 0.10F, 0.11F, 1.00F);
    colors[ImGuiCol_ScrollbarBg] = ImVec4(0.08F, 0.08F, 0.09F, 0.50F);
    colors[ImGuiCol_ScrollbarGrab] = ImVec4(0.24F, 0.24F, 0.26F, 0.80F);
    colors[ImGuiCol_ScrollbarGrabHovered] = ImVec4(0.32F, 0.32F, 0.35F, 0.80F);
    colors[ImGuiCol_ScrollbarGrabActive] = ImVec4(0.40F, 0.40F, 0.44F, 0.90F);
    colors[ImGuiCol_CheckMark] = ImVec4(0.92F, 0.92F, 0.92F, 1.00F);
    colors[ImGuiCol_CheckboxSelectedBg] = ImVec4(0.24F, 0.24F, 0.26F, 1.00F);
    colors[ImGuiCol_SliderGrab] = ImVec4(0.55F, 0.55F, 0.58F, 1.00F);
    colors[ImGuiCol_SliderGrabActive] = ImVec4(0.75F, 0.75F, 0.78F, 1.00F);
    colors[ImGuiCol_Button] = ImVec4(0.18F, 0.18F, 0.20F, 0.80F);
    colors[ImGuiCol_ButtonHovered] = ImVec4(0.28F, 0.28F, 0.30F, 0.90F);
    colors[ImGuiCol_ButtonActive] = ImVec4(0.38F, 0.38F, 0.40F, 1.00F);
    colors[ImGuiCol_Header] = ImVec4(0.20F, 0.20F, 0.22F, 0.80F);
    colors[ImGuiCol_HeaderHovered] = ImVec4(0.28F, 0.28F, 0.30F, 0.90F);
    colors[ImGuiCol_HeaderActive] = ImVec4(0.35F, 0.35F, 0.38F, 1.00F);
    colors[ImGuiCol_Separator] = ImVec4(0.22F, 0.22F, 0.24F, 0.60F);
    colors[ImGuiCol_SeparatorHovered] = ImVec4(0.35F, 0.35F, 0.38F, 0.78F);
    colors[ImGuiCol_SeparatorActive] = ImVec4(0.45F, 0.45F, 0.48F, 1.00F);
    colors[ImGuiCol_ResizeGrip] = ImVec4(0.22F, 0.22F, 0.24F, 0.40F);
    colors[ImGuiCol_ResizeGripHovered] = ImVec4(0.35F, 0.35F, 0.38F, 0.67F);
    colors[ImGuiCol_ResizeGripActive] = ImVec4(0.50F, 0.50F, 0.54F, 0.95F);
    colors[ImGuiCol_Tab] = ImVec4(0.14F, 0.14F, 0.16F, 0.86F);
    colors[ImGuiCol_TabHovered] = ImVec4(0.26F, 0.26F, 0.28F, 0.80F);
    colors[ImGuiCol_TabSelected] = ImVec4(0.22F, 0.22F, 0.24F, 1.00F);
    colors[ImGuiCol_TabDimmed] = ImVec4(0.10F, 0.10F, 0.11F, 0.97F);
    colors[ImGuiCol_TabDimmedSelected] = ImVec4(0.16F, 0.16F, 0.18F, 1.00F);
    colors[ImGuiCol_TableHeaderBg] = ImVec4(0.14F, 0.14F, 0.16F, 1.00F);
    colors[ImGuiCol_TableBorderStrong] = ImVec4(0.24F, 0.24F, 0.26F, 1.00F);
    colors[ImGuiCol_TableBorderLight] = ImVec4(0.18F, 0.18F, 0.20F, 1.00F);
    colors[ImGuiCol_TableRowBg] = ImVec4(0.00F, 0.00F, 0.00F, 0.00F);
    colors[ImGuiCol_TableRowBgAlt] = ImVec4(1.00F, 1.00F, 1.00F, 0.03F);
    colors[ImGuiCol_TextSelectedBg] = ImVec4(0.35F, 0.35F, 0.38F, 0.45F);
    colors[ImGuiCol_NavCursor] = ImVec4(0.60F, 0.60F, 0.64F, 0.80F);
    colors[ImGuiCol_NavWindowingHighlight] = ImVec4(1.00F, 1.00F, 1.00F, 0.70F);
    colors[ImGuiCol_NavWindowingDimBg] = ImVec4(0.08F, 0.08F, 0.09F, 0.50F);
    colors[ImGuiCol_ModalWindowDimBg] = ImVec4(0.08F, 0.08F, 0.09F, 0.50F);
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
  if (!instance || !instance->overlayInitialized || !imguiContext ||
      instance->overlayDevice != gpu.device)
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

  if (config().fpsOverlay) {
    const bool frameGenerationActive =
        state.provisioned && state.context && config().frameGeneration &&
        status().kind != StatusKind::Error &&
        (config().minFps <= 0.0F || displayedGameFps >= config().minFps);
    const std::string fps = fpsLine(frameGenerationActive);
    ImDrawList *drawList = ImGui::GetForegroundDrawList();
    constexpr ImVec2 pos(6.0F, 6.0F);
    constexpr ImU32 shadowColor = IM_COL32(0, 0, 0, 220);
    const ImU32 textColor = (status().kind == StatusKind::Error)
                                ? IM_COL32(255, 90, 90, 255)
                                : IM_COL32(235, 235, 235, 255);

    drawList->AddText(ImVec2(pos.x + 1.0F, pos.y + 1.0F), shadowColor,
                      fps.c_str());
    drawList->AddText(ImVec2(pos.x - 1.0F, pos.y + 1.0F), shadowColor,
                      fps.c_str());
    drawList->AddText(ImVec2(pos.x + 1.0F, pos.y - 1.0F), shadowColor,
                      fps.c_str());
    drawList->AddText(ImVec2(pos.x - 1.0F, pos.y - 1.0F), shadowColor,
                      fps.c_str());
    drawList->AddText(pos, textColor, fps.c_str());
  }

  buildMenu();

  ImGui::EndFrame();
  ImGui::Render();
}

bool overlayActive() { return config().fpsOverlay || menuOpen; }

void overlayRecord(const Gpu &gpu, SwapchainState &state,
                   const VkCommandBuffer commandBuffer,
                   const uint32_t imageIndex) {
  if (!overlayActive())
    return;
  InstanceState *instance = instanceState();
  if (!instance || !instance->overlayInitialized || !imguiContext ||
      instance->overlayDevice != gpu.device)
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

} // namespace unifg

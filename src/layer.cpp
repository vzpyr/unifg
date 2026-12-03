#include "afmf.hpp"
#include "unifg.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace unifg {
namespace {
std::unique_ptr<LayerInfo> globalLayerInfo;
std::unique_ptr<InstanceState> globalInstanceState;
std::once_flag initializeOnce;

std::shared_mutex &handleMapMutex() {
  static std::shared_mutex mutex;
  return mutex;
}

std::unordered_map<VkQueue, Gpu *> &queueToGpuMap() {
  static std::unordered_map<VkQueue, Gpu *> map;
  return map;
}

std::unordered_map<VkDevice, Gpu *> &deviceToGpuMap() {
  static std::unordered_map<VkDevice, Gpu *> map;
  return map;
}

[[nodiscard]] Gpu *findGpuByQueue(const VkQueue queue) {
  const std::shared_lock lock(handleMapMutex());
  const auto found = queueToGpuMap().find(queue);
  return found == queueToGpuMap().end() ? nullptr : found->second;
}

[[nodiscard]] Gpu *findGpuByDevice(const VkDevice device) {
  const std::shared_lock lock(handleMapMutex());
  const auto found = deviceToGpuMap().find(device);
  return found == deviceToGpuMap().end() ? nullptr : found->second;
}

void registerDeviceHandle(const VkDevice device, Gpu *const gpu) {
  if (device == VK_NULL_HANDLE || !gpu)
    return;
  const std::unique_lock lock(handleMapMutex());
  deviceToGpuMap()[device] = gpu;
}

void registerQueueHandle(const VkQueue queue, Gpu *const gpu) {
  if (queue == VK_NULL_HANDLE || !gpu)
    return;
  const std::unique_lock lock(handleMapMutex());
  queueToGpuMap()[queue] = gpu;
}

void unregisterDeviceHandles(const VkDevice device, const Gpu *const gpu) {
  const std::unique_lock lock(handleMapMutex());
  deviceToGpuMap().erase(device);
  std::erase_if(queueToGpuMap(),
                [gpu](const auto &entry) { return entry.second == gpu; });
}

template <typename T>
[[nodiscard]] T optionalDeviceProc(PFN_vkGetDeviceProcAddr next,
                                   VkDevice device, const char *name) {
  return reinterpret_cast<T>(next(device, name));
}

template <typename T>
[[nodiscard]] T instanceProc(PFN_vkGetInstanceProcAddr next,
                             VkInstance instance, const char *name,
                             const bool required) {
  T function = reinterpret_cast<T>(next(instance, name));
  if (!function && required)
    throw Failure(std::string("missing instance function ") + name);
  return function;
}

template <typename T>
[[nodiscard]] T deviceProc(PFN_vkGetDeviceProcAddr next, VkDevice device,
                           const char *name) {
  T function = reinterpret_cast<T>(next(device, name));
  if (!function)
    throw Failure(std::string("missing device function ") + name);
  return function;
}

[[nodiscard]] InstanceFuncs loadInstanceFuncs(PFN_vkGetInstanceProcAddr next,
                                              VkInstance instance) {
  return InstanceFuncs{
      .DestroyInstance = instanceProc<PFN_vkDestroyInstance>(
          next, instance, "vkDestroyInstance", true),
      .EnumeratePhysicalDevices = instanceProc<PFN_vkEnumeratePhysicalDevices>(
          next, instance, "vkEnumeratePhysicalDevices", false),
      .EnumeratePhysicalDeviceGroups =
          instanceProc<PFN_vkEnumeratePhysicalDeviceGroups>(
              next, instance, "vkEnumeratePhysicalDeviceGroups", false),
      .GetPhysicalDeviceQueueFamilyProperties =
          instanceProc<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
              next, instance, "vkGetPhysicalDeviceQueueFamilyProperties", true),
      .GetPhysicalDeviceProperties =
          instanceProc<PFN_vkGetPhysicalDeviceProperties>(
              next, instance, "vkGetPhysicalDeviceProperties", true),
      .GetPhysicalDeviceFeatures2 =
          instanceProc<PFN_vkGetPhysicalDeviceFeatures2>(
              next, instance, "vkGetPhysicalDeviceFeatures2", false),
      .GetPhysicalDeviceProperties2 = nullptr,
      .GetPhysicalDeviceMemoryProperties =
          instanceProc<PFN_vkGetPhysicalDeviceMemoryProperties>(
              next, instance, "vkGetPhysicalDeviceMemoryProperties", true),
      .GetPhysicalDeviceFormatProperties = nullptr,
      .EnumerateDeviceExtensionProperties = nullptr,
      .CreateDevice = instanceProc<PFN_vkCreateDevice>(next, instance,
                                                       "vkCreateDevice", true),
      .GetDeviceProcAddr = instanceProc<PFN_vkGetDeviceProcAddr>(
          next, instance, "vkGetDeviceProcAddr", false),
      .GetPhysicalDeviceSurfaceCapabilitiesKHR =
          instanceProc<PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR>(
              next, instance, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR",
              false),
      .GetPhysicalDeviceSurfacePresentModesKHR =
          instanceProc<PFN_vkGetPhysicalDeviceSurfacePresentModesKHR>(
              next, instance, "vkGetPhysicalDeviceSurfacePresentModesKHR",
              false),
      .DestroySurfaceKHR = instanceProc<PFN_vkDestroySurfaceKHR>(
          next, instance, "vkDestroySurfaceKHR", false),
      .CreateXlibSurfaceKHR = instanceProc<PFN_vkCreateXlibSurfaceKHR>(
          next, instance, "vkCreateXlibSurfaceKHR", false),
      .CreateXcbSurfaceKHR = instanceProc<PFN_vkCreateXcbSurfaceKHR>(
          next, instance, "vkCreateXcbSurfaceKHR", false),
  };
}

void mutateDeviceFeatures(const Gpu &gpu, VkDeviceCreateInfo &info,
                          VkPhysicalDeviceVulkan12Features &chained12,
                          VkPhysicalDeviceFeatures2 &chainedFeatures,
                          VkPhysicalDeviceFeatures &chainedEnabled) {
  if (gpu.apiVersion < VK_API_VERSION_1_2)
    return;

  VkPhysicalDeviceVulkan12Features supported12{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
  };
  VkPhysicalDeviceFeatures2 supportedFeatures{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
  };
  supportedFeatures.pNext = &supported12;
  gpu.ifn.GetPhysicalDeviceFeatures2(gpu.physical, &supportedFeatures);
  if (supported12.timelineSemaphore != VK_TRUE)
    throw Failure("timeline semaphores are not supported");
  if (!gpu.extendedFormats)
    throw Failure("storage image extended formats are not supported");

  VkPhysicalDeviceVulkan12Features *chain12 = nullptr;
  for (void *node = const_cast<void *>(info.pNext); node != nullptr;) {
    auto *header = static_cast<VkBaseOutStructure *>(node);
    if (header->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES)
      chain12 = reinterpret_cast<VkPhysicalDeviceVulkan12Features *>(node);
    node = header->pNext;
  }
  if (!chain12) {
    chained12 = VkPhysicalDeviceVulkan12Features{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
    };
    chained12.pNext = const_cast<void *>(info.pNext);
    info.pNext = &chained12;
    chain12 = &chained12;
  }
  chain12->timelineSemaphore = VK_TRUE;

  VkPhysicalDeviceFeatures2 *chainFeatures = nullptr;
  for (void *node = const_cast<void *>(info.pNext); node != nullptr;) {
    auto *header = static_cast<VkBaseOutStructure *>(node);
    if (header->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2)
      chainFeatures = reinterpret_cast<VkPhysicalDeviceFeatures2 *>(node);
    node = header->pNext;
  }
  if (chainFeatures) {
    chainFeatures->features.shaderStorageImageExtendedFormats = VK_TRUE;
  } else if (info.pEnabledFeatures) {
    chainedEnabled = *info.pEnabledFeatures;
    chainedEnabled.shaderStorageImageExtendedFormats = VK_TRUE;
    info.pEnabledFeatures = &chainedEnabled;
  } else {
    chainedFeatures = VkPhysicalDeviceFeatures2{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
    };
    chainedFeatures.features.shaderStorageImageExtendedFormats = VK_TRUE;
    chainedFeatures.pNext = const_cast<void *>(info.pNext);
    info.pNext = &chainedFeatures;
  }
}
} // namespace

LayerInfo *layerInfo() { return globalLayerInfo.get(); }

InstanceState *instanceState() { return globalInstanceState.get(); }

VkResult enumeratePhysicalDevices(const VkInstance instance,
                                  uint32_t *const pPhysicalDeviceCount,
                                  VkPhysicalDevice *const pPhysicalDevices) {
  PFN_vkEnumeratePhysicalDevices nextEnumerate = nullptr;
  {
    const std::lock_guard lock(stateMutex());
    if (!globalInstanceState)
      return VK_ERROR_INITIALIZATION_FAILED;
    const auto found = globalInstanceState->instances.find(instance);
    if (found == globalInstanceState->instances.end() ||
        !found->second.funcs.EnumeratePhysicalDevices)
      return VK_ERROR_INITIALIZATION_FAILED;
    nextEnumerate = found->second.funcs.EnumeratePhysicalDevices;
  }
  const VkResult result =
      nextEnumerate(instance, pPhysicalDeviceCount, pPhysicalDevices);
  if (result == VK_SUCCESS && pPhysicalDevices && pPhysicalDeviceCount) {
    const std::lock_guard lock(stateMutex());
    if (globalInstanceState) {
      for (uint32_t index = 0; index < *pPhysicalDeviceCount; ++index) {
        if (pPhysicalDevices[index] != VK_NULL_HANDLE)
          globalInstanceState->physicalToInstance[pPhysicalDevices[index]] =
              instance;
      }
    }
  }
  return result;
}

VkResult enumeratePhysicalDeviceGroups(
    const VkInstance instance, uint32_t *const pPhysicalDeviceGroupCount,
    VkPhysicalDeviceGroupProperties *const pPhysicalDeviceGroupProperties) {
  PFN_vkEnumeratePhysicalDeviceGroups nextEnumerate = nullptr;
  {
    const std::lock_guard lock(stateMutex());
    if (!globalInstanceState)
      return VK_ERROR_INITIALIZATION_FAILED;
    const auto found = globalInstanceState->instances.find(instance);
    if (found == globalInstanceState->instances.end() ||
        !found->second.funcs.EnumeratePhysicalDeviceGroups)
      return VK_ERROR_INITIALIZATION_FAILED;
    nextEnumerate = found->second.funcs.EnumeratePhysicalDeviceGroups;
  }
  const VkResult result = nextEnumerate(instance, pPhysicalDeviceGroupCount,
                                        pPhysicalDeviceGroupProperties);
  if (result == VK_SUCCESS && pPhysicalDeviceGroupProperties &&
      pPhysicalDeviceGroupCount) {
    const std::lock_guard lock(stateMutex());
    if (globalInstanceState) {
      for (uint32_t i = 0; i < *pPhysicalDeviceGroupCount; ++i) {
        for (uint32_t j = 0;
             j < pPhysicalDeviceGroupProperties[i].physicalDeviceCount; ++j) {
          const VkPhysicalDevice phys =
              pPhysicalDeviceGroupProperties[i].physicalDevices[j];
          if (phys != VK_NULL_HANDLE)
            globalInstanceState->physicalToInstance[phys] = instance;
        }
      }
    }
  }
  return result;
}

void initializeLayer() {
  std::call_once(initializeOnce, [] {
    try {
      loadConfig();
    } catch (const std::exception &error) {
      fatal(error.what());
    }
    auto info = std::make_unique<LayerInfo>();
    info->map = {
        {"vkCreateInstance", reinterpret_cast<PFN_vkVoidFunction>(
                                 +[](const VkInstanceCreateInfo *createInfo,
                                     const VkAllocationCallbacks *allocator,
                                     VkInstance *instance) -> VkResult {
                                   return createInstance(createInfo, allocator,
                                                         instance);
                                 })},
        {"vkDestroyInstance",
         reinterpret_cast<PFN_vkVoidFunction>(
             +[](VkInstance instance, const VkAllocationCallbacks *allocator) {
               destroyInstance(instance, allocator);
             })},
        {"vkEnumeratePhysicalDevices",
         reinterpret_cast<PFN_vkVoidFunction>(
             +[](VkInstance instance, uint32_t *pPhysicalDeviceCount,
                 VkPhysicalDevice *pPhysicalDevices) -> VkResult {
               return enumeratePhysicalDevices(instance, pPhysicalDeviceCount,
                                               pPhysicalDevices);
             })},
        {"vkEnumeratePhysicalDeviceGroups",
         reinterpret_cast<PFN_vkVoidFunction>(
             +[](VkInstance instance, uint32_t *pPhysicalDeviceGroupCount,
                 VkPhysicalDeviceGroupProperties
                     *pPhysicalDeviceGroupProperties) -> VkResult {
               return enumeratePhysicalDeviceGroups(
                   instance, pPhysicalDeviceGroupCount,
                   pPhysicalDeviceGroupProperties);
             })},
        {"vkEnumeratePhysicalDeviceGroupsKHR",
         reinterpret_cast<PFN_vkVoidFunction>(
             +[](VkInstance instance, uint32_t *pPhysicalDeviceGroupCount,
                 VkPhysicalDeviceGroupProperties
                     *pPhysicalDeviceGroupProperties) -> VkResult {
               return enumeratePhysicalDeviceGroups(
                   instance, pPhysicalDeviceGroupCount,
                   pPhysicalDeviceGroupProperties);
             })},
        {"vkCreateDevice", reinterpret_cast<PFN_vkVoidFunction>(
                               +[](VkPhysicalDevice physical,
                                   const VkDeviceCreateInfo *createInfo,
                                   const VkAllocationCallbacks *allocator,
                                   VkDevice *device) -> VkResult {
                                 return createDevice(physical, createInfo,
                                                     allocator, device);
                               })},
        {"vkDestroyDevice",
         reinterpret_cast<PFN_vkVoidFunction>(
             +[](VkDevice device, const VkAllocationCallbacks *allocator) {
               destroyDevice(device, allocator);
             })},
        {"vkCreateSwapchainKHR",
         reinterpret_cast<PFN_vkVoidFunction>(
             +[](VkDevice device, const VkSwapchainCreateInfoKHR *createInfo,
                 const VkAllocationCallbacks *allocator,
                 VkSwapchainKHR *swapchain) -> VkResult {
               return createSwapchain(device, createInfo, allocator, swapchain);
             })},
        {"vkDestroySwapchainKHR",
         reinterpret_cast<PFN_vkVoidFunction>(
             +[](VkDevice device, VkSwapchainKHR swapchain,
                 const VkAllocationCallbacks *allocator) {
               destroySwapchain(device, swapchain, allocator);
             })},
        {"vkGetSwapchainImagesKHR",
         reinterpret_cast<PFN_vkVoidFunction>(
             +[](VkDevice device, VkSwapchainKHR swapchain,
                 uint32_t *imageCount, VkImage *images) -> VkResult {
               return getSwapchainImages(device, swapchain, imageCount, images);
             })},
        {"vkAcquireNextImageKHR",
         reinterpret_cast<PFN_vkVoidFunction>(
             +[](VkDevice device, VkSwapchainKHR swapchain, uint64_t timeout,
                 VkSemaphore semaphore, VkFence fence,
                 uint32_t *imageIndex) -> VkResult {
               return acquireNextImage(device, swapchain, timeout, semaphore,
                                       fence, imageIndex);
             })},
        {"vkAcquireNextImage2KHR",
         reinterpret_cast<PFN_vkVoidFunction>(
             +[](VkDevice device, const VkAcquireNextImageInfoKHR *acquireInfo,
                 uint32_t *imageIndex) -> VkResult {
               return acquireNextImage2(device, acquireInfo, imageIndex);
             })},
        {"vkQueueSubmit",
         reinterpret_cast<PFN_vkVoidFunction>(
             +[](VkQueue queue, uint32_t submitCount,
                 const VkSubmitInfo *submits, VkFence fence) -> VkResult {
               Gpu *gpu = findGpuByQueue(queue);
               if (!gpu || !gpu->dfn.QueueSubmit)
                 return VK_ERROR_DEVICE_LOST;
               const std::lock_guard lock(gpu->queueMutex);
               return gpu->dfn.QueueSubmit(queue, submitCount, submits, fence);
             })},
        {"vkQueueSubmit2",
         reinterpret_cast<PFN_vkVoidFunction>(
             +[](VkQueue queue, uint32_t submitCount,
                 const VkSubmitInfo2 *submits, VkFence fence) -> VkResult {
               Gpu *gpu = findGpuByQueue(queue);
               if (!gpu || !gpu->dfn.QueueSubmit2)
                 return VK_ERROR_DEVICE_LOST;
               const std::lock_guard lock(gpu->queueMutex);
               return gpu->dfn.QueueSubmit2(queue, submitCount, submits, fence);
             })},
        {"vkQueueSubmit2KHR",
         reinterpret_cast<PFN_vkVoidFunction>(
             +[](VkQueue queue, uint32_t submitCount,
                 const VkSubmitInfo2KHR *submits, VkFence fence) -> VkResult {
               Gpu *gpu = findGpuByQueue(queue);
               if (!gpu || !gpu->dfn.QueueSubmit2KHR)
                 return VK_ERROR_DEVICE_LOST;
               const std::lock_guard lock(gpu->queueMutex);
               return gpu->dfn.QueueSubmit2KHR(queue, submitCount, submits,
                                               fence);
             })},
        {"vkQueueWaitIdle",
         reinterpret_cast<PFN_vkVoidFunction>(+[](VkQueue queue) -> VkResult {
           Gpu *gpu = findGpuByQueue(queue);
           if (!gpu || !gpu->dfn.QueueWaitIdle)
             return VK_ERROR_DEVICE_LOST;
           const std::lock_guard lock(gpu->queueMutex);
           return gpu->dfn.QueueWaitIdle(queue);
         })},
        {"vkDeviceWaitIdle",
         reinterpret_cast<PFN_vkVoidFunction>(+[](VkDevice device) -> VkResult {
           Gpu *gpu = findGpuByDevice(device);
           if (!gpu || !gpu->dfn.DeviceWaitIdle)
             return VK_ERROR_DEVICE_LOST;
           const std::lock_guard lock(gpu->queueMutex);
           return gpu->dfn.DeviceWaitIdle(device);
         })},
        {"vkGetDeviceQueue", reinterpret_cast<PFN_vkVoidFunction>(
                                 +[](VkDevice device, uint32_t queueFamilyIndex,
                                     uint32_t queueIndex, VkQueue *queue) {
                                   Gpu *gpu = findGpuByDevice(device);
                                   if (!gpu || !gpu->dfn.GetDeviceQueue) {
                                     if (queue)
                                       *queue = VK_NULL_HANDLE;
                                     return;
                                   }
                                   gpu->dfn.GetDeviceQueue(device,
                                                           queueFamilyIndex,
                                                           queueIndex, queue);
                                   if (queue)
                                     registerQueueHandle(*queue, gpu);
                                 })},
        {"vkGetDeviceQueue2",
         reinterpret_cast<PFN_vkVoidFunction>(
             +[](VkDevice device, const VkDeviceQueueInfo2 *queueInfo,
                 VkQueue *queue) {
               Gpu *gpu = findGpuByDevice(device);
               if (!gpu || !gpu->dfn.GetDeviceQueue2) {
                 if (queue)
                   *queue = VK_NULL_HANDLE;
                 return;
               }
               gpu->dfn.GetDeviceQueue2(device, queueInfo, queue);
               if (queue)
                 registerQueueHandle(*queue, gpu);
             })},
        {"vkQueuePresentKHR",
         reinterpret_cast<PFN_vkVoidFunction>(
             +[](VkQueue queue, const VkPresentInfoKHR *presentInfo)
                 -> VkResult { return presentFrames(queue, presentInfo); })},
        {"vkCreateXlibSurfaceKHR",
         reinterpret_cast<PFN_vkVoidFunction>(
             +[](VkInstance instance,
                 const VkXlibSurfaceCreateInfoKHR *createInfo,
                 const VkAllocationCallbacks *allocator,
                 VkSurfaceKHR *surface) -> VkResult {
               InstanceState *state = instanceState();
               if (!state)
                 return VK_ERROR_INITIALIZATION_FAILED;
               const auto instFound = state->instances.find(instance);
               PFN_vkCreateXlibSurfaceKHR create =
                   instFound != state->instances.end()
                       ? instFound->second.funcs.CreateXlibSurfaceKHR
                       : nullptr;
               if (!create)
                 return VK_ERROR_INITIALIZATION_FAILED;
               const VkResult result =
                   create(instance, createInfo, allocator, surface);
               if (result == VK_SUCCESS)
                 state->surfaces[*surface] = SurfaceWindow{
                     .xlibWindow = createInfo->window,
                     .xcbWindow = 0,
                     .instance = instance,
                 };
               return result;
             })},
        {"vkCreateXcbSurfaceKHR",
         reinterpret_cast<PFN_vkVoidFunction>(
             +[](VkInstance instance,
                 const VkXcbSurfaceCreateInfoKHR *createInfo,
                 const VkAllocationCallbacks *allocator,
                 VkSurfaceKHR *surface) -> VkResult {
               InstanceState *state = instanceState();
               if (!state)
                 return VK_ERROR_INITIALIZATION_FAILED;
               const auto instFound = state->instances.find(instance);
               PFN_vkCreateXcbSurfaceKHR create =
                   instFound != state->instances.end()
                       ? instFound->second.funcs.CreateXcbSurfaceKHR
                       : nullptr;
               if (!create)
                 return VK_ERROR_INITIALIZATION_FAILED;
               const VkResult result =
                   create(instance, createInfo, allocator, surface);
               if (result == VK_SUCCESS)
                 state->surfaces[*surface] = SurfaceWindow{
                     .xlibWindow = 0,
                     .xcbWindow = createInfo->window,
                     .instance = instance,
                 };
               return result;
             })},
        {"vkDestroySurfaceKHR",
         reinterpret_cast<PFN_vkVoidFunction>(
             +[](VkInstance instance, VkSurfaceKHR surface,
                 const VkAllocationCallbacks *allocator) {
               InstanceState *state = instanceState();
               if (state) {
                 const auto instFound = state->instances.find(instance);
                 if (instFound != state->instances.end() &&
                     instFound->second.funcs.DestroySurfaceKHR)
                   instFound->second.funcs.DestroySurfaceKHR(instance, surface,
                                                             allocator);
                 state->surfaces.erase(surface);
               }
             })},
    };
    globalLayerInfo = std::move(info);
    globalInstanceState = std::make_unique<InstanceState>();
    std::string processName = "unknown";
    {
      std::ifstream comm("/proc/self/comm");
      std::getline(comm, processName);
    }
    log("layer loaded: process=" + processName);
  });
}

VkResult createInstance(const VkInstanceCreateInfo *info,
                        const VkAllocationCallbacks *allocator,
                        VkInstance *instance) {
  initializeLayer();
  const std::lock_guard lock(stateMutex());
  auto *header = reinterpret_cast<VkLayerInstanceCreateInfo *>(
      const_cast<void *>(info->pNext));
  while (header &&
         (header->sType != VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO ||
          header->function != VK_LAYER_LINK_INFO))
    header = reinterpret_cast<VkLayerInstanceCreateInfo *>(
        const_cast<void *>(header->pNext));
  if (!header || !header->u.pLayerInfo ||
      !header->u.pLayerInfo->pfnNextGetInstanceProcAddr)
    return VK_ERROR_INITIALIZATION_FAILED;

  PFN_vkGetInstanceProcAddr next =
      header->u.pLayerInfo->pfnNextGetInstanceProcAddr;
  header->u.pLayerInfo = header->u.pLayerInfo->pNext;
  if (!globalLayerInfo->nextGetInstanceProcAddr)
    globalLayerInfo->nextGetInstanceProcAddr = next;

  const auto createFunction = reinterpret_cast<PFN_vkCreateInstance>(
      next(VK_NULL_HANDLE, "vkCreateInstance"));
  if (!createFunction)
    return VK_ERROR_INITIALIZATION_FAILED;
  const VkResult result = createFunction(info, allocator, instance);
  if (result != VK_SUCCESS) {
    log("vkCreateInstance failed: " + std::to_string(result));
    return result;
  }

  uint32_t apiVersion = VK_API_VERSION_1_0;
  const auto enumerateVersion =
      reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
          next(*instance, "vkEnumerateInstanceVersion"));
  if (!enumerateVersion || enumerateVersion(&apiVersion) != VK_SUCCESS)
    apiVersion = info->pApplicationInfo ? info->pApplicationInfo->apiVersion
                                        : VK_API_VERSION_1_0;

  try {
    InstanceData instData{
        .handle = *instance,
        .nextGetInstanceProcAddr = next,
        .funcs = loadInstanceFuncs(next, *instance),
        .apiVersion = apiVersion,
    };
    globalInstanceState->instances.emplace(*instance, std::move(instData));
  } catch (const std::exception &error) {
    log(std::string("instance initialization failed: ") + error.what());
    const auto rollback = reinterpret_cast<PFN_vkDestroyInstance>(
        next(*instance, "vkDestroyInstance"));
    if (rollback)
      rollback(*instance, allocator);
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  log("vulkan instance created: api=" +
      std::to_string(VK_API_VERSION_MAJOR(apiVersion)) + "." +
      std::to_string(VK_API_VERSION_MINOR(apiVersion)) + "." +
      std::to_string(VK_API_VERSION_PATCH(apiVersion)));
  return VK_SUCCESS;
}

void destroyInstance(const VkInstance instance,
                     const VkAllocationCallbacks *allocator) {
  const std::lock_guard lock(stateMutex());
  if (!globalLayerInfo || !globalInstanceState)
    return;
  auto &instances = globalInstanceState->instances;
  const auto found = instances.find(instance);
  PFN_vkDestroyInstance destroy = nullptr;
  if (found != instances.end() && found->second.nextGetInstanceProcAddr) {
    destroy = reinterpret_cast<PFN_vkDestroyInstance>(
        found->second.nextGetInstanceProcAddr(instance, "vkDestroyInstance"));
  } else if (globalLayerInfo->nextGetInstanceProcAddr) {
    destroy = reinterpret_cast<PFN_vkDestroyInstance>(
        globalLayerInfo->nextGetInstanceProcAddr(instance,
                                                 "vkDestroyInstance"));
  }
  std::erase_if(
      globalInstanceState->physicalToInstance,
      [instance](const auto &pair) { return pair.second == instance; });
  if (found != instances.end())
    instances.erase(found);
  if (destroy)
    destroy(instance, allocator);
  if (instances.empty()) {
    inputShutdown();
    globalInstanceState.reset();
    globalLayerInfo.reset();
    log("vulkan instance destroyed");
  } else if (globalLayerInfo && !instances.empty()) {
    globalLayerInfo->nextGetInstanceProcAddr =
        instances.begin()->second.nextGetInstanceProcAddr;
  }
}

VkResult createDevice(const VkPhysicalDevice physical,
                      const VkDeviceCreateInfo *info,
                      const VkAllocationCallbacks *allocator,
                      VkDevice *device) {
  const std::lock_guard lock(stateMutex());
  if (!globalLayerInfo || !globalInstanceState)
    return VK_ERROR_INITIALIZATION_FAILED;

  auto *header = reinterpret_cast<VkLayerDeviceCreateInfo *>(
      const_cast<void *>(info->pNext));
  while (header &&
         (header->sType != VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO ||
          header->function != VK_LAYER_LINK_INFO))
    header = reinterpret_cast<VkLayerDeviceCreateInfo *>(
        const_cast<void *>(header->pNext));
  if (!header || !header->u.pLayerInfo ||
      !header->u.pLayerInfo->pfnNextGetDeviceProcAddr)
    return VK_ERROR_INITIALIZATION_FAILED;
  PFN_vkGetInstanceProcAddr nextInstance =
      header->u.pLayerInfo->pfnNextGetInstanceProcAddr;
  PFN_vkGetDeviceProcAddr nextDevice =
      header->u.pLayerInfo->pfnNextGetDeviceProcAddr;
  header->u.pLayerInfo = header->u.pLayerInfo->pNext;

  PFN_vkSetDeviceLoaderData setLoaderData = nullptr;
  auto *loaderHeader = reinterpret_cast<VkLayerDeviceCreateInfo *>(
      const_cast<void *>(info->pNext));
  while (loaderHeader &&
         (loaderHeader->sType != VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO ||
          loaderHeader->function != VK_LOADER_DATA_CALLBACK))
    loaderHeader = reinterpret_cast<VkLayerDeviceCreateInfo *>(
        const_cast<void *>(loaderHeader->pNext));
  if (loaderHeader)
    setLoaderData = loaderHeader->u.pfnSetDeviceLoaderData;

  const InstanceData *instData = nullptr;
  const auto physFound = globalInstanceState->physicalToInstance.find(physical);
  if (physFound != globalInstanceState->physicalToInstance.end()) {
    const auto instFound =
        globalInstanceState->instances.find(physFound->second);
    if (instFound != globalInstanceState->instances.end())
      instData = &instFound->second;
  }
  if (!instData && nextInstance) {
    for (const auto &[handle, inst] : globalInstanceState->instances) {
      if (inst.nextGetInstanceProcAddr == nextInstance) {
        instData = &inst;
        break;
      }
    }
  }
  if (!instData && !globalInstanceState->instances.empty()) {
    instData = &globalInstanceState->instances.begin()->second;
  }
  if (!instData)
    return VK_ERROR_INITIALIZATION_FAILED;

  auto gpu = std::make_unique<Gpu>();
  gpu->instance = instData->handle;
  gpu->physical = physical;
  gpu->apiVersion = instData->apiVersion;
  gpu->ifn = instData->funcs;
  gpu->ifn.GetDeviceProcAddr = nextDevice;
  gpu->setLoaderData = setLoaderData;
  gpu->ifn.GetPhysicalDeviceMemoryProperties(physical, &gpu->memoryProps);

  VkPhysicalDeviceVulkan12Features supported12{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
  };
  VkPhysicalDeviceFeatures2 supportedFeatures{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
  };
  supportedFeatures.pNext = &supported12;
  if (gpu->ifn.GetPhysicalDeviceFeatures2 &&
      gpu->apiVersion >= VK_API_VERSION_1_2) {
    gpu->ifn.GetPhysicalDeviceFeatures2(physical, &supportedFeatures);
    gpu->shaderFloat16 = supported12.shaderFloat16 == VK_TRUE;
  }
  gpu->extendedFormats =
      supportedFeatures.features.shaderStorageImageExtendedFormats == VK_TRUE;

  VkDeviceCreateInfo newInfo = *info;
  VkPhysicalDeviceVulkan12Features chained12{};
  VkPhysicalDeviceFeatures2 chainedFeatures{};
  VkPhysicalDeviceFeatures chainedEnabled{};
  if (gpu->apiVersion < VK_API_VERSION_1_2) {
    gpu->frameGenSupported = false;
    gpu->unsupportedReason =
        "vulkan 1.2 or newer is required for frame generation";
  } else if (!gpu->ifn.GetPhysicalDeviceFeatures2) {
    gpu->frameGenSupported = false;
    gpu->unsupportedReason =
        "vulkan 1.1 or newer is required for frame generation";
  } else {
    try {
      mutateDeviceFeatures(*gpu, newInfo, chained12, chainedFeatures,
                           chainedEnabled);
      gpu->frameGenSupported = true;
    } catch (const std::exception &error) {
      gpu->frameGenSupported = false;
      gpu->unsupportedReason = error.what();
      newInfo = *info;
    }
  }

  const VkResult result =
      gpu->ifn.CreateDevice(physical, &newInfo, allocator, device);
  if (result != VK_SUCCESS) {
    log("vkCreateDevice failed: " + std::to_string(result));
    return result;
  }

  gpu->device = *device;
  try {
    gpu->dfn = DeviceFuncs{
        .GetDeviceQueue = deviceProc<PFN_vkGetDeviceQueue>(nextDevice, *device,
                                                           "vkGetDeviceQueue"),
        .DeviceWaitIdle = deviceProc<PFN_vkDeviceWaitIdle>(nextDevice, *device,
                                                           "vkDeviceWaitIdle"),
        .CreateCommandPool = deviceProc<PFN_vkCreateCommandPool>(
            nextDevice, *device, "vkCreateCommandPool"),
        .DestroyCommandPool = deviceProc<PFN_vkDestroyCommandPool>(
            nextDevice, *device, "vkDestroyCommandPool"),
        .CreateDescriptorPool = deviceProc<PFN_vkCreateDescriptorPool>(
            nextDevice, *device, "vkCreateDescriptorPool"),
        .DestroyDescriptorPool = deviceProc<PFN_vkDestroyDescriptorPool>(
            nextDevice, *device, "vkDestroyDescriptorPool"),
        .AllocateDescriptorSets = deviceProc<PFN_vkAllocateDescriptorSets>(
            nextDevice, *device, "vkAllocateDescriptorSets"),
        .FreeDescriptorSets = deviceProc<PFN_vkFreeDescriptorSets>(
            nextDevice, *device, "vkFreeDescriptorSets"),
        .UpdateDescriptorSets = deviceProc<PFN_vkUpdateDescriptorSets>(
            nextDevice, *device, "vkUpdateDescriptorSets"),
        .CreateDescriptorSetLayout =
            deviceProc<PFN_vkCreateDescriptorSetLayout>(
                nextDevice, *device, "vkCreateDescriptorSetLayout"),
        .DestroyDescriptorSetLayout =
            deviceProc<PFN_vkDestroyDescriptorSetLayout>(
                nextDevice, *device, "vkDestroyDescriptorSetLayout"),
        .CreateBuffer = deviceProc<PFN_vkCreateBuffer>(nextDevice, *device,
                                                       "vkCreateBuffer"),
        .DestroyBuffer = deviceProc<PFN_vkDestroyBuffer>(nextDevice, *device,
                                                         "vkDestroyBuffer"),
        .GetBufferMemoryRequirements =
            deviceProc<PFN_vkGetBufferMemoryRequirements>(
                nextDevice, *device, "vkGetBufferMemoryRequirements"),
        .AllocateMemory = deviceProc<PFN_vkAllocateMemory>(nextDevice, *device,
                                                           "vkAllocateMemory"),
        .FreeMemory =
            deviceProc<PFN_vkFreeMemory>(nextDevice, *device, "vkFreeMemory"),
        .BindBufferMemory = deviceProc<PFN_vkBindBufferMemory>(
            nextDevice, *device, "vkBindBufferMemory"),
        .MapMemory =
            deviceProc<PFN_vkMapMemory>(nextDevice, *device, "vkMapMemory"),
        .UnmapMemory =
            deviceProc<PFN_vkUnmapMemory>(nextDevice, *device, "vkUnmapMemory"),
        .CreateImage =
            deviceProc<PFN_vkCreateImage>(nextDevice, *device, "vkCreateImage"),
        .DestroyImage = deviceProc<PFN_vkDestroyImage>(nextDevice, *device,
                                                       "vkDestroyImage"),
        .GetImageMemoryRequirements =
            deviceProc<PFN_vkGetImageMemoryRequirements>(
                nextDevice, *device, "vkGetImageMemoryRequirements"),
        .BindImageMemory = deviceProc<PFN_vkBindImageMemory>(
            nextDevice, *device, "vkBindImageMemory"),
        .CreateImageView = deviceProc<PFN_vkCreateImageView>(
            nextDevice, *device, "vkCreateImageView"),
        .DestroyImageView = deviceProc<PFN_vkDestroyImageView>(
            nextDevice, *device, "vkDestroyImageView"),
        .CreateSampler = deviceProc<PFN_vkCreateSampler>(nextDevice, *device,
                                                         "vkCreateSampler"),
        .DestroySampler = deviceProc<PFN_vkDestroySampler>(nextDevice, *device,
                                                           "vkDestroySampler"),
        .CreateSemaphore = deviceProc<PFN_vkCreateSemaphore>(
            nextDevice, *device, "vkCreateSemaphore"),
        .DestroySemaphore = deviceProc<PFN_vkDestroySemaphore>(
            nextDevice, *device, "vkDestroySemaphore"),
        .CreateFence =
            deviceProc<PFN_vkCreateFence>(nextDevice, *device, "vkCreateFence"),
        .DestroyFence = deviceProc<PFN_vkDestroyFence>(nextDevice, *device,
                                                       "vkDestroyFence"),
        .ResetFences =
            deviceProc<PFN_vkResetFences>(nextDevice, *device, "vkResetFences"),
        .WaitForFences = deviceProc<PFN_vkWaitForFences>(nextDevice, *device,
                                                         "vkWaitForFences"),
        .CreateShaderModule = deviceProc<PFN_vkCreateShaderModule>(
            nextDevice, *device, "vkCreateShaderModule"),
        .DestroyShaderModule = deviceProc<PFN_vkDestroyShaderModule>(
            nextDevice, *device, "vkDestroyShaderModule"),
        .CreatePipelineLayout = deviceProc<PFN_vkCreatePipelineLayout>(
            nextDevice, *device, "vkCreatePipelineLayout"),
        .DestroyPipelineLayout = deviceProc<PFN_vkDestroyPipelineLayout>(
            nextDevice, *device, "vkDestroyPipelineLayout"),
        .CreateComputePipelines = deviceProc<PFN_vkCreateComputePipelines>(
            nextDevice, *device, "vkCreateComputePipelines"),
        .DestroyPipeline = deviceProc<PFN_vkDestroyPipeline>(
            nextDevice, *device, "vkDestroyPipeline"),
        .AllocateCommandBuffers = deviceProc<PFN_vkAllocateCommandBuffers>(
            nextDevice, *device, "vkAllocateCommandBuffers"),
        .FreeCommandBuffers = deviceProc<PFN_vkFreeCommandBuffers>(
            nextDevice, *device, "vkFreeCommandBuffers"),
        .BeginCommandBuffer = deviceProc<PFN_vkBeginCommandBuffer>(
            nextDevice, *device, "vkBeginCommandBuffer"),
        .EndCommandBuffer = deviceProc<PFN_vkEndCommandBuffer>(
            nextDevice, *device, "vkEndCommandBuffer"),
        .CmdPipelineBarrier = deviceProc<PFN_vkCmdPipelineBarrier>(
            nextDevice, *device, "vkCmdPipelineBarrier"),
        .CmdClearColorImage = deviceProc<PFN_vkCmdClearColorImage>(
            nextDevice, *device, "vkCmdClearColorImage"),
        .CmdBlitImage = deviceProc<PFN_vkCmdBlitImage>(nextDevice, *device,
                                                       "vkCmdBlitImage"),
        .CmdBindPipeline = deviceProc<PFN_vkCmdBindPipeline>(
            nextDevice, *device, "vkCmdBindPipeline"),
        .CmdBindDescriptorSets = deviceProc<PFN_vkCmdBindDescriptorSets>(
            nextDevice, *device, "vkCmdBindDescriptorSets"),
        .CmdPushConstants = deviceProc<PFN_vkCmdPushConstants>(
            nextDevice, *device, "vkCmdPushConstants"),
        .CmdDispatch =
            deviceProc<PFN_vkCmdDispatch>(nextDevice, *device, "vkCmdDispatch"),
        .CmdBeginRenderPass = deviceProc<PFN_vkCmdBeginRenderPass>(
            nextDevice, *device, "vkCmdBeginRenderPass"),
        .CmdEndRenderPass = deviceProc<PFN_vkCmdEndRenderPass>(
            nextDevice, *device, "vkCmdEndRenderPass"),
        .CreateRenderPass = deviceProc<PFN_vkCreateRenderPass>(
            nextDevice, *device, "vkCreateRenderPass"),
        .DestroyRenderPass = deviceProc<PFN_vkDestroyRenderPass>(
            nextDevice, *device, "vkDestroyRenderPass"),
        .CreateFramebuffer = deviceProc<PFN_vkCreateFramebuffer>(
            nextDevice, *device, "vkCreateFramebuffer"),
        .DestroyFramebuffer = deviceProc<PFN_vkDestroyFramebuffer>(
            nextDevice, *device, "vkDestroyFramebuffer"),
        .QueueSubmit =
            deviceProc<PFN_vkQueueSubmit>(nextDevice, *device, "vkQueueSubmit"),
        .QueueSubmit2 = optionalDeviceProc<PFN_vkQueueSubmit2>(
            nextDevice, *device, "vkQueueSubmit2"),
        .QueueSubmit2KHR = optionalDeviceProc<PFN_vkQueueSubmit2KHR>(
            nextDevice, *device, "vkQueueSubmit2KHR"),
        .QueueWaitIdle = optionalDeviceProc<PFN_vkQueueWaitIdle>(
            nextDevice, *device, "vkQueueWaitIdle"),
        .GetDeviceQueue2 = optionalDeviceProc<PFN_vkGetDeviceQueue2>(
            nextDevice, *device, "vkGetDeviceQueue2"),
        .CreateSwapchainKHR = deviceProc<PFN_vkCreateSwapchainKHR>(
            nextDevice, *device, "vkCreateSwapchainKHR"),
        .DestroySwapchainKHR = deviceProc<PFN_vkDestroySwapchainKHR>(
            nextDevice, *device, "vkDestroySwapchainKHR"),
        .GetSwapchainImagesKHR = deviceProc<PFN_vkGetSwapchainImagesKHR>(
            nextDevice, *device, "vkGetSwapchainImagesKHR"),
        .AcquireNextImageKHR = deviceProc<PFN_vkAcquireNextImageKHR>(
            nextDevice, *device, "vkAcquireNextImageKHR"),
        .AcquireNextImage2KHR = optionalDeviceProc<PFN_vkAcquireNextImage2KHR>(
            nextDevice, *device, "vkAcquireNextImage2KHR"),
        .QueuePresentKHR = deviceProc<PFN_vkQueuePresentKHR>(
            nextDevice, *device, "vkQueuePresentKHR"),
    };
  } catch (const std::exception &error) {
    log(std::string("device initialization failed: ") + error.what());
    return VK_ERROR_INITIALIZATION_FAILED;
  }

  gpu->ifn.GetDeviceProcAddr = nextDevice;
  gpu->createdQueues.reserve(info->queueCreateInfoCount);
  for (uint32_t index = 0; index < info->queueCreateInfoCount; ++index)
    gpu->createdQueues.emplace_back(
        info->pQueueCreateInfos[index].queueFamilyIndex,
        info->pQueueCreateInfos[index].queueCount);
  Gpu *const gpuPtr = gpu.get();
  globalInstanceState->devices.emplace(*device, std::move(gpu));
  registerDeviceHandle(*device, gpuPtr);
  for (const auto &[family, count] : gpuPtr->createdQueues) {
    for (uint32_t index = 0; index < count; ++index) {
      VkQueue q{VK_NULL_HANDLE};
      gpuPtr->dfn.GetDeviceQueue(*device, family, index, &q);
      registerQueueHandle(q, gpuPtr);
    }
  }
  log("vulkan device created");
  return VK_SUCCESS;
}

void destroyDevice(const VkDevice device,
                   const VkAllocationCallbacks *allocator) {
  const std::lock_guard lock(stateMutex());
  if (!globalInstanceState)
    return;
  const auto found = globalInstanceState->devices.find(device);
  if (found == globalInstanceState->devices.end())
    return;
  Gpu &gpu = *found->second;

  std::vector<VkSwapchainKHR> owned;
  for (auto &[handle, state] : swapchainStates())
    if (state.device == device)
      owned.push_back(handle);
  for (const VkSwapchainKHR handle : owned)
    teardownSwapchain(handle);

  {
    const std::lock_guard queueLock(gpu.queueMutex);
    gpu.dfn.DeviceWaitIdle(device);
  }

  if (globalInstanceState->overlayDevice == device)
    overlayShutdown();

  if (globalInstanceState->pipelineDevice == device) {
    globalInstanceState->pipelines.reset();
    globalInstanceState->afmfPipelines.reset();
    globalInstanceState->pipelineDevice = VK_NULL_HANDLE;
    globalInstanceState->pipelineRevision = 0;
  }

  PFN_vkDestroyDevice destroy = nullptr;
  if (gpu.ifn.GetDeviceProcAddr)
    destroy = reinterpret_cast<PFN_vkDestroyDevice>(
        gpu.ifn.GetDeviceProcAddr(device, "vkDestroyDevice"));
  unregisterDeviceHandles(device, &gpu);
  globalInstanceState->devices.erase(found);
  if (!destroy) {
    log("vkDestroyDevice is unavailable; the device was not destroyed");
    return;
  }
  destroy(device, allocator);
  log("vulkan device destroyed");
}

namespace {
PFN_vkVoidFunction getProcAddr(const std::string &name) {
  if (!globalLayerInfo)
    return nullptr;
  const auto found = globalLayerInfo->map.find(name);
  if (found == globalLayerInfo->map.end())
    return nullptr;
  return found->second;
}
} // namespace

PFN_vkVoidFunction VKAPI_CALL globalGetProcAddr(VkInstance instance,
                                                const char *name) {
  if (!name)
    return nullptr;
  initializeLayer();
  if (const PFN_vkVoidFunction function = getProcAddr(name))
    return function;
  if (instance != VK_NULL_HANDLE) {
    const std::lock_guard lock(stateMutex());
    if (globalInstanceState) {
      const auto found = globalInstanceState->instances.find(instance);
      if (found != globalInstanceState->instances.end() &&
          found->second.nextGetInstanceProcAddr)
        return found->second.nextGetInstanceProcAddr(instance, name);
    }
  }
  if (!globalLayerInfo || !globalLayerInfo->nextGetInstanceProcAddr)
    return nullptr;
  return globalLayerInfo->nextGetInstanceProcAddr(instance, name);
}

PFN_vkVoidFunction VKAPI_CALL globalGetDeviceProcAddr(VkDevice device,
                                                      const char *name) {
  if (!name)
    return nullptr;
  if (!globalLayerInfo)
    return nullptr;
  Gpu *gpu = findGpuByDevice(device);
  if (const PFN_vkVoidFunction function = getProcAddr(name)) {
    if (gpu) {
      const std::string key(name);
      if (key == "vkQueueSubmit2" && !gpu->dfn.QueueSubmit2)
        return nullptr;
      if (key == "vkQueueSubmit2KHR" && !gpu->dfn.QueueSubmit2KHR)
        return nullptr;
      if (key == "vkQueueWaitIdle" && !gpu->dfn.QueueWaitIdle)
        return nullptr;
      if (key == "vkGetDeviceQueue2" && !gpu->dfn.GetDeviceQueue2)
        return nullptr;
      if (key == "vkAcquireNextImage2KHR" && !gpu->dfn.AcquireNextImage2KHR)
        return nullptr;
    }
    return function;
  }
  if (!gpu || !gpu->ifn.GetDeviceProcAddr)
    return nullptr;
  return gpu->ifn.GetDeviceProcAddr(device, name);
}

} // namespace unifg

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface *negotiate) {
  if (!negotiate || negotiate->loaderLayerInterfaceVersion < 2)
    return VK_ERROR_INCOMPATIBLE_DRIVER;
  unifg::initializeLayer();
  negotiate->loaderLayerInterfaceVersion = 2;
  negotiate->pfnGetInstanceProcAddr = unifg::globalGetProcAddr;
  negotiate->pfnGetDeviceProcAddr = unifg::globalGetDeviceProcAddr;
  negotiate->pfnGetPhysicalDeviceProcAddr = nullptr;
  return VK_SUCCESS;
}

extern "C" VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vkGetInstanceProcAddr(VkInstance instance, const char *name) {
  return unifg::globalGetProcAddr(instance, name);
}

extern "C" VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vkGetDeviceProcAddr(VkDevice device, const char *name) {
  return unifg::globalGetDeviceProcAddr(device, name);
}

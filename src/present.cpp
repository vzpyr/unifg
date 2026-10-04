#include "unifg.hpp"

#include <array>
#include <chrono>
#include <span>
#include <string>
#include <thread>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace unifg {
namespace {
constexpr uint64_t fenceTimeoutNs = 250'000'000;
constexpr uint64_t acquireTimeoutNs = 50'000'000;

void waitTarget(const std::chrono::steady_clock::time_point target) {
  auto current = std::chrono::steady_clock::now();
  if (current >= target)
    return;
  const auto diff = target - current;
  if (diff > std::chrono::milliseconds(2)) {
    std::this_thread::sleep_for(diff - std::chrono::milliseconds(1));
  }
  while (std::chrono::steady_clock::now() < target) {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
  }
}

[[nodiscard]] Gpu *findGpu(const VkDevice device) {
  InstanceState *instance = instanceState();
  if (!instance)
    return nullptr;
  const auto found = instance->devices.find(device);
  return found == instance->devices.end() ? nullptr : found->second.get();
}

[[nodiscard]] bool presentSucceeded(const VkResult result) {
  return result == VK_SUCCESS || result == VK_SUBOPTIMAL_KHR;
}

[[nodiscard]] VkResult applyRecreation(const VkResult result) {
  if (!recreationRequested().exchange(false))
    return result;
  log("applying configuration: requesting swapchain recreation");
  if (result == VK_SUCCESS || result == VK_SUBOPTIMAL_KHR)
    return VK_ERROR_OUT_OF_DATE_KHR;
  return result;
}

[[nodiscard]] VkResult
presentOverlayOnly(Gpu &gpu, SwapchainState &state, const VkQueue queue,
                   const uint32_t imageIndex, const void *nextChain,
                   const std::span<const VkSemaphore> waits,
                   const uint64_t sequence) {
  const size_t ring = sequence % state.realReady.size();
  CommandBuffer &commandBuffer = state.overlayCommands.at(ring);
  const VkSemaphore ready = state.realReady.at(ring);
  commandBuffer.begin(gpu);
  overlayRecord(gpu, state, commandBuffer.handle(), imageIndex);
  commandBuffer.end(gpu);
  commandBuffer.submit(gpu, waits, VK_NULL_HANDLE, 0, std::array{ready},
                       VK_NULL_HANDLE, 0);
  const VkPresentInfoKHR presentInfo{
      .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
      .pNext = nextChain,
      .waitSemaphoreCount = 1,
      .pWaitSemaphores = &ready,
      .swapchainCount = 1,
      .pSwapchains = &state.handle,
      .pImageIndices = &imageIndex,
  };
  const VkResult result = gpu.dfn.QueuePresentKHR(queue, &presentInfo);
  if (!presentSucceeded(result) && result != VK_ERROR_OUT_OF_DATE_KHR)
    throw VkFailure(result, "vkQueuePresentKHR()");
  realPresentCount().fetch_add(1, std::memory_order_relaxed);
  return result;
}
} // namespace

VkResult presentFrames(const VkQueue queue, const VkPresentInfoKHR *info) {
  const std::lock_guard lock(stateMutex());
  InstanceState *instance = instanceState();
  if (!instance)
    return VK_ERROR_INITIALIZATION_FAILED;

  if (info->swapchainCount > 1) {
    for (uint32_t index = 0; index < info->swapchainCount; ++index)
      if (info->pResults)
        info->pResults[index] = VK_ERROR_UNKNOWN;
    log("multi-swapchain presents are not supported; present "
        "rejected");
    return VK_ERROR_UNKNOWN;
  }
  if (info->swapchainCount == 0)
    return VK_ERROR_INITIALIZATION_FAILED;

  SwapchainState *state = findSwapchain(info->pSwapchains[0]);
  if (!state) {
    log("present references an unknown swapchain");
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  Gpu *gpu = findGpu(state->device);
  if (!gpu)
    return VK_ERROR_INITIALIZATION_FAILED;

  try {
    const std::span<const VkSemaphore> waits(info->pWaitSemaphores,
                                             info->waitSemaphoreCount);
    const uint32_t imageIndex = info->pImageIndices[0];
    const uint64_t sequence = state->sequence++;

    if (!state->initialized)
      initializeSwapchainState(*gpu, *state, queue);
    if (state->realReady.empty() || state->overlayCommands.empty()) {
      const VkPresentInfoKHR fallback{
          .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
          .pNext = info->pNext,
          .waitSemaphoreCount = info->waitSemaphoreCount,
          .pWaitSemaphores = info->pWaitSemaphores,
          .swapchainCount = 1,
          .pSwapchains = &state->handle,
          .pImageIndices = &info->pImageIndices[0],
      };
      VkResult fallbackResult = gpu->dfn.QueuePresentKHR(queue, &fallback);
      if (!presentSucceeded(fallbackResult) &&
          fallbackResult != VK_ERROR_OUT_OF_DATE_KHR)
        throw VkFailure(fallbackResult, "vkQueuePresentKHR()");
      fallbackResult = applyRecreation(fallbackResult);
      if (info->pResults)
        info->pResults[0] = fallbackResult;
      return fallbackResult;
    }
    const auto surface = instance->surfaces.find(state->surface);
    if (surface != instance->surfaces.end())
      inputSetWindow(surface->second, state->extent);
    overlayBuildUi(*gpu, *state);

    static auto previousPresentStart = std::chrono::steady_clock::now();
    static uint64_t smoothedFrameDurationNs = 16'666'666;
    const auto presentStart = std::chrono::steady_clock::now();
    const auto elapsedSinceLast = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            presentStart - previousPresentStart)
            .count());
    previousPresentStart = presentStart;
    if (elapsedSinceLast >= 4'000'000 && elapsedSinceLast <= 100'000'000) {
      smoothedFrameDurationNs =
          (smoothedFrameDurationNs * 4 + elapsedSinceLast) / 5;
    }
    const double gameFps = 1.0e9 / static_cast<double>(smoothedFrameDurationNs);
    const bool minFpsSatisfied =
        config().minFps <= 0.0F ||
        gameFps >= static_cast<double>(config().minFps);

    bool frameGenerationActive =
        state->provisioned && state->context && config().frameGeneration &&
        status().kind != StatusKind::Error && minFpsSatisfied;
    SwapContext *context = state->context.get();
    if (frameGenerationActive && context->renderFenceInFlight) {
      if (context->renderFence.wait(*gpu, fenceTimeoutNs)) {
        context->renderFence.reset(*gpu);
        context->renderFenceInFlight = false;
      } else {
        log("render fence timed out; frame generation skipped "
            "for this frame");
        frameGenerationActive = false;
      }
    }

    VkResult finalResult = VK_SUCCESS;
    if (!frameGenerationActive) {
      finalResult = presentOverlayOnly(*gpu, *state, queue, imageIndex,
                                       info->pNext, waits, sequence);
    } else {
      const VkImage swapchainImage = state->images.at(imageIndex);
      const bool warmup = !context->historyPrimed;
      const uint64_t timelineValue = context->timelineIndex;
      const size_t generatedFrames = context->generatedCount;
      const auto realOverlay =
          [&, targetIndex = imageIndex](VkCommandBuffer commandBuffer) {
            overlayRecord(*gpu, *state, commandBuffer, targetIndex);
          };

      context->submitSource(
          swapchainImage, waits,
          state->realReady.at(sequence % state->realReady.size()),
          timelineValue, realOverlay);

      if (warmup) {
        context->scheduleFrameHistory();
        context->historyPrimed = true;
      } else {
        context->scheduleFrames();
      }
      if (status().kind != StatusKind::On)
        setStatus(StatusKind::On);

      const auto roundStart = std::chrono::steady_clock::now();
      const size_t totalPresents = 1U + generatedFrames;
      const uint64_t sliceNs = smoothedFrameDurationNs / totalPresents;

      size_t submittedGenerated = 0;
      bool outOfDate = false;
      if (!warmup) {
        for (size_t index = 0; index < generatedFrames; ++index) {
          const VkSemaphore acquire = state->acquireSemaphores.at(index);
          uint32_t generatedIndex{0};
          const VkResult acquireResult = gpu->dfn.AcquireNextImageKHR(
              state->device, state->handle, acquireTimeoutNs, acquire,
              VK_NULL_HANDLE, &generatedIndex);
          if (acquireResult == VK_TIMEOUT || acquireResult == VK_NOT_READY) {
            log("generated image acquisition timed out; "
                "remaining generated frames skipped");
            break;
          }
          if (acquireResult == VK_ERROR_OUT_OF_DATE_KHR) {
            outOfDate = true;
            break;
          }
          if (acquireResult != VK_SUCCESS && acquireResult != VK_SUBOPTIMAL_KHR)
            throw VkFailure(acquireResult, "vkAcquireNextImageKHR()");

          const size_t ring = (sequence + 1U + index) % state->postCopy.size();
          const auto &[present, own] = state->postCopy.at(ring);
          const VkSemaphore previous =
              index > 0 ? state->postCopy
                              .at((sequence + index) % state->postCopy.size())
                              .second
                        : VK_NULL_HANDLE;
          const auto generatedOverlay = [&](VkCommandBuffer commandBuffer) {
            overlayRecord(*gpu, *state, commandBuffer, generatedIndex);
          };
          context->submitGenerated(
              index, state->images.at(generatedIndex), generatedIndex, acquire,
              present, own, previous, timelineValue + 1U + index,
              index + 1U == generatedFrames, generatedOverlay);

          const VkPresentInfoKHR generatedPresent{
              .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
              .pNext = nullptr,
              .waitSemaphoreCount = 1,
              .pWaitSemaphores = &present,
              .swapchainCount = 1,
              .pSwapchains = &state->handle,
              .pImageIndices = &generatedIndex,
          };
          const VkResult generatedResult =
              gpu->dfn.QueuePresentKHR(queue, &generatedPresent);
          if (generatedResult == VK_ERROR_OUT_OF_DATE_KHR) {
            outOfDate = true;
            submittedGenerated++;
            break;
          }
          if (!presentSucceeded(generatedResult))
            throw VkFailure(generatedResult, "vkQueuePresentKHR()");
          submittedGenerated++;

          const auto targetTime =
              roundStart + std::chrono::nanoseconds(sliceNs * (index + 1U));
          waitTarget(targetTime);
        }
      }

      std::array<VkSemaphore, 2> realWaits{};
      uint32_t realWaitCount{1};
      realWaits.at(0) = state->realReady.at(sequence % state->realReady.size());
      if (submittedGenerated > 0) {
        const size_t ring =
            (sequence + submittedGenerated) % state->postCopy.size();
        realWaits.at(1) = state->postCopy.at(ring).second;
        realWaitCount = 2;
      }
      const VkPresentInfoKHR realPresent{
          .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
          .pNext = info->pNext,
          .waitSemaphoreCount = realWaitCount,
          .pWaitSemaphores = realWaits.data(),
          .swapchainCount = 1,
          .pSwapchains = &state->handle,
          .pImageIndices = &imageIndex,
      };
      finalResult = gpu->dfn.QueuePresentKHR(queue, &realPresent);
      if (!presentSucceeded(finalResult) &&
          finalResult != VK_ERROR_OUT_OF_DATE_KHR)
        throw VkFailure(finalResult, "vkQueuePresentKHR()");

      context->endRound(warmup ? 1U : 1U + generatedFrames);
      realPresentCount().fetch_add(1, std::memory_order_relaxed);
      generatedPresentCount().fetch_add(submittedGenerated,
                                        std::memory_order_relaxed);
      if (outOfDate && finalResult != VK_ERROR_OUT_OF_DATE_KHR)
        finalResult = VK_ERROR_OUT_OF_DATE_KHR;
    }

    finalResult = applyRecreation(finalResult);
    if (info->pResults)
      info->pResults[0] = finalResult;
    return finalResult;
  } catch (const std::exception &error) {
    fatal(std::string("presentation failed: ") + error.what());
  }
}

} // namespace unifg

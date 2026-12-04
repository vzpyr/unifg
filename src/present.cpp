#include "unifg.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <span>
#include <string>

namespace unifg {
namespace {
constexpr uint64_t fenceTimeoutNs = 250'000'000;
constexpr uint64_t acquireTimeoutNs = 50'000'000;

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

[[nodiscard]] std::shared_ptr<AppPresentChain>
cloneAppPresentChain(const void *next) {
  if (!next)
    return nullptr;
  auto chain = std::make_shared<AppPresentChain>();
  for (const VkBaseInStructure *node =
           static_cast<const VkBaseInStructure *>(next);
       node; node = node->pNext) {
    switch (node->sType) {
    case VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_EXT: {
      const auto *fences =
          reinterpret_cast<const VkSwapchainPresentFenceInfoEXT *>(node);
      chain->fences.assign(fences->pFences,
                           fences->pFences + fences->swapchainCount);
      break;
    }
    case VK_STRUCTURE_TYPE_PRESENT_ID_KHR: {
      const auto *ids = reinterpret_cast<const VkPresentIdKHR *>(node);
      chain->presentIds.assign(ids->pPresentIds,
                               ids->pPresentIds + ids->swapchainCount);
      break;
    }
#ifdef VK_STRUCTURE_TYPE_PRESENT_ID2_KHR
    case VK_STRUCTURE_TYPE_PRESENT_ID2_KHR: {
      const auto *ids = reinterpret_cast<const VkPresentId2KHR *>(node);
      chain->presentIds2.assign(ids->pPresentIds,
                                ids->pPresentIds + ids->swapchainCount);
      break;
    }
#endif
    default:
      break;
    }
  }
  if (chain->fences.empty() && chain->presentIds.empty() &&
      chain->presentIds2.empty())
    return nullptr;
  chain->fenceInfo.swapchainCount =
      static_cast<uint32_t>(chain->fences.size());
  chain->fenceInfo.pFences = chain->fences.data();
  chain->presentId.swapchainCount =
      static_cast<uint32_t>(chain->presentIds.size());
  chain->presentId.pPresentIds = chain->presentIds.data();
#ifdef VK_STRUCTURE_TYPE_PRESENT_ID2_KHR
  chain->presentId2.swapchainCount =
      static_cast<uint32_t>(chain->presentIds2.size());
  chain->presentId2.pPresentIds = chain->presentIds2.data();
#endif
  return chain;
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
  VkResult result = VK_SUCCESS;
  {
    const std::lock_guard qLock(gpu.queueMutex);
    result = gpu.dfn.QueuePresentKHR(queue, &presentInfo);
  }
  if (!presentSucceeded(result) && result != VK_ERROR_OUT_OF_DATE_KHR)
    throw VkFailure(result, "vkQueuePresentKHR()");
  realPresentCount().fetch_add(1, std::memory_order_relaxed);
  return result;
}

void recordBlitPass(Gpu &gpu, SwapchainState &state,
                    const CommandBuffer &commandBuffer, const VkImage srcImage,
                    const uint32_t realIndex) {
  const VkImage dstImage = state.images.at(realIndex);
  const std::array preBarriers{
      barrier(srcImage,
              VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
              VK_ACCESS_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
              VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
      barrier(dstImage, VK_ACCESS_NONE, VK_ACCESS_TRANSFER_WRITE_BIT,
              VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
  };
  const std::array postBarriers{
      barrier(srcImage, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT,
              VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
              VK_IMAGE_LAYOUT_PRESENT_SRC_KHR),
      barrier(dstImage, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT,
              VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
              VK_IMAGE_LAYOUT_PRESENT_SRC_KHR),
  };
  commandBuffer.begin(gpu);
  commandBuffer.blit(gpu, preBarriers, srcImage, dstImage, state.extent,
                     postBarriers);
  if (overlayActive())
    overlayRecord(gpu, state, commandBuffer.handle(), realIndex);
  commandBuffer.end(gpu);
}

void presenterLoop(Gpu &gpu, SwapchainState &state) {
  PresenterState &pres = *state.presenter;
  const VkSemaphore syncSem =
      state.context ? state.context->syncSemaphoreHandle() : VK_NULL_HANDLE;

  auto lastOutputPresent = std::chrono::steady_clock::now();
  const auto noteOutputPresent = [&](const char *kind) {
    const auto now = std::chrono::steady_clock::now();
    const double gapMs =
        std::chrono::duration<double, std::milli>(now - lastOutputPresent)
            .count();
    lastOutputPresent = now;
    if (gapMs > 20.0)
      log(std::string("output hitch: gap=") + std::to_string(gapMs) +
          "ms kind=" + kind);
  };

  const auto retireAcquireSemaphores = [&](const size_t slot) {
    const VkSemaphoreCreateInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    const auto retire = [&](VkSemaphore &semaphore) {
      if (semaphore == VK_NULL_HANDLE)
        return;
      state.retiredSemaphores.push_back(semaphore);
      VkSemaphore fresh = VK_NULL_HANDLE;
      if (gpu.dfn.CreateSemaphore(gpu.device, &info, VK_NULL_HANDLE, &fresh) ==
          VK_SUCCESS)
        semaphore = fresh;
    };
    for (VkSemaphore &semaphore : state.presenterGenAcqSemaphores.at(slot))
      retire(semaphore);
    retire(state.presenterRealAcqSemaphores.at(slot));
  };

  const auto acquireReal = [&](const VkSemaphore acqSem, uint32_t &realIdx) {
    while (true) {
      {
        std::lock_guard lock(pres.mutex);
        if (pres.stop)
          return false;
      }
      if (pres.outOfDate.load(std::memory_order_relaxed))
        return false;
      const VkResult res = gpu.dfn.AcquireNextImageKHR(
          state.device, state.handle, acquireTimeoutNs, acqSem, VK_NULL_HANDLE,
          &realIdx);
      if (res == VK_SUCCESS || res == VK_SUBOPTIMAL_KHR)
        return true;
      if (res == VK_TIMEOUT || res == VK_NOT_READY)
        continue;
      if (res == VK_ERROR_OUT_OF_DATE_KHR) {
        pres.outOfDate.store(true, std::memory_order_relaxed);
        return false;
      }
      log("presenter vkAcquireNextImageKHR failed: " + std::to_string(res));
      pres.outOfDate.store(true, std::memory_order_relaxed);
      return false;
    }
  };

  const auto presentReal = [&](const VkSemaphore waitSem,
                               const uint32_t realIdx,
                               const void *appChain) {
    const VkPresentInfoKHR pInfo{
        .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
        .pNext = appChain,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = &waitSem,
        .swapchainCount = 1,
        .pSwapchains = &state.handle,
        .pImageIndices = &realIdx,
    };
    VkResult res = VK_SUCCESS;
    {
      const std::lock_guard qLock(gpu.queueMutex);
      res = gpu.dfn.QueuePresentKHR(gpu.queue, &pInfo);
    }
    if (res == VK_ERROR_OUT_OF_DATE_KHR) {
      pres.outOfDate.store(true, std::memory_order_relaxed);
      return false;
    }
    if (!presentSucceeded(res)) {
      log("presenter vkQueuePresentKHR failed: " + std::to_string(res));
      pres.outOfDate.store(true, std::memory_order_relaxed);
      return false;
    }
    return true;
  };

  // Retires app present fences for frames whose real present will never
  // happen (presenter error, swapchain teardown); apps wait on them with an
  // infinite timeout after a successful present result, so dropping them
  // silently would hang the game.
  const auto signalAppFences = [&](const AppPresentChain &chain) {
    if (chain.fences.empty())
      return;
    const VkSubmitInfo submitInfo{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
    };
    const std::lock_guard qLock(gpu.queueMutex);
    for (const VkFence fence : chain.fences) {
      gpu.dfn.ResetFences(gpu.device, 1, &fence);
      gpu.dfn.QueueSubmit(gpu.queue, 1, &submitInfo, fence);
    }
  };

  while (true) {
    PendingPresentFrame frame{};
    {
      std::unique_lock lock(pres.mutex);
      pres.queueCv.wait(lock, [&] { return pres.stop || !pres.queue.empty(); });
      if (pres.stop) {
        std::deque<PendingPresentFrame> dropped;
        dropped.swap(pres.queue);
        lock.unlock();
        for (const PendingPresentFrame &pending : dropped)
          if (pending.appChain)
            signalAppFences(*pending.appChain);
        break;
      }
      frame = pres.queue.front();
      pres.queue.pop_front();
      pres.queueCv.notify_all();
    }

    const void *appChain = frame.appChain ? frame.appChain->chain() : nullptr;
    bool realPresented = false;
    const uint32_t vIdx = frame.virtualIndex;
    if (!pres.outOfDate.load(std::memory_order_relaxed)) {
      try {
        overlayBuildUi(gpu, state);
        const uint64_t totalSlices = 1U + frame.generatedCount;
        const uint64_t sliceNs = frame.gameFrameNs / totalSlices;
        const auto frameStart = std::chrono::steady_clock::now();

        if (!frame.warmup && frame.generatedCount > 0) {
          for (size_t i = 0; i < frame.generatedCount; ++i) {
            uint32_t realIdx{0};
            const VkSemaphore acqSem =
                state.presenterGenAcqSemaphores.at(vIdx).at(i);
            const VkSemaphore presSem =
                state.presenterGenPresSemaphores.at(vIdx).at(i);
            if (!acquireReal(acqSem, realIdx))
              break;
            CommandBuffer &cmd = state.presenterGenCommands.at(vIdx).at(i);
            recordBlitPass(gpu, state, cmd,
                           state.stagingGenImages.at(vIdx).at(i).handle(),
                           realIdx);
            const VkSemaphore tlWait =
                (frame.genDoneTimeline > 0 && syncSem != VK_NULL_HANDLE)
                    ? syncSem
                    : VK_NULL_HANDLE;
            cmd.submit(gpu, std::array{acqSem}, tlWait, frame.genDoneTimeline,
                       std::array{presSem}, VK_NULL_HANDLE, 0);
            if (!presentReal(presSem, realIdx, nullptr))
              break;
            noteOutputPresent("gen");
            generatedPresentCount().fetch_add(1, std::memory_order_relaxed);

            const auto targetTime =
                frameStart + std::chrono::nanoseconds(sliceNs * (i + 1U));
            std::unique_lock lock(pres.mutex);
            pres.queueCv.wait_until(lock, targetTime, [&] {
              return pres.stop || !pres.queue.empty();
            });
            if (pres.stop)
              break;
            const double overMs =
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - targetTime)
                    .count();
            if (overMs > 4.0)
              log("slice overshoot: " + std::to_string(overMs) + "ms (gen " +
                  std::to_string(i) + ")");
          }
        }

        if (!pres.outOfDate.load(std::memory_order_relaxed)) {
          bool stopped{false};
          {
            std::lock_guard lock(pres.mutex);
            stopped = pres.stop;
          }
          uint32_t realIdx{0};
          const VkSemaphore acqSem = state.presenterRealAcqSemaphores.at(vIdx);
          const VkSemaphore presSem =
              state.presenterRealPresSemaphores.at(vIdx);
          if (!stopped && acquireReal(acqSem, realIdx)) {
            CommandBuffer &cmd = state.presenterRealCommands.at(vIdx);
            recordBlitPass(gpu, state, cmd,
                           state.virtualImages.at(vIdx).handle(), realIdx);
            std::vector<VkSemaphore> waits{acqSem};
            VkSemaphore tlWait = VK_NULL_HANDLE;
            uint64_t tlValue = 0;
            if (frame.sourceTimeline > 0 && syncSem != VK_NULL_HANDLE) {
              tlWait = syncSem;
              tlValue = frame.sourceTimeline;
            } else if (frame.hasAppDoneSemaphore) {
              waits.push_back(state.virtualAppDoneSemaphores.at(vIdx));
            }
            {
              std::lock_guard lock(pres.mutex);
              state.virtualFenceInFlight.at(vIdx) = true;
            }
            cmd.submit(gpu, waits, tlWait, tlValue, std::array{presSem},
                       VK_NULL_HANDLE, 0,
                       state.virtualFences.at(vIdx).handle());
            if (presentReal(presSem, realIdx, appChain)) {
              realPresented = true;
              noteOutputPresent("real");
              realPresentCount().fetch_add(1, std::memory_order_relaxed);
            }
          }
        }
      } catch (const std::exception &error) {
        log(std::string("presenter error: ") + error.what());
        retireAcquireSemaphores(vIdx);
        pres.outOfDate.store(true, std::memory_order_relaxed);
      }
    }

    if (!realPresented && frame.appChain)
      signalAppFences(*frame.appChain);

    {
      std::lock_guard lock(pres.mutex);
      state.virtualBusy.at(vIdx) = false;
      pres.virtualCv.notify_all();
    }
  }
}

[[nodiscard]] VkResult
presentVirtualized(Gpu &gpu, SwapchainState &state,
                   const std::span<const VkSemaphore> waits,
                   const uint32_t imageIndex, const uint64_t sequence,
                   std::shared_ptr<AppPresentChain> appChain) {
  if (!state.presenter)
    startPresenter(gpu, state);
  if (state.presenter->outOfDate.load(std::memory_order_relaxed))
    return applyRecreation(VK_ERROR_OUT_OF_DATE_KHR);

  const auto presentStart = std::chrono::steady_clock::now();
  if (state.prevPresentArrival.time_since_epoch().count() != 0) {
    const auto elapsed = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            presentStart - state.prevPresentArrival)
            .count());
    if (elapsed > 30'000'000U && elapsed < 500'000'000U)
      log("game hitch: presentGap=" +
          std::to_string(static_cast<double>(elapsed) / 1'000'000.0) + "ms");
    if (elapsed >= 2'000'000 && elapsed <= 100'000'000) {
      state.smoothedGameFrameNs =
          (state.smoothedGameFrameNs * 3U + elapsed) / 4U;
    }
  }
  state.prevPresentArrival = presentStart;

  const double gameFps = 1.0e9 / static_cast<double>(state.smoothedGameFrameNs);
  const bool minFpsSatisfied = config().minFps <= 0.0F ||
                               gameFps >= static_cast<double>(config().minFps);

  bool frameGenerationActive =
      state.provisioned && state.context && config().frameGeneration &&
      status().kind != StatusKind::Error && minFpsSatisfied;
  SwapContext *context = state.context.get();
  if (frameGenerationActive) {
    const size_t waitSlot = context->currentSlot();
    if (context->renderFenceInFlight[waitSlot]) {
      if (context->renderFences[waitSlot].wait(gpu, fenceTimeoutNs)) {
        context->renderFences[waitSlot].reset(gpu);
        context->renderFenceInFlight[waitSlot] = false;
      } else {
        log("render fence timed out; frame generation skipped for this frame");
        frameGenerationActive = false;
      }
    }
  }

  {
    std::unique_lock pLock(state.presenter->mutex);
    state.presenter->queueCv.wait(pLock, [&] {
      return state.presenter->stop || state.presenter->queue.size() < 2;
    });
    if (state.presenter->stop)
      return applyRecreation(VK_ERROR_OUT_OF_DATE_KHR);
  }

  PendingPresentFrame pending{
      .virtualIndex = imageIndex,
      .sequence = sequence,
      .gameFrameNs = state.smoothedGameFrameNs,
      .appChain = std::move(appChain),
  };

  if (frameGenerationActive) {
    const bool warmup = !context->historyPrimed;
    const uint64_t timelineValue = context->timelineIndex;
    const size_t generatedFrames = context->generatedCount;
    const size_t slot = context->currentSlot();
    const VkImage virtualImg = state.virtualImages.at(imageIndex).handle();

    context->submitSource(virtualImg, waits, VK_NULL_HANDLE, timelineValue,
                          nullptr);
    if (warmup) {
      context->scheduleFrameHistory();
      context->historyPrimed = true;
    } else {
      context->scheduleFrames();
      for (size_t i = 0; i < generatedFrames; ++i) {
        context->submitGenerated(
            i, state.stagingGenImages.at(imageIndex).at(i).handle(), 0,
            VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE,
            timelineValue + 1U + i, i + 1U == generatedFrames, nullptr);
      }
    }
    if (status().kind != StatusKind::On)
      setStatus(StatusKind::On);

    if (warmup) {
      context->endRound(2U, timelineValue + 1U);
      pending.sourceTimeline = timelineValue;
      pending.genDoneTimeline = 0;
      pending.generatedCount = 0;
      pending.warmup = true;
    } else {
      context->endRound(2U + generatedFrames,
                        timelineValue + 1U + generatedFrames);
      pending.sourceTimeline = timelineValue;
      pending.genDoneTimeline = timelineValue + 1U + generatedFrames;
      pending.generatedCount = generatedFrames;
      pending.warmup = false;
    }
    context->setActiveSlot((slot + 1U) % SwapContext::inFlightSlots);
  } else {
    pending.warmup = true;
    if (!waits.empty()) {
      std::vector<VkPipelineStageFlags> waitStages(
          waits.size(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
      const VkSemaphore doneSem = state.virtualAppDoneSemaphores.at(imageIndex);
      const VkSubmitInfo submitInfo{
          .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
          .waitSemaphoreCount = static_cast<uint32_t>(waits.size()),
          .pWaitSemaphores = waits.data(),
          .pWaitDstStageMask = waitStages.data(),
          .signalSemaphoreCount = 1,
          .pSignalSemaphores = &doneSem,
      };
      const std::lock_guard qLock(gpu.queueMutex);
      const VkResult subRes =
          gpu.dfn.QueueSubmit(gpu.queue, 1, &submitInfo, VK_NULL_HANDLE);
      if (subRes != VK_SUCCESS)
        throw VkFailure(subRes, "vkQueueSubmit()");
      pending.hasAppDoneSemaphore = true;
    }
  }

  {
    std::lock_guard pLock(state.presenter->mutex);
    state.virtualBusy.at(imageIndex) = true;
    state.presenter->queue.push_back(pending);
  }
  state.presenter->queueCv.notify_one();

  VkResult finalResult =
      state.presenter->outOfDate.load(std::memory_order_relaxed)
          ? VK_ERROR_OUT_OF_DATE_KHR
          : VK_SUCCESS;
  return applyRecreation(finalResult);
}
} // namespace

void startPresenter(Gpu &gpu, SwapchainState &state) {
  if (!state.virtualized || state.presenter)
    return;
  state.presenter = std::make_unique<PresenterState>();
  state.presenter->thread =
      std::thread([&gpu, &state] { presenterLoop(gpu, state); });
}

void stopPresenter(SwapchainState &state) {
  if (!state.presenter)
    return;
  {
    std::lock_guard lock(state.presenter->mutex);
    state.presenter->stop = true;
  }
  state.presenter->queueCv.notify_all();
  state.presenter->virtualCv.notify_all();
  if (state.presenter->thread.joinable())
    state.presenter->thread.join();
  state.presenter.reset();
}

VkResult presentFrames(const VkQueue queue, const VkPresentInfoKHR *info) {
  const std::lock_guard lock(stateMutex());
  InstanceState *instance = instanceState();
  if (!instance)
    return VK_ERROR_INITIALIZATION_FAILED;

  if (info->swapchainCount > 1) {
    for (uint32_t index = 0; index < info->swapchainCount; ++index)
      if (info->pResults)
        info->pResults[index] = VK_ERROR_UNKNOWN;
    log("multi-swapchain presents are not supported; present rejected");
    return VK_ERROR_UNKNOWN;
  }
  if (info->swapchainCount == 0)
    return VK_ERROR_INITIALIZATION_FAILED;

  SwapchainState *state = findSwapchain(info->pSwapchains[0]);
  if (!state) {
    log("present references an unknown swapchain");
    return VK_ERROR_OUT_OF_DATE_KHR;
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

    const auto surface = instance->surfaces.find(state->surface);
    if (surface != instance->surfaces.end())
      inputSetWindow(surface->second, state->extent);

    if (state->virtualized) {
      const VkResult finalResult = presentVirtualized(
          *gpu, *state, waits, imageIndex, sequence,
          cloneAppPresentChain(info->pNext));
      if (info->pResults)
        info->pResults[0] = finalResult;
      return finalResult;
    }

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
      VkResult fallbackResult = VK_SUCCESS;
      {
        const std::lock_guard qLock(gpu->queueMutex);
        fallbackResult = gpu->dfn.QueuePresentKHR(queue, &fallback);
      }
      if (!presentSucceeded(fallbackResult) &&
          fallbackResult != VK_ERROR_OUT_OF_DATE_KHR)
        throw VkFailure(fallbackResult, "vkQueuePresentKHR()");
      fallbackResult = applyRecreation(fallbackResult);
      if (info->pResults)
        info->pResults[0] = fallbackResult;
      return fallbackResult;
    }
    overlayBuildUi(*gpu, *state);

    const auto presentStart = std::chrono::steady_clock::now();
    if (state->prevPresentArrival.time_since_epoch().count() != 0) {
      const auto elapsedSinceLast = static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              presentStart - state->prevPresentArrival)
              .count());
      if (elapsedSinceLast >= 4'000'000 && elapsedSinceLast <= 100'000'000) {
        state->smoothedGameFrameNs =
            (state->smoothedGameFrameNs * 4U + elapsedSinceLast) / 5U;
      }
    }
    state->prevPresentArrival = presentStart;
    const double gameFps =
        1.0e9 / static_cast<double>(state->smoothedGameFrameNs);
    const bool minFpsSatisfied =
        config().minFps <= 0.0F ||
        gameFps >= static_cast<double>(config().minFps);

    bool frameGenerationActive =
        state->provisioned && state->context && config().frameGeneration &&
        status().kind != StatusKind::Error && minFpsSatisfied;
    SwapContext *context = state->context.get();
    if (frameGenerationActive) {
      const size_t waitSlot =
          context->supportsPipelining()
              ? context->currentSlot()
              : ((context->frameIndex + SwapContext::inFlightSlots - 1U) %
                 SwapContext::inFlightSlots);
      if (context->renderFenceInFlight[waitSlot]) {
        if (context->renderFences[waitSlot].wait(*gpu, fenceTimeoutNs)) {
          context->renderFences[waitSlot].reset(*gpu);
          context->renderFenceInFlight[waitSlot] = false;
        } else {
          log("render fence timed out; frame generation skipped "
              "for this frame");
          frameGenerationActive = false;
        }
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
      const size_t slot = context->currentSlot();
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

      const size_t postRingBase =
          (sequence % (state->images.size() + 1U)) * generatedFrames;
      size_t submittedGenerated = 0;
      bool outOfDate = false;
      if (!warmup) {
        for (size_t index = 0; index < generatedFrames; ++index) {
          const VkSemaphore acquire =
              state->acquireSemaphores.at(slot * generatedFrames + index);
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

          const size_t ring = (postRingBase + index) % state->postCopy.size();
          const auto &[present, own] = state->postCopy.at(ring);
          const VkSemaphore previous =
              index > 0 ? state->postCopy
                              .at((postRingBase + index - 1U) %
                                  state->postCopy.size())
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
          VkResult generatedResult = VK_SUCCESS;
          {
            const std::lock_guard qLock(gpu->queueMutex);
            generatedResult =
                gpu->dfn.QueuePresentKHR(queue, &generatedPresent);
          }
          if (generatedResult == VK_ERROR_OUT_OF_DATE_KHR) {
            outOfDate = true;
            submittedGenerated++;
            break;
          }
          if (!presentSucceeded(generatedResult))
            throw VkFailure(generatedResult, "vkQueuePresentKHR()");
          submittedGenerated++;
        }
      }

      std::array<VkSemaphore, 2> realWaits{};
      uint32_t realWaitCount{1};
      realWaits.at(0) = state->realReady.at(sequence % state->realReady.size());
      if (submittedGenerated > 0) {
        const size_t ring =
            (postRingBase + submittedGenerated - 1U) % state->postCopy.size();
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
      {
        const std::lock_guard qLock(gpu->queueMutex);
        finalResult = gpu->dfn.QueuePresentKHR(queue, &realPresent);
      }
      if (!presentSucceeded(finalResult) &&
          finalResult != VK_ERROR_OUT_OF_DATE_KHR)
        throw VkFailure(finalResult, "vkQueuePresentKHR()");

      if (warmup) {
        context->endRound(2U, timelineValue + 1U);
      } else if (submittedGenerated == generatedFrames) {
        context->endRound(2U + generatedFrames,
                          timelineValue + 1U + generatedFrames);
      } else {
        context->endRound(1U + generatedFrames,
                          timelineValue + generatedFrames);
      }
      context->setActiveSlot((slot + 1U) % SwapContext::inFlightSlots);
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

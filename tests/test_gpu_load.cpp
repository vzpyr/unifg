#define VK_USE_PLATFORM_WAYLAND_KHR
#include <vulkan/vulkan.h>
#include <wayland-client.h>
#include "xdg-shell-client-protocol.h"
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <iostream>
#include <string>
#include <vector>

struct WlCtx {
  wl_compositor *comp{};
  xdg_wm_base *wm{};
  bool configured{false};
};

int main(int argc, char **argv) {
  const uint32_t W = 2560, H = 1440;
  const int blitPasses = argc > 1 ? atoi(argv[1]) : 40;
  const int frames = argc > 2 ? atoi(argv[2]) : 120;
  auto *wl = wl_display_connect(nullptr);
  WlCtx ctx{};
  auto *reg = wl_display_get_registry(wl);
  wl_registry_listener rl{
      [](void *d, wl_registry *r, uint32_t id, const char *iface, uint32_t) {
        auto *c = (WlCtx *)d;
        if (std::string(iface) == "wl_compositor")
          c->comp = (wl_compositor *)wl_registry_bind(
              r, id, &wl_compositor_interface, 4);
        else if (std::string(iface) == "xdg_wm_base")
          c->wm =
              (xdg_wm_base *)wl_registry_bind(r, id, &xdg_wm_base_interface, 1);
      },
      [](void *, wl_registry *, uint32_t) {}};
  wl_registry_add_listener(reg, &rl, &ctx);
  wl_display_roundtrip(wl);
  xdg_wm_base_listener wml{
      [](void *, xdg_wm_base *w, uint32_t s) { xdg_wm_base_pong(w, s); }};
  xdg_wm_base_add_listener(ctx.wm, &wml, nullptr);
  auto *surf_wl = wl_compositor_create_surface(ctx.comp);
  auto *xsurf = xdg_wm_base_get_xdg_surface(ctx.wm, surf_wl);
  xdg_surface_listener xsl{[](void *d, xdg_surface *xs, uint32_t s) {
    xdg_surface_ack_configure(xs, s);
    ((WlCtx *)d)->configured = true;
  }};
  xdg_surface_add_listener(xsurf, &xsl, &ctx);
  auto *xtop = xdg_surface_get_toplevel(xsurf);
  xdg_toplevel_set_title(xtop, "test_gpu_load");
  wl_surface_commit(surf_wl);
  while (!ctx.configured)
    wl_display_dispatch(wl);

  void *lib = dlopen("libvulkan.so.1", RTLD_NOW);
  auto gipa = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vkGetInstanceProcAddr");
  auto vci = (PFN_vkCreateInstance)gipa(nullptr, "vkCreateInstance");
  const char *instExts[] = {"VK_KHR_surface", "VK_KHR_wayland_surface"};
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO,
                        nullptr,
                        "test_gpu_load",
                        1,
                        "e",
                        1,
                        VK_API_VERSION_1_2};
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                           nullptr,
                           0,
                           &app,
                           0,
                           nullptr,
                           2,
                           instExts};
  VkInstance inst{};
  vci(&ici, nullptr, &inst);

  auto epd =
      (PFN_vkEnumeratePhysicalDevices)gipa(inst, "vkEnumeratePhysicalDevices");
  auto cws =
      (PFN_vkCreateWaylandSurfaceKHR)gipa(inst, "vkCreateWaylandSurfaceKHR");
  auto vcd = (PFN_vkCreateDevice)gipa(inst, "vkCreateDevice");
  auto gdpa = (PFN_vkGetDeviceProcAddr)gipa(inst, "vkGetDeviceProcAddr");
  uint32_t pdn = 0;
  epd(inst, &pdn, nullptr);
  std::vector<VkPhysicalDevice> pds(pdn);
  epd(inst, &pdn, pds.data());
  VkPhysicalDevice pd = pds[0];
  VkWaylandSurfaceCreateInfoKHR sci{
      VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR, nullptr, 0, wl,
      surf_wl};
  VkSurfaceKHR surf{};
  cws(inst, &sci, nullptr, &surf);

  float prio = 1.0f;
  VkDeviceQueueCreateInfo qci{
      VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, 0, 1, &prio};
  const char *devExts[] = {"VK_KHR_swapchain"};
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                         nullptr,
                         0,
                         1,
                         &qci,
                         0,
                         nullptr,
                         1,
                         devExts};
  VkDevice dev{};
  vcd(pd, &dci, nullptr, &dev);

  auto getQ = (PFN_vkGetDeviceQueue)gdpa(dev, "vkGetDeviceQueue");
  auto csc = (PFN_vkCreateSwapchainKHR)gdpa(dev, "vkCreateSwapchainKHR");
  auto dsc = (PFN_vkDestroySwapchainKHR)gdpa(dev, "vkDestroySwapchainKHR");
  auto gsci = (PFN_vkGetSwapchainImagesKHR)gdpa(dev, "vkGetSwapchainImagesKHR");
  auto ani = (PFN_vkAcquireNextImageKHR)gdpa(dev, "vkAcquireNextImageKHR");
  auto qp = (PFN_vkQueuePresentKHR)gdpa(dev, "vkQueuePresentKHR");
  auto qs = (PFN_vkQueueSubmit)gdpa(dev, "vkQueueSubmit");
  auto csem = (PFN_vkCreateSemaphore)gdpa(dev, "vkCreateSemaphore");
  auto dsem = (PFN_vkDestroySemaphore)gdpa(dev, "vkDestroySemaphore");
  auto ccp = (PFN_vkCreateCommandPool)gdpa(dev, "vkCreateCommandPool");
  auto dcp = (PFN_vkDestroyCommandPool)gdpa(dev, "vkDestroyCommandPool");
  auto acb =
      (PFN_vkAllocateCommandBuffers)gdpa(dev, "vkAllocateCommandBuffers");
  auto bcb = (PFN_vkBeginCommandBuffer)gdpa(dev, "vkBeginCommandBuffer");
  auto ecb = (PFN_vkEndCommandBuffer)gdpa(dev, "vkEndCommandBuffer");
  auto cpb = (PFN_vkCmdPipelineBarrier)gdpa(dev, "vkCmdPipelineBarrier");
  auto cci = (PFN_vkCmdClearColorImage)gdpa(dev, "vkCmdClearColorImage");
  auto cbi = (PFN_vkCmdBlitImage)gdpa(dev, "vkCmdBlitImage");
  auto dwi = (PFN_vkDeviceWaitIdle)gdpa(dev, "vkDeviceWaitIdle");
  auto vdd = (PFN_vkDestroyDevice)gdpa(dev, "vkDestroyDevice");

  VkQueue q{};
  getQ(dev, 0, 0, &q);
  VkSwapchainCreateInfoKHR swci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
  swci.surface = surf;
  swci.minImageCount = 3;
  swci.imageFormat = VK_FORMAT_B8G8R8A8_UNORM;
  swci.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
  swci.imageExtent = {W, H};
  swci.imageArrayLayers = 1;
  swci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                    VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
  swci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
  swci.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
  swci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
  swci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
  swci.clipped = VK_TRUE;

  VkSwapchainKHR sc{};
  csc(dev, &swci, nullptr, &sc);
  uint32_t imgCount = 0;
  gsci(dev, sc, &imgCount, nullptr);
  std::vector<VkImage> imgs(imgCount);
  gsci(dev, sc, &imgCount, imgs.data());
  VkCommandPool cp{};
  VkCommandPoolCreateInfo cpci{
      VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
      VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, 0};
  ccp(dev, &cpci, nullptr, &cp);
  std::vector<VkCommandBuffer> cmds(imgCount);
  VkCommandBufferAllocateInfo cbai{
      VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp,
      VK_COMMAND_BUFFER_LEVEL_PRIMARY, imgCount};
  acb(dev, &cbai, cmds.data());
  VkSemaphoreCreateInfo smi{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
  std::vector<VkSemaphore> acq(8), pres(8);
  for (int i = 0; i < 8; ++i) {
    csem(dev, &smi, nullptr, &acq[i]);
    csem(dev, &smi, nullptr, &pres[i]);
  }

  auto runLoop = [&](int n, int blitPasses) {
    auto t0 = std::chrono::steady_clock::now();
    for (int f = 0; f < n; ++f) {
      wl_display_dispatch_pending(wl);
      uint32_t idx = 0;
      if (ani(dev, sc, UINT64_MAX, acq[f % 8], VK_NULL_HANDLE, &idx) !=
          VK_SUCCESS)
        break;
      VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                  nullptr,
                                  VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
      bcb(cmds[idx], &bi);
      VkImageMemoryBarrier b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                              nullptr,
                              0,
                              VK_ACCESS_TRANSFER_WRITE_BIT,
                              VK_IMAGE_LAYOUT_UNDEFINED,
                              VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                              VK_QUEUE_FAMILY_IGNORED,
                              VK_QUEUE_FAMILY_IGNORED,
                              imgs[idx],
                              {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
      cpb(cmds[idx], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
          VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b1);
      VkClearColorValue cv{.float32 = {float(f % 60) / 60.f, 0.3f, 0.5f, 1.0f}};
      VkImageSubresourceRange sr{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
      cci(cmds[idx], imgs[idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1,
          &sr);
      for (int p = 0; p < blitPasses; ++p) {
        VkImageBlit bl{};
        bl.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bl.srcOffsets[1] = {int32_t(W), int32_t(H), 1};
        bl.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bl.dstOffsets[1] = {int32_t(W), int32_t(H), 1};
        cbi(cmds[idx], imgs[idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            imgs[idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bl,
            VK_FILTER_LINEAR);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                           VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_ACCESS_TRANSFER_READ_BIT |
                               VK_ACCESS_TRANSFER_WRITE_BIT};
        cpb(cmds[idx], VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
      }
      VkImageMemoryBarrier b2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                              nullptr,
                              VK_ACCESS_TRANSFER_WRITE_BIT,
                              0,
                              VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                              VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                              VK_QUEUE_FAMILY_IGNORED,
                              VK_QUEUE_FAMILY_IGNORED,
                              imgs[idx],
                              {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
      cpb(cmds[idx], VK_PIPELINE_STAGE_TRANSFER_BIT,
          VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1,
          &b2);
      ecb(cmds[idx]);
      VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
      VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO,
                      nullptr,
                      1,
                      &acq[f % 8],
                      &waitStage,
                      1,
                      &cmds[idx],
                      1,
                      &pres[f % 8]};
      qs(q, 1, &si, VK_NULL_HANDLE);
      VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
                          nullptr,
                          1,
                          &pres[f % 8],
                          1,
                          &sc,
                          &idx};
      qp(q, &pi);
    }
    dwi(dev);
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
        .count();
  };
  runLoop(10, blitPasses);
  double sec = runLoop(frames, blitPasses);
  std::cout << frames << " GPU-heavy frames (" << blitPasses
            << " blit passes) in " << sec << "s => " << (double(frames) / sec)
            << " base FPS\n";
  dsc(dev, sc, nullptr);
  for (int i = 0; i < 8; ++i) {
    dsem(dev, acq[i], nullptr);
    dsem(dev, pres[i], nullptr);
  }
  dcp(dev, cp, nullptr);
  vdd(dev, nullptr);
  return 0;
}

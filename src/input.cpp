#include "imgui.h"
#include "unifg.hpp"

#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/keysym.h>
#include <chrono>
#include <cstdint>
#include <string>

namespace unifg {
namespace {
Display *display{nullptr};
Window root{0};
KeyCode toggleKey{0};
bool initialized{false};
bool pointerGrabbed{false};
bool keyboardGrabbed{false};
bool grabActive{false};
bool hasWindow{false};
Window targetWindow{0};
VkExtent2D targetExtent{};
std::chrono::steady_clock::time_point lastToggle{};

[[nodiscard]] ImGuiKey mapKey(const KeySym symbol) {
  if (symbol >= XK_a && symbol <= XK_z)
    return static_cast<ImGuiKey>(ImGuiKey_A + (symbol - XK_a));
  if (symbol >= XK_A && symbol <= XK_Z)
    return static_cast<ImGuiKey>(ImGuiKey_A + (symbol - XK_A));
  if (symbol >= XK_0 && symbol <= XK_9)
    return static_cast<ImGuiKey>(ImGuiKey_0 + (symbol - XK_0));
  if (symbol >= XK_KP_0 && symbol <= XK_KP_9)
    return static_cast<ImGuiKey>(ImGuiKey_Keypad0 + (symbol - XK_KP_0));
  switch (symbol) {
  case XK_Return:
    return ImGuiKey_Enter;
  case XK_KP_Enter:
    return ImGuiKey_KeypadEnter;
  case XK_BackSpace:
    return ImGuiKey_Backspace;
  case XK_Escape:
    return ImGuiKey_Escape;
  case XK_Tab:
    return ImGuiKey_Tab;
  case XK_space:
    return ImGuiKey_Space;
  case XK_Left:
    return ImGuiKey_LeftArrow;
  case XK_Right:
    return ImGuiKey_RightArrow;
  case XK_Up:
    return ImGuiKey_UpArrow;
  case XK_Down:
    return ImGuiKey_DownArrow;
  case XK_Shift_L:
    return ImGuiKey_LeftShift;
  case XK_Shift_R:
    return ImGuiKey_RightShift;
  case XK_Control_L:
    return ImGuiKey_LeftCtrl;
  case XK_Control_R:
    return ImGuiKey_RightCtrl;
  case XK_Alt_L:
    return ImGuiKey_LeftAlt;
  case XK_Alt_R:
    return ImGuiKey_RightAlt;
  case XK_Super_L:
    return ImGuiKey_LeftSuper;
  case XK_Super_R:
    return ImGuiKey_RightSuper;
  case XK_Caps_Lock:
    return ImGuiKey_CapsLock;
  case XK_Home:
    return ImGuiKey_Home;
  case XK_End:
    return ImGuiKey_End;
  case XK_Page_Up:
    return ImGuiKey_PageUp;
  case XK_Page_Down:
    return ImGuiKey_PageDown;
  case XK_Delete:
    return ImGuiKey_Delete;
  case XK_Insert:
    return ImGuiKey_Insert;
  case XK_slash:
  case XK_KP_Divide:
    return ImGuiKey_Slash;
  case XK_backslash:
    return ImGuiKey_Backslash;
  case XK_period:
  case XK_KP_Decimal:
    return ImGuiKey_Period;
  case XK_comma:
    return ImGuiKey_Comma;
  case XK_minus:
  case XK_KP_Subtract:
  case XK_underscore:
    return ImGuiKey_Minus;
  case XK_equal:
  case XK_plus:
  case XK_KP_Equal:
  case XK_KP_Add:
    return ImGuiKey_Equal;
  case XK_semicolon:
  case XK_colon:
    return ImGuiKey_Semicolon;
  case XK_apostrophe:
  case XK_quotedbl:
    return ImGuiKey_Apostrophe;
  default:
    return ImGuiKey_None;
  }
}

void setGrabs(const bool active) {
  if (active == grabActive)
    return;
  if (active) {
    const Window grabWin =
        (hasWindow && targetWindow != 0) ? targetWindow : root;
    const int pointerResult =
        XGrabPointer(display, grabWin, False,
                     ButtonPressMask | ButtonReleaseMask | PointerMotionMask,
                     GrabModeAsync, GrabModeAsync, None, None, CurrentTime);
    pointerGrabbed = pointerResult == GrabSuccess;
    const int keyboardResult = XGrabKeyboard(
        display, grabWin, False, GrabModeAsync, GrabModeAsync, CurrentTime);
    keyboardGrabbed = keyboardResult == GrabSuccess;
    grabActive = true;
  } else {
    if (pointerGrabbed)
      XUngrabPointer(display, CurrentTime);
    if (keyboardGrabbed)
      XUngrabKeyboard(display, CurrentTime);
    pointerGrabbed = false;
    keyboardGrabbed = false;
    grabActive = false;
  }
  XFlush(display);
}

void feedPointer(const int rootX, const int rootY) {
  if (!hasWindow)
    return;
  Window child{0};
  int windowX{0};
  int windowY{0};
  if (!XTranslateCoordinates(display, root, targetWindow, rootX, rootY,
                             &windowX, &windowY, &child))
    return;
  XWindowAttributes attributes{};
  if (!XGetWindowAttributes(display, targetWindow, &attributes))
    return;
  const float scaleX = attributes.width > 0
                           ? static_cast<float>(targetExtent.width) /
                                 static_cast<float>(attributes.width)
                           : 1.0F;
  const float scaleY = attributes.height > 0
                           ? static_cast<float>(targetExtent.height) /
                                 static_cast<float>(attributes.height)
                           : 1.0F;
  ImGui::GetIO().AddMousePosEvent(static_cast<float>(windowX) * scaleX,
                                  static_cast<float>(windowY) * scaleY);
}

void feedPointerFromQuery() {
  if (!hasWindow)
    return;
  Window returnRoot{0};
  Window child{0};
  int rootX{0};
  int rootY{0};
  int windowX{0};
  int windowY{0};
  unsigned int mask{0};
  if (!XQueryPointer(display, root, &returnRoot, &child, &rootX, &rootY,
                     &windowX, &windowY, &mask))
    return;
  feedPointer(rootX, rootY);
}
}

void inputInitialize() {
  if (initialized)
    return;
  initialized = true;
  static const bool threadsReady = XInitThreads() != 0;
  if (!threadsReady)
    log("input: XInitThreads failed; x11 calls may race with the application");
  display = XOpenDisplay(nullptr);
  if (!display) {
    log("input unavailable: unable to open the x11 display");
    return;
  }
  root = DefaultRootWindow(display);
  toggleKey = XKeysymToKeycode(display, XK_F8);
  if (toggleKey == 0) {
    log("input unavailable: f8 keycode is missing");
    return;
  }
  auto previousHandler =
      XSetErrorHandler([](Display *, XErrorEvent *) -> int { return 0; });
  XGrabKey(display, toggleKey, AnyModifier, root, False, GrabModeAsync,
           GrabModeAsync);
  XSync(display, False);
  XSetErrorHandler(previousHandler);
  log("input initialized");
}

void inputShutdown() {
  if (!initialized)
    return;
  initialized = false;
  if (!display)
    return;
  setGrabs(false);
  if (toggleKey != 0)
    XUngrabKey(display, toggleKey, AnyModifier, root);
  XCloseDisplay(display);
  display = nullptr;
  hasWindow = false;
  log("input shut down");
}

void inputSetWindow(const SurfaceWindow &window, const VkExtent2D extent) {
  const Window resolved = window.xlibWindow != 0
                              ? static_cast<Window>(window.xlibWindow)
                              : static_cast<Window>(window.xcbWindow);
  hasWindow = resolved != 0;
  targetWindow = resolved;
  targetExtent = extent;
  if (hasWindow && display) {
    XSelectInput(display, targetWindow,
                 KeyPressMask | KeyReleaseMask | ButtonPressMask |
                     ButtonReleaseMask | PointerMotionMask |
                     StructureNotifyMask);
  }
}

[[nodiscard]] bool inputPoll(const bool overlayOpen) {
  if (!initialized || !display)
    return false;
  setGrabs(overlayOpen);

  bool toggle = false;
  if (toggleKey != 0) {
    char keymap[32]{};
    XQueryKeymap(display, keymap);
    const bool isPressed =
        (keymap[toggleKey / 8] & (1 << (toggleKey % 8))) != 0;
    if (isPressed) {
      const auto now = std::chrono::steady_clock::now();
      if (now - lastToggle > std::chrono::milliseconds(300)) {
        lastToggle = now;
        toggle = true;
      }
    }
  }

  XEvent event;
  while (XCheckMaskEvent(display,
                         KeyPressMask | KeyReleaseMask | ButtonPressMask |
                             ButtonReleaseMask | PointerMotionMask,
                         &event)) {
    switch (event.type) {
    case KeyPress: {
      const KeyCode keycode = static_cast<KeyCode>(event.xkey.keycode);
      if (keycode == toggleKey) {
        const auto now = std::chrono::steady_clock::now();
        if (now - lastToggle > std::chrono::milliseconds(250)) {
          lastToggle = now;
          toggle = true;
        }
        break;
      }
      if (!overlayOpen)
        break;
      const KeySym symbol = XLookupKeysym(&event.xkey, 0);
      const ImGuiKey key = mapKey(symbol);
      if (key != ImGuiKey_None)
        ImGui::GetIO().AddKeyEvent(key, true);
      char text[64]{};
      const int length =
          XLookupString(&event.xkey, text, sizeof(text) - 1, nullptr, nullptr);
      if (length > 0 && static_cast<unsigned char>(text[0]) >= 0x20)
        ImGui::GetIO().AddInputCharactersUTF8(text);
      break;
    }
    case KeyRelease: {
      const KeyCode keycode = static_cast<KeyCode>(event.xkey.keycode);
      if (keycode == toggleKey || !overlayOpen)
        break;
      const KeySym symbol = XLookupKeysym(&event.xkey, 0);
      const ImGuiKey key = mapKey(symbol);
      if (key != ImGuiKey_None)
        ImGui::GetIO().AddKeyEvent(key, false);
      break;
    }
    case ButtonPress:
    case ButtonRelease: {
      if (!overlayOpen)
        break;
      const int button = event.xbutton.button;
      const bool pressed = event.type == ButtonPress;
      ImGuiIO &io = ImGui::GetIO();
      if (button == 4 || button == 5) {
        if (pressed)
          io.AddMouseWheelEvent(0.0F, button == 4 ? 1.0F : -1.0F);
        break;
      }
      if (button < 1 || button > 3)
        break;
      feedPointer(event.xbutton.x_root, event.xbutton.y_root);
      io.AddMouseButtonEvent(static_cast<int>(button - 1), pressed);
      break;
    }
    case MotionNotify:
      if (!overlayOpen)
        break;
      feedPointer(event.xmotion.x_root, event.xmotion.y_root);
      break;
    default:
      break;
    }
  }
  if (overlayOpen)
    feedPointerFromQuery();
  return toggle;
}

}

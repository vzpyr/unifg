# unifg

Vulkan implicit layer for frame generation

## Features

- Works with any Vulkan/DXVK/VKD3D game as an implicit layer
- LSFG backend: supports Lossless Scaling's LSFG2 quality/performance by extracting the DXBC compute shaders and translating them to SPIR-V at runtime via `vkd3d-shader`, requires the `Lossless.dll` from the actual Steam app
- AFMF backend: optical-flow frame generation using AMD FidelityFX shaders, works out of the box
- In-game FPS overlay and ImGui toggled via `F8`
- 2x–5x generation multiplier with adjustable flow strength
- Frame pacing and min FPS gate (native frames only below threshold)
- HDR and high-precision SDR transport
- Config in `~/.unifg.json`, log in `~/.unifg.log`

## Installation

You can install the latest release using this command. You will also need `vkd3d` from your distro's package manager for LSFG to work properly:

```bash
mkdir -p ~/.local && curl -sL https://github.com/vzpyr/unifg/releases/latest/download/unifg-linux-x86_64.tar.gz | tar -xz -C ~/.local
```

## Usage

Simply add `UNIFG_ENABLE=1` in front of your launch command. For example in Steam launch options:

```bash
UNIFG_ENABLE=1 %command%
```

Press `F8` in game to open the configuration overlay. Logs are written to `~/.unifg.log`.

## Configuration

`~/.unifg.json` is created on first run. The parser is strict (unknown, duplicate, or missing required keys are treated as errors).

| Key                   | Default     | Description                                        |
| :-------------------- | :---------- | :------------------------------------------------- |
| `afmfFastMotion`      | `blend`     | Fast motion response: `blend` or `repeat`          |
| `afmfGovernor`        | `true`      | Frame rate governor                                |
| `afmfHudDetection`    | `true`      | Static HUD region detection                        |
| `afmfPerformanceMode` | `auto`      | `auto`, `quality`, or `performance`                |
| `afmfSearchMode`      | `auto`      | Optical flow search: `auto`, `standard`, `high`    |
| `afmfStaticBlockSad`  | `128`       | Static block threshold (0–1024)                    |
| `debugMotionFlow`     | `false`     | Motion flow debug visualization                    |
| `dll`                 | `""`        | Path to the LSFG model DLL                         |
| `flow`                | `0.8`       | Motion flow strength (0.25–1.0)                    |
| `fpsOverlay`          | `true`      | FPS readout                                        |
| `frameGeneration`     | `false`     | Master switch                                      |
| `minFps`              | `0`         | Disable generation below this framerate (`0`=off)  |
| `model`               | `quality`   | `quality`, `performance`, or `afmf`                |
| `multiplier`          | `2`         | Frame generation multiplier (2–5)                  |

## Build

You need these packages: `cmake libx11 vulkan-headers`, a C++26 compiler, and `vkd3d` at runtime for LSFG.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build build -j
```

Install with:

```bash
cmake --install build
```

This installs `~/.local/lib/libunifg.so` and `~/.local/share/vulkan/implicit_layer.d/unifg_layer.json`.

## Uninstallation

Simply delete these two files:

```bash
rm ~/.local/lib/libunifg.so ~/.local/share/vulkan/implicit_layer.d/unifg_layer.json
```

Additionally, you might want to delete these two files:

```bash
rm ~/.unifg.json ~/.unifg.log
```

## License

[MIT](LICENSE)

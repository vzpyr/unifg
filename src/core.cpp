#include "unifg.hpp"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>

namespace unifg {
namespace {
std::mutex logMutex;
std::mutex configMutex;
std::mutex globalMutex;
std::mutex statusMutex;
std::atomic<uint64_t> realPresents{0};
std::atomic<uint64_t> generatedPresents{0};
std::atomic<bool> recreate{false};
Config activeConfig;
LayerStatus activeStatus;

[[nodiscard]] std::string homePath(const std::string_view name) {
  const char *home = std::getenv("HOME");
  if (!home || *home == '\0') {
    std::cerr << "unifg: HOME is not set\n";
    std::abort();
  }
  return std::string(home) + "/" + name;
}

[[nodiscard]] std::string timestamp() {
  const auto now = std::chrono::system_clock::now();
  const auto time = std::chrono::system_clock::to_time_t(now);
  const auto millis = std::chrono::duration_cast<std::chrono::milliseconds>(
                          now.time_since_epoch())
                          .count() %
                      1000;
  std::ostringstream stream;
  stream << std::put_time(std::localtime(&time), "%Y-%m-%d %H:%M:%S") << '.'
         << std::setw(3) << std::setfill('0') << millis;
  return stream.str();
}

[[noreturn]] void parseError(const std::string &message) {
  throw Failure("invalid ~/.unifg.json: " + message);
}

struct Parser {
  std::string_view text;
  size_t position{0};

  void skipWhitespace() {
    while (position < text.size() &&
           (text[position] == ' ' || text[position] == '\t' ||
            text[position] == '\n' || text[position] == '\r'))
      ++position;
  }

  [[nodiscard]] char peek() {
    skipWhitespace();
    if (position >= text.size())
      parseError("unexpected end of file");
    return text[position];
  }

  void expect(const char value) {
    if (peek() != value)
      parseError(std::string("expected '") + value + "'");
    ++position;
  }

  [[nodiscard]] bool consume(const char value) {
    if (peek() != value)
      return false;
    ++position;
    return true;
  }

  [[nodiscard]] std::string parseString() {
    expect('"');
    std::string result;
    while (true) {
      if (position >= text.size())
        parseError("unterminated string");
      const char character = text[position++];
      if (character == '"')
        return result;
      if (character == '\\') {
        if (position >= text.size())
          parseError("unterminated escape");
        const char escaped = text[position++];
        switch (escaped) {
        case '"':
          result.push_back('"');
          break;
        case '\\':
          result.push_back('\\');
          break;
        case '/':
          result.push_back('/');
          break;
        case 'b':
          result.push_back('\b');
          break;
        case 'f':
          result.push_back('\f');
          break;
        case 'n':
          result.push_back('\n');
          break;
        case 'r':
          result.push_back('\r');
          break;
        case 't':
          result.push_back('\t');
          break;
        default:
          parseError("unsupported escape sequence");
        }
        continue;
      }
      if (static_cast<unsigned char>(character) < 0x20)
        parseError("control character in string");
      result.push_back(character);
    }
  }

  [[nodiscard]] double parseNumber() {
    skipWhitespace();
    const size_t start = position;
    if (position < text.size() &&
        (text[position] == '-' || text[position] == '+'))
      ++position;
    bool digits = false;
    while (position < text.size()) {
      const char character = text[position];
      if (character >= '0' && character <= '9') {
        digits = true;
        ++position;
        continue;
      }
      if (character == '.' || character == 'e' || character == 'E' ||
          character == '-' || character == '+')
        ++position;
      else
        break;
    }
    if (!digits)
      parseError("expected number");
    const std::string token(text.substr(start, position - start));
    try {
      size_t consumed = 0;
      const double value = std::stod(token, &consumed);
      if (consumed != token.size())
        parseError("malformed number");
      return value;
    } catch (const std::exception &) {
      parseError("malformed number");
    }
  }

  [[nodiscard]] bool parseBool() {
    skipWhitespace();
    if (text.substr(position, 4) == "true") {
      position += 4;
      return true;
    }
    if (text.substr(position, 5) == "false") {
      position += 5;
      return false;
    }
    parseError("expected boolean");
  }

  void expectEnd() {
    skipWhitespace();
    if (position != text.size())
      parseError("trailing content");
  }
};

[[nodiscard]] std::string escapeJson(const std::string_view text) {
  std::string result;
  for (const char character : text) {
    switch (character) {
    case '"':
      result += "\\\"";
      break;
    case '\\':
      result += "\\\\";
      break;
    case '\b':
      result += "\\b";
      break;
    case '\f':
      result += "\\f";
      break;
    case '\n':
      result += "\\n";
      break;
    case '\r':
      result += "\\r";
      break;
    case '\t':
      result += "\\t";
      break;
    default:
      if (static_cast<unsigned char>(character) < 0x20) {
        std::ostringstream stream;
        stream << "\\u" << std::hex << std::setw(4) << std::setfill('0')
               << static_cast<int>(character);
        result += stream.str();
      } else
        result.push_back(character);
    }
  }
  return result;
}

[[nodiscard]] std::string numberString(const double value) {
  std::ostringstream stream;
  stream << std::setprecision(9) << value;
  std::string result = stream.str();
  if (result.find('.') == std::string::npos &&
      result.find('e') == std::string::npos)
    result += ".0";
  return result;
}

void writeConfigUnlocked() {
  validateConfig();
  const std::string path = homePath(".unifg.json");
  const std::string temporary = path + ".tmp";
  {
    std::ofstream stream(temporary,
                         std::ios::out | std::ios::trunc | std::ios::binary);
    if (!stream.is_open())
      throw Failure("unable to write ~/.unifg.json");
    stream << "{\n"
           << "  \"afmfFastMotion\": \""
           << (activeConfig.afmfFastMotion == AfmfFastMotion::Blend ? "blend"
                                                                    : "repeat")
           << "\",\n"
           << "  \"afmfGovernor\": "
           << (activeConfig.afmfGovernor ? "true" : "false") << ",\n"
           << "  \"afmfHudDetection\": "
           << (activeConfig.afmfHudDetection ? "true" : "false") << ",\n"
           << "  \"afmfPerformanceMode\": \""
           << (activeConfig.afmfPerformanceMode == AfmfPerformanceMode::Auto
                   ? "auto"
                   : (activeConfig.afmfPerformanceMode ==
                              AfmfPerformanceMode::Quality
                          ? "quality"
                          : "performance"))
           << "\",\n"
           << "  \"afmfSearchMode\": \""
           << (activeConfig.afmfSearchMode == AfmfSearchMode::Auto
                   ? "auto"
                   : (activeConfig.afmfSearchMode == AfmfSearchMode::Standard
                          ? "standard"
                          : "high"))
           << "\",\n"
           << "  \"afmfStaticBlockSad\": " << activeConfig.afmfStaticBlockSad
           << ",\n"
           << "  \"debugFlow\": " << (activeConfig.debugFlow ? "true" : "false")
           << ",\n"
           << "  \"dll\": \"" << escapeJson(activeConfig.dll) << "\",\n"
           << "  \"enabled\": " << (activeConfig.enabled ? "true" : "false")
           << ",\n"
           << "  \"flow\": " << numberString(activeConfig.flow) << ",\n"
           << "  \"fps\": " << (activeConfig.fps ? "true" : "false") << ",\n"
           << "  \"model\": \""
           << (activeConfig.model == Model::Afmf
                   ? "afmf"
                   : (activeConfig.model == Model::Quality ? "quality"
                                                           : "performance"))
           << "\",\n"
           << "  \"multiplier\": " << activeConfig.multiplier << ",\n"
           << "  \"precision\": \""
           << (activeConfig.precision == Precision::Fp32 ? "fp32" : "fp16")
           << "\"\n"
           << "}\n";
    stream.flush();
    if (!stream.good())
      throw Failure("unable to write ~/.unifg.json");
  }
  if (std::rename(temporary.c_str(), path.c_str()) != 0)
    throw Failure("unable to replace ~/.unifg.json");
}
} // namespace

void log(const std::string &message) {
  const std::lock_guard lock(logMutex);
  std::ofstream stream(homePath(".unifg.log"), std::ios::app | std::ios::out);
  if (!stream.is_open()) {
    std::cerr << "unifg: unable to write ~/.unifg.log\n";
    std::abort();
  }
  stream << '[' << timestamp() << "] unifg: " << message << '\n';
  stream.flush();
  std::cerr << "unifg: " << message << '\n';
  std::cerr.flush();
}

[[noreturn]] void fatal(const std::string &message) {
  log("fatal: " + message);
  std::abort();
}

Config &config() { return activeConfig; }

void validateConfig() {
  if (activeConfig.multiplier < 2 || activeConfig.multiplier > 5)
    throw Failure("multiplier must be between 2 and 5");
  if (!std::isfinite(activeConfig.flow) || activeConfig.flow < 0.25F ||
      activeConfig.flow > 1.0F)
    throw Failure("flow must be between 0.25 and 1.0");
  if (activeConfig.model != Model::Quality &&
      activeConfig.model != Model::Performance &&
      activeConfig.model != Model::Afmf)
    throw Failure("model must be quality, performance, or afmf");
  if (activeConfig.precision != Precision::Fp32 &&
      activeConfig.precision != Precision::Fp16)
    throw Failure("precision must be fp32 or fp16");
  if (activeConfig.afmfPerformanceMode != AfmfPerformanceMode::Auto &&
      activeConfig.afmfPerformanceMode != AfmfPerformanceMode::Quality &&
      activeConfig.afmfPerformanceMode != AfmfPerformanceMode::Performance)
    throw Failure("afmfPerformanceMode must be auto, quality, or performance");
  if (activeConfig.afmfSearchMode != AfmfSearchMode::Auto &&
      activeConfig.afmfSearchMode != AfmfSearchMode::Standard &&
      activeConfig.afmfSearchMode != AfmfSearchMode::High)
    throw Failure("afmfSearchMode must be auto, standard, or high");
  if (activeConfig.afmfFastMotion != AfmfFastMotion::Blend &&
      activeConfig.afmfFastMotion != AfmfFastMotion::Repeat)
    throw Failure("afmfFastMotion must be blend or repeat");
  if (activeConfig.afmfStaticBlockSad > 1024)
    throw Failure("afmfStaticBlockSad must be between 0 and 1024");
}

void loadConfig() {
  const std::lock_guard lock(configMutex);
  const std::string path = homePath(".unifg.json");
  std::ifstream stream(path, std::ios::in | std::ios::binary);
  if (!stream.is_open()) {
    activeConfig = Config{};
    writeConfigUnlocked();
    log("created ~/.unifg.json");
    return;
  }
  std::ostringstream content;
  content << stream.rdbuf();
  stream.close();
  const std::string text = content.str();

  Parser parser{.text = text};
  parser.expect('{');
  bool first = true;
  bool afmfFastMotionSeen = false;
  bool afmfGovernorSeen = false;
  bool afmfHudDetectionSeen = false;
  bool afmfPerformanceModeSeen = false;
  bool afmfSearchModeSeen = false;
  bool afmfStaticBlockSadSeen = false;
  bool debugFlowSeen = false;
  bool dllSeen = false;
  bool multiplierSeen = false;
  bool modelSeen = false;
  bool flowSeen = false;
  bool precisionSeen = false;
  bool enabledSeen = false;
  bool fpsSeen = false;
  if (parser.consume('}'))
    parseError("empty configuration");
  while (true) {
    if (!first)
      parser.expect(',');
    first = false;
    const std::string key = parser.parseString();
    parser.expect(':');
    if (key == "afmfFastMotion") {
      if (afmfFastMotionSeen)
        parseError("duplicate key afmfFastMotion");
      afmfFastMotionSeen = true;
      const std::string value = parser.parseString();
      if (value == "blend")
        activeConfig.afmfFastMotion = AfmfFastMotion::Blend;
      else if (value == "repeat")
        activeConfig.afmfFastMotion = AfmfFastMotion::Repeat;
      else
        parseError("afmfFastMotion must be blend or repeat");
    } else if (key == "afmfGovernor") {
      if (afmfGovernorSeen)
        parseError("duplicate key afmfGovernor");
      afmfGovernorSeen = true;
      activeConfig.afmfGovernor = parser.parseBool();
    } else if (key == "afmfHudDetection") {
      if (afmfHudDetectionSeen)
        parseError("duplicate key afmfHudDetection");
      afmfHudDetectionSeen = true;
      activeConfig.afmfHudDetection = parser.parseBool();
    } else if (key == "afmfPerformanceMode") {
      if (afmfPerformanceModeSeen)
        parseError("duplicate key afmfPerformanceMode");
      afmfPerformanceModeSeen = true;
      const std::string value = parser.parseString();
      if (value == "auto")
        activeConfig.afmfPerformanceMode = AfmfPerformanceMode::Auto;
      else if (value == "quality")
        activeConfig.afmfPerformanceMode = AfmfPerformanceMode::Quality;
      else if (value == "performance")
        activeConfig.afmfPerformanceMode = AfmfPerformanceMode::Performance;
      else
        parseError("afmfPerformanceMode must be auto, quality, or performance");
    } else if (key == "afmfSearchMode") {
      if (afmfSearchModeSeen)
        parseError("duplicate key afmfSearchMode");
      afmfSearchModeSeen = true;
      const std::string value = parser.parseString();
      if (value == "auto")
        activeConfig.afmfSearchMode = AfmfSearchMode::Auto;
      else if (value == "standard")
        activeConfig.afmfSearchMode = AfmfSearchMode::Standard;
      else if (value == "high")
        activeConfig.afmfSearchMode = AfmfSearchMode::High;
      else
        parseError("afmfSearchMode must be auto, standard, or high");
    } else if (key == "afmfStaticBlockSad") {
      if (afmfStaticBlockSadSeen)
        parseError("duplicate key afmfStaticBlockSad");
      afmfStaticBlockSadSeen = true;
      const double value = parser.parseNumber();
      if (value < 0 || value > 1024 ||
          value != static_cast<double>(static_cast<uint64_t>(value)))
        parseError("afmfStaticBlockSad must be an integer between 0 and 1024");
      activeConfig.afmfStaticBlockSad = static_cast<uint32_t>(value);
    } else if (key == "debugFlow") {
      if (debugFlowSeen)
        parseError("duplicate key debugFlow");
      debugFlowSeen = true;
      activeConfig.debugFlow = parser.parseBool();
    } else if (key == "dll") {
      if (dllSeen)
        parseError("duplicate key dll");
      dllSeen = true;
      activeConfig.dll = parser.parseString();
    } else if (key == "multiplier") {
      if (multiplierSeen)
        parseError("duplicate key multiplier");
      multiplierSeen = true;
      const double value = parser.parseNumber();
      if (value < 0 || value > 1000 ||
          value != static_cast<double>(static_cast<uint64_t>(value)))
        parseError("multiplier must be an integer");
      activeConfig.multiplier = static_cast<size_t>(value);
    } else if (key == "model") {
      if (modelSeen)
        parseError("duplicate key model");
      modelSeen = true;
      const std::string value = parser.parseString();
      if (value == "quality")
        activeConfig.model = Model::Quality;
      else if (value == "performance")
        activeConfig.model = Model::Performance;
      else if (value == "afmf")
        activeConfig.model = Model::Afmf;
      else
        parseError("model must be quality, performance, or afmf");
    } else if (key == "flow") {
      if (flowSeen)
        parseError("duplicate key flow");
      flowSeen = true;
      activeConfig.flow = static_cast<float>(parser.parseNumber());
    } else if (key == "fps") {
      if (fpsSeen)
        parseError("duplicate key fps");
      fpsSeen = true;
      activeConfig.fps = parser.parseBool();
    } else if (key == "precision") {
      if (precisionSeen)
        parseError("duplicate key precision");
      precisionSeen = true;
      const std::string value = parser.parseString();
      if (value == "fp32")
        activeConfig.precision = Precision::Fp32;
      else if (value == "fp16")
        activeConfig.precision = Precision::Fp16;
      else
        parseError("precision must be fp32 or fp16");
    } else if (key == "enabled") {
      if (enabledSeen)
        parseError("duplicate key enabled");
      enabledSeen = true;
      activeConfig.enabled = parser.parseBool();
    } else {
      parseError("unknown key " + key);
    }
    if (parser.consume('}'))
      break;
  }
  parser.expectEnd();
  if (!dllSeen || !multiplierSeen || !modelSeen || !flowSeen ||
      !precisionSeen || !enabledSeen)
    parseError("missing required key");
  if (!afmfFastMotionSeen)
    activeConfig.afmfFastMotion = AfmfFastMotion::Blend;
  if (!afmfGovernorSeen)
    activeConfig.afmfGovernor = true;
  if (!afmfHudDetectionSeen)
    activeConfig.afmfHudDetection = true;
  if (!afmfPerformanceModeSeen)
    activeConfig.afmfPerformanceMode = AfmfPerformanceMode::Auto;
  if (!afmfSearchModeSeen)
    activeConfig.afmfSearchMode = AfmfSearchMode::Auto;
  if (!afmfStaticBlockSadSeen)
    activeConfig.afmfStaticBlockSad = 128;
  if (!debugFlowSeen)
    activeConfig.debugFlow = false;
  if (!fpsSeen)
    activeConfig.fps = true;
  try {
    validateConfig();
  } catch (const Failure &error) {
    throw Failure(std::string("invalid ~/.unifg.json: ") + error.what());
  }
  log("loaded ~/.unifg.json");
}

void saveConfig() {
  const std::lock_guard lock(configMutex);
  writeConfigUnlocked();
}

LayerStatus status() {
  const std::lock_guard lock(statusMutex);
  return activeStatus;
}

void setStatus(const StatusKind kind, const std::string &message) {
  const std::lock_guard lock(statusMutex);
  const bool changed =
      activeStatus.kind != kind || activeStatus.message != message;
  activeStatus.kind = kind;
  activeStatus.message = message;
  if (changed) {
    std::string name = "off";
    if (kind == StatusKind::On)
      name = "on";
    else if (kind == StatusKind::Error)
      name = "error: " + message;
    log("status: " + name);
  }
}

void reportError(const std::string &message) {
  setStatus(StatusKind::Error, message);
}

std::mutex &stateMutex() { return globalMutex; }

std::atomic<uint64_t> &realPresentCount() { return realPresents; }

std::atomic<uint64_t> &generatedPresentCount() { return generatedPresents; }

std::atomic<bool> &recreationRequested() { return recreate; }

std::atomic<uint64_t> &configRevision() {
  static std::atomic<uint64_t> revision{1};
  return revision;
}

} // namespace unifg

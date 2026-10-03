#include "unifg.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <sys/stat.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace unifg {
namespace {
constexpr uint64_t maximumDllSize = 1024ULL * 1024ULL * 1024ULL;
constexpr uint32_t peSignature = 0x00004550U;
constexpr uint16_t dosMagic = 0x5a4dU;
constexpr uint16_t pe32Magic = 0x010bU;
constexpr uint16_t pe32PlusMagic = 0x020bU;
constexpr uint32_t resourceDataType = 10U;
constexpr uint32_t directoryFlag = 0x80000000U;
constexpr uint32_t offsetMask = 0x7fffffffU;
constexpr uint32_t spirvMagic = 0x07230203U;
constexpr uint16_t opCapability = 17U;
constexpr uint16_t opEntryPoint = 15U;
constexpr uint16_t opTypeImage = 25U;
constexpr uint16_t opTypeSampler = 26U;
constexpr uint16_t opTypePointer = 32U;
constexpr uint16_t opVariable = 59U;
constexpr uint16_t opDecorate = 71U;
constexpr uint32_t capabilityShader = 1U;
constexpr uint32_t capabilityStorageImageExtendedFormats = 49U;
constexpr uint32_t capabilityStorageImageWriteWithoutFormat = 56U;
constexpr uint32_t executionModelCompute = 5U;
constexpr uint32_t storageUniformConstant = 0U;
constexpr uint32_t storageUniform = 2U;
constexpr uint32_t decorationBinding = 33U;
constexpr uint32_t decorationDescriptorSet = 34U;
constexpr uint32_t fourccDxbc = 0x43425844U;
constexpr uint32_t fourccShdr = 0x52444853U;
constexpr uint32_t fourccShex = 0x58454853U;
constexpr uint32_t fourccRdef = 0x46454452U;
constexpr uint32_t sm50Reflection = 0x43530500U;
constexpr int64_t performanceIdOffset = 23;
constexpr uint32_t qualityAnchorLogical = 255U;
constexpr int64_t canonicalSpirvFp16Offset = 49;
constexpr int64_t canonicalSpirvFp32Offset = 98;
constexpr int64_t canonicalDxbcOffset = 0;

constexpr uint32_t imageFormatRgba16f = 2U;
constexpr uint32_t imageFormatRgba8 = 4U;
constexpr uint32_t imageFormatR8 = 15U;

constexpr ShaderSpec qualitySpecs[]{
    {255, 1, 7, 1, 1},  {256, 5, 1, 1, 2}, {257, 9, 3, 1, 2},
    {258, 10, 2, 1, 2}, {259, 3, 4, 0, 1}, {260, 4, 4, 0, 1},
    {261, 4, 4, 0, 1},  {262, 6, 1, 1, 2}, {263, 3, 4, 0, 1},
    {264, 4, 4, 0, 1},  {265, 4, 4, 0, 1}, {266, 6, 1, 1, 2},
    {267, 1, 2, 0, 1},  {268, 2, 2, 0, 1}, {269, 2, 4, 0, 1},
    {270, 4, 4, 0, 1},  {271, 2, 2, 0, 1}, {272, 2, 2, 0, 1},
    {273, 2, 2, 0, 1},  {274, 3, 1, 1, 2}, {275, 12, 2, 0, 1},
    {276, 2, 2, 0, 1},  {277, 2, 2, 0, 1}, {278, 2, 2, 0, 1},
    {279, 2, 6, 1, 1},
};

constexpr ShaderSpec performanceSpecs[]{
    {257, 5, 3, 1, 2}, {258, 6, 1, 1, 2}, {259, 3, 2, 0, 1}, {260, 2, 2, 0, 1},
    {261, 2, 2, 0, 1}, {262, 4, 1, 1, 2}, {263, 3, 2, 0, 1}, {264, 2, 2, 0, 1},
    {265, 2, 2, 0, 1}, {266, 4, 1, 1, 2}, {267, 1, 1, 0, 1}, {268, 1, 1, 0, 1},
    {269, 1, 2, 0, 1}, {270, 2, 2, 0, 1}, {271, 1, 1, 0, 1}, {272, 1, 1, 0, 1},
    {273, 1, 1, 0, 1}, {274, 2, 1, 1, 2}, {275, 6, 2, 0, 1}, {276, 2, 2, 0, 1},
    {277, 2, 2, 0, 1}, {278, 2, 2, 0, 1}, {279, 2, 6, 1, 1},
};

enum class Container : uint8_t {
  Spirv,
  Dxbc,
};

struct Table {
  int64_t offset{0};
  Container container{Container::Spirv};
};

struct FileIdentity {
  uint64_t size{0};
  int64_t modified{0};
  int64_t modifiedNanos{0};
  int64_t inode{0};

  [[nodiscard]] bool operator==(const FileIdentity &) const = default;
};

struct Archive {
  std::unordered_map<uint32_t, std::vector<uint8_t>> resources;
  FileIdentity identity;
  std::string key;
};

std::mutex archiveMutex;
std::unordered_map<std::string, std::shared_ptr<const Archive>> archives;
std::mutex translationMutex;
std::unordered_map<std::string, std::vector<uint8_t>> translations;

template <typename Integer>
[[nodiscard]] Integer readAt(const std::span<const uint8_t> &data,
                             const size_t offset, const std::string &context) {
  if (offset > data.size() || sizeof(Integer) > data.size() - offset)
    throw Failure(context + " is truncated");
  Integer value{};
  std::memcpy(&value, data.data() + offset, sizeof(value));
  return value;
}

[[nodiscard]] uint32_t readWord(const std::span<const uint8_t> data,
                                const size_t index) {
  return readAt<uint32_t>(data, index * 4U, "spirv stream");
}

void writeWord(const std::span<uint8_t> data, const size_t index,
               const uint32_t value) {
  if (index > data.size() / 4U || 4U > data.size() - index * 4U)
    throw Failure("spirv stream is truncated");
  std::memcpy(data.data() + index * 4U, &value, sizeof(value));
}

[[nodiscard]] std::string readSpirvString(const std::span<const uint8_t> data,
                                          const size_t firstWord,
                                          const size_t endWord) {
  std::string result;
  for (size_t word = firstWord; word < endWord; ++word) {
    const uint32_t value = readWord(data, word);
    for (uint32_t shift = 0; shift < 32U; shift += 8U) {
      const char character = static_cast<char>(value >> shift);
      if (character == '\0')
        return result;
      result.push_back(character);
    }
  }
  throw Failure("spirv stream contains an unterminated string");
}

struct ResourceRegion {
  size_t fileOffset{0};
  size_t size{0};
  uint32_t virtualAddress{0};
};

[[nodiscard]] size_t resourceOffset(const ResourceRegion &region,
                                    const uint32_t relative,
                                    const size_t length, const size_t fileSize,
                                    const std::string &context) {
  if (relative > region.size || length > region.size - relative)
    throw Failure(context + " points outside its containing range");
  const size_t result = region.fileOffset + relative;
  if (result > fileSize || length > fileSize - result)
    throw Failure(context + " points outside the dll file");
  return result;
}

struct DirectoryEntry {
  uint32_t id{0};
  uint32_t target{0};
};

[[nodiscard]] std::vector<DirectoryEntry>
directoryEntries(const std::span<const uint8_t> data,
                 const ResourceRegion &region, const uint32_t relative,
                 const std::string &context) {
  const size_t headerOffset =
      resourceOffset(region, relative, 16U, data.size(), context);
  const uint16_t named = readAt<uint16_t>(data, headerOffset + 12U, context);
  const uint16_t identified =
      readAt<uint16_t>(data, headerOffset + 14U, context);
  const size_t count = static_cast<size_t>(named) + identified;
  const size_t bytes = count * 8U;
  const size_t entriesRelative = static_cast<size_t>(relative) + 16U;
  if (entriesRelative > UINT32_MAX)
    throw Failure(context + " entry offset is not representable");
  const size_t entriesOffset =
      resourceOffset(region, static_cast<uint32_t>(entriesRelative), bytes,
                     data.size(), context);
  std::vector<DirectoryEntry> result;
  result.reserve(count);
  for (size_t index = 0; index < count; ++index) {
    const size_t entry = entriesOffset + index * 8U;
    result.push_back({
        .id = readAt<uint32_t>(data, entry, context),
        .target = readAt<uint32_t>(data, entry + 4U, context),
    });
  }
  return result;
}

[[nodiscard]] ResourceRegion
findResourceRegion(const std::span<const uint8_t> data) {
  if (readAt<uint16_t>(data, 0, "dos header") != dosMagic)
    throw Failure("dos header magic number is incorrect");
  const int32_t signedPeOffset =
      static_cast<int32_t>(readAt<uint32_t>(data, 60U, "dos pe offset"));
  if (signedPeOffset < 0)
    throw Failure("dos pe offset is negative");
  const size_t peOffset = static_cast<size_t>(signedPeOffset);
  if (readAt<uint32_t>(data, peOffset, "pe header") != peSignature)
    throw Failure("pe header signature is incorrect");
  const uint16_t sectionCount =
      readAt<uint16_t>(data, peOffset + 6U, "pe section count");
  if (sectionCount == 0)
    throw Failure("pe file has no sections");
  const uint16_t optionalSize =
      readAt<uint16_t>(data, peOffset + 20U, "pe optional header size");
  const size_t optionalOffset = peOffset + 24U;
  if (optionalOffset > data.size() ||
      optionalSize > data.size() - optionalOffset)
    throw Failure("pe optional header is truncated");
  const uint16_t optionalMagic =
      readAt<uint16_t>(data, optionalOffset, "pe optional header");
  size_t numberOfDirectoriesOffset = 0U;
  size_t resourceDirectoryOffset = 0U;
  if (optionalMagic == pe32Magic) {
    numberOfDirectoriesOffset = 92U;
    resourceDirectoryOffset = 112U;
  } else if (optionalMagic == pe32PlusMagic) {
    numberOfDirectoriesOffset = 108U;
    resourceDirectoryOffset = 128U;
  } else {
    throw Failure("pe optional header is neither pe32 nor pe32+");
  }
  if (optionalSize < numberOfDirectoriesOffset + 4U ||
      optionalSize < resourceDirectoryOffset + 8U)
    throw Failure("pe optional header is too small for resources");
  if (readAt<uint32_t>(data, optionalOffset + numberOfDirectoriesOffset,
                       "pe data-directory count") < 3U)
    throw Failure("pe optional header declares no resource directory");
  const uint32_t resourceRva = readAt<uint32_t>(
      data, optionalOffset + resourceDirectoryOffset, "pe resource directory");
  const uint32_t resourceSize =
      readAt<uint32_t>(data, optionalOffset + resourceDirectoryOffset + 4U,
                       "pe resource directory");
  if (resourceRva == 0 || resourceSize == 0)
    throw Failure("pe resource directory is empty");

  const size_t sectionTable = optionalOffset + optionalSize;
  const size_t sectionBytes = static_cast<size_t>(sectionCount) * 40U;
  if (sectionTable > data.size() || sectionBytes > data.size() - sectionTable)
    throw Failure("pe section table is truncated");
  for (size_t index = 0; index < sectionCount; ++index) {
    const size_t section = sectionTable + index * 40U;
    const uint32_t virtualSize =
        readAt<uint32_t>(data, section + 8U, "pe section");
    const uint32_t virtualAddress =
        readAt<uint32_t>(data, section + 12U, "pe section");
    const uint32_t rawSize =
        readAt<uint32_t>(data, section + 16U, "pe section");
    const uint32_t rawOffset =
        readAt<uint32_t>(data, section + 20U, "pe section");
    const uint64_t virtualEnd =
        static_cast<uint64_t>(virtualAddress) + std::max(virtualSize, rawSize);
    if (resourceRva < virtualAddress || resourceRva >= virtualEnd)
      continue;
    const uint64_t relative =
        static_cast<uint64_t>(resourceRva) - virtualAddress;
    if (relative > rawSize || resourceSize > rawSize - relative)
      throw Failure("resource directory exceeds its raw pe section");
    const size_t fileOffset =
        static_cast<size_t>(rawOffset) + static_cast<size_t>(relative);
    if (fileOffset > data.size() || resourceSize > data.size() - fileOffset)
      throw Failure("resource directory points outside the dll file");
    return {
        .fileOffset = fileOffset,
        .size = resourceSize,
        .virtualAddress = resourceRva,
    };
  }
  throw Failure("unable to locate resource section");
}

[[nodiscard]] std::unordered_map<uint32_t, std::vector<uint8_t>>
parseResources(const std::span<const uint8_t> data) {
  const ResourceRegion region = findResourceRegion(data);
  const auto rootEntries =
      directoryEntries(data, region, 0U, "resource root directory");
  std::optional<uint32_t> dataDirectory;
  for (const DirectoryEntry &entry : rootEntries) {
    if ((entry.id & directoryFlag) != 0 || entry.id != resourceDataType)
      continue;
    if ((entry.target & directoryFlag) == 0)
      throw Failure("resource entry is not a directory");
    if (dataDirectory)
      throw Failure("dll contains duplicate resource directories");
    dataDirectory = entry.target & offsetMask;
  }
  if (!dataDirectory)
    throw Failure("dll contains no resource data");

  const auto resourceEntries =
      directoryEntries(data, region, *dataDirectory, "resource directory");
  std::unordered_map<uint32_t, std::vector<uint8_t>> resources;
  for (const DirectoryEntry &resourceEntry : resourceEntries) {
    if ((resourceEntry.id & directoryFlag) != 0)
      continue;
    if ((resourceEntry.target & directoryFlag) == 0)
      throw Failure("resource entry is not a directory");
    const uint32_t languageRelative = resourceEntry.target & offsetMask;
    const auto languageEntries = directoryEntries(
        data, region, languageRelative, "resource language directory");
    if (languageEntries.empty())
      throw Failure("resource language directory is empty");
    const DirectoryEntry *selectedLanguage = nullptr;
    for (const DirectoryEntry &language : languageEntries) {
      if ((language.target & directoryFlag) != 0)
        continue;
      if (!selectedLanguage || language.id == 0U)
        selectedLanguage = &language;
      if (language.id == 0U)
        break;
    }
    if (!selectedLanguage)
      throw Failure("resource language directory has no data entry");
    const uint32_t dataRelative = selectedLanguage->target & offsetMask;
    const size_t dataEntry = resourceOffset(region, dataRelative, 16U,
                                            data.size(), "resource data entry");
    const uint32_t payloadRva =
        readAt<uint32_t>(data, dataEntry, "resource data entry");
    const uint32_t payloadSize =
        readAt<uint32_t>(data, dataEntry + 4U, "resource data entry");
    if (payloadRva < region.virtualAddress)
      throw Failure("resource data precedes the resource section");
    const uint64_t payloadRelative =
        static_cast<uint64_t>(payloadRva) - region.virtualAddress;
    if (payloadRelative > region.size ||
        payloadSize > region.size - payloadRelative)
      throw Failure("resource data exceeds the resource section");
    const size_t payloadOffset =
        resourceOffset(region, static_cast<uint32_t>(payloadRelative),
                       payloadSize, data.size(), "resource payload");
    std::vector<uint8_t> payload(payloadSize);
    std::memcpy(payload.data(), data.data() + payloadOffset, payloadSize);
    if (!resources.emplace(resourceEntry.id, std::move(payload)).second)
      throw Failure("dll contains a duplicate numeric resource id");
  }
  if (resources.empty())
    throw Failure("dll contains no numeric resources");
  return resources;
}

[[nodiscard]] FileIdentity fileIdentity(const std::string &path) {
  struct stat status{};
  if (::stat(path.c_str(), &status) != 0)
    throw Failure("unable to stat the model dll");
  if (!S_ISREG(status.st_mode))
    throw Failure("model dll path is not a regular file");
  if (status.st_size <= 0 ||
      static_cast<uint64_t>(status.st_size) > maximumDllSize)
    throw Failure("model dll size is outside the supported range");
  return {
      .size = static_cast<uint64_t>(status.st_size),
      .modified = status.st_mtim.tv_sec,
      .modifiedNanos = status.st_mtim.tv_nsec,
      .inode = static_cast<int64_t>(status.st_ino),
  };
}

[[nodiscard]] std::shared_ptr<const Archive>
loadArchive(const std::string &path) {
  std::error_code error;
  std::filesystem::path normalized =
      std::filesystem::weakly_canonical(path, error);
  if (error) {
    error.clear();
    normalized = std::filesystem::absolute(path, error);
    if (error)
      normalized = path;
  }
  const std::string key = normalized.string();
  const FileIdentity before = fileIdentity(key);
  {
    const std::lock_guard lock(archiveMutex);
    const auto found = archives.find(key);
    if (found != archives.end() && found->second->identity == before)
      return found->second;
  }

  std::ifstream stream(key, std::ios::binary);
  if (!stream.is_open())
    throw Failure("unable to open the model dll");
  std::vector<uint8_t> data(before.size);
  if (!stream.read(reinterpret_cast<char *>(data.data()),
                   static_cast<std::streamsize>(data.size())))
    throw Failure("unable to read the model dll");
  if (stream.peek() != std::ifstream::traits_type::eof())
    throw Failure("model dll changed size while it was read");
  const FileIdentity after = fileIdentity(key);
  if (!(before == after))
    throw Failure("model dll changed while it was read");

  auto archive = std::make_shared<Archive>(Archive{
      .resources = parseResources(data),
      .identity = before,
      .key = std::to_string(before.inode) + "_" + std::to_string(before.size) +
             "_" + std::to_string(before.modified) + "_" +
             std::to_string(before.modifiedNanos),
  });
  const std::lock_guard lock(archiveMutex);
  archives.insert_or_assign(key, archive);
  return archive;
}

struct SpirvInfo {
  bool declaresFloat16{false};
  bool exactBindings{false};
};

enum class DescriptorKind : uint8_t {
  SampledImage,
  StorageImage,
  UniformBuffer,
  Sampler,
  Unsupported,
};

struct SpirvType {
  enum class Kind : uint8_t {
    Image,
    Sampler,
    Pointer,
    Other,
  } kind{Kind::Other};
  uint32_t storageClass{0};
  uint32_t pointee{0};
  uint32_t sampled{0};
};

struct SpirvVariable {
  uint32_t pointerType{0};
  uint32_t storageClass{0};
};

struct SpirvDecorations {
  std::optional<uint32_t> descriptorSet;
  std::optional<uint32_t> binding;
};

[[nodiscard]] DescriptorKind
descriptorKind(const SpirvVariable &variable,
               const std::unordered_map<uint32_t, SpirvType> &types) {
  const auto pointer = types.find(variable.pointerType);
  if (pointer == types.end() ||
      pointer->second.kind != SpirvType::Kind::Pointer)
    return DescriptorKind::Unsupported;
  if (variable.storageClass == storageUniform)
    return DescriptorKind::UniformBuffer;
  if (variable.storageClass != storageUniformConstant)
    return DescriptorKind::Unsupported;
  const auto pointee = types.find(pointer->second.pointee);
  if (pointee == types.end())
    return DescriptorKind::Unsupported;
  if (pointee->second.kind == SpirvType::Kind::Sampler)
    return DescriptorKind::Sampler;
  if (pointee->second.kind == SpirvType::Kind::Image) {
    if (pointee->second.sampled == 1U)
      return DescriptorKind::SampledImage;
    if (pointee->second.sampled == 2U)
      return DescriptorKind::StorageImage;
  }
  return DescriptorKind::Unsupported;
}

[[nodiscard]] ShaderContract contractOf(const ShaderSpec &spec) {
  return {
      .sampledImages = spec.sampledImages,
      .storageImages = spec.storageImages,
      .uniformBuffers = spec.uniformBuffers,
      .samplers = spec.samplers,
  };
}

[[nodiscard]] std::map<std::pair<uint32_t, uint32_t>, DescriptorKind>
requiredBindings(const ShaderContract &contract) {
  std::map<std::pair<uint32_t, uint32_t>, DescriptorKind> result;
  for (size_t index = 0; index < contract.uniformBuffers; ++index)
    result.emplace(std::pair{0U, static_cast<uint32_t>(index)},
                   DescriptorKind::UniformBuffer);
  for (size_t index = 0; index < contract.samplers; ++index)
    result.emplace(std::pair{0U, static_cast<uint32_t>(16U + index)},
                   DescriptorKind::Sampler);
  for (size_t index = 0; index < contract.sampledImages; ++index)
    result.emplace(std::pair{0U, static_cast<uint32_t>(32U + index)},
                   DescriptorKind::SampledImage);
  for (size_t index = 0; index < contract.storageImages; ++index)
    result.emplace(std::pair{0U, static_cast<uint32_t>(48U + index)},
                   DescriptorKind::StorageImage);
  return result;
}

SpirvInfo validateSpirv(const std::span<const uint8_t> data,
                        const ShaderContract &contract, const std::string &name,
                        const bool requireExact) {
  if (data.size() < 5U * sizeof(uint32_t) ||
      data.size() % sizeof(uint32_t) != 0U)
    throw Failure(name + " has an invalid spirv size");
  if (readWord(data, 0) != spirvMagic)
    throw Failure(name + " has invalid spirv magic");
  if (readWord(data, 3) == 0U || readWord(data, 4) != 0U)
    throw Failure(name + " has an invalid spirv header");

  std::unordered_map<uint32_t, SpirvType> types;
  std::unordered_map<uint32_t, SpirvVariable> variables;
  std::unordered_map<uint32_t, SpirvDecorations> decorations;
  SpirvInfo info;
  bool hasShaderCapability = false;
  bool hasComputeMain = false;
  const size_t totalWords = data.size() / sizeof(uint32_t);
  for (size_t offset = 5U; offset < totalWords;) {
    const uint32_t instruction = readWord(data, offset);
    const uint16_t count = static_cast<uint16_t>(instruction >> 16U);
    const uint16_t opcode = static_cast<uint16_t>(instruction & 0xffffU);
    if (count == 0U || count > totalWords - offset)
      throw Failure(name + " contains malformed spirv");
    if (opcode == opCapability && count >= 2U &&
        readWord(data, offset + 1U) == capabilityShader)
      hasShaderCapability = true;
    else if (opcode == opEntryPoint && count >= 4U &&
             readWord(data, offset + 1U) == executionModelCompute &&
             readSpirvString(data, offset + 3U, offset + count) == "main")
      hasComputeMain = true;
    else if (opcode == opTypeImage && count >= 9U)
      types.insert_or_assign(readWord(data, offset + 1U),
                             SpirvType{.kind = SpirvType::Kind::Image,
                                       .sampled = readWord(data, offset + 7U)});
    else if (opcode == opTypeSampler && count >= 2U)
      types.insert_or_assign(readWord(data, offset + 1U),
                             SpirvType{.kind = SpirvType::Kind::Sampler});
    else if (opcode == opTypePointer && count >= 4U)
      types.insert_or_assign(
          readWord(data, offset + 1U),
          SpirvType{.kind = SpirvType::Kind::Pointer,
                    .storageClass = readWord(data, offset + 2U),
                    .pointee = readWord(data, offset + 3U)});
    else if (opcode == opVariable && count >= 4U)
      variables.insert_or_assign(
          readWord(data, offset + 2U),
          SpirvVariable{.pointerType = readWord(data, offset + 1U),
                        .storageClass = readWord(data, offset + 3U)});
    else if (opcode == opDecorate && count >= 4U) {
      SpirvDecorations &target = decorations[readWord(data, offset + 1U)];
      const uint32_t decoration = readWord(data, offset + 2U);
      if (decoration == decorationBinding)
        target.binding = readWord(data, offset + 3U);
      else if (decoration == decorationDescriptorSet)
        target.descriptorSet = readWord(data, offset + 3U);
    } else if (opcode == 22U && count >= 3U) {
      info.declaresFloat16 =
          info.declaresFloat16 || readWord(data, offset + 2U) == 16U;
    }
    offset += count;
  }
  if (!hasShaderCapability || !hasComputeMain)
    throw Failure(name + " is not a spirv compute shader with main");

  std::map<std::pair<uint32_t, uint32_t>, DescriptorKind> actual;
  for (const auto &[id, variable] : variables) {
    const auto decorated = decorations.find(id);
    if (decorated == decorations.end() || !decorated->second.descriptorSet ||
        !decorated->second.binding)
      continue;
    const auto key =
        std::pair{*decorated->second.descriptorSet, *decorated->second.binding};
    if (!actual.emplace(key, descriptorKind(variable, types)).second)
      throw Failure(name + " declares a duplicate descriptor binding");
  }
  const auto expected = requiredBindings(contract);
  for (const auto &[binding, kind] : expected) {
    const auto found = actual.find(binding);
    if (found == actual.end())
      throw Failure(name + " is missing a required descriptor binding");
    if (found->second != kind)
      throw Failure(name + " has an incompatible descriptor binding");
  }
  info.exactBindings = actual == expected;
  if (requireExact && !info.exactBindings)
    throw Failure(name + " declares unexpected descriptor bindings");
  return info;
}

[[nodiscard]] std::span<const uint8_t> resourcePayload(const Archive &archive,
                                                       const uint32_t id) {
  const auto found = archive.resources.find(id);
  if (found == archive.resources.end())
    throw Failure("the model dll does not contain resource " +
                  std::to_string(id));
  return found->second;
}

void validateDxbcContainer(const std::span<const uint8_t> data,
                           const std::string &name) {
  if (data.size() < 32U || readAt<uint32_t>(data, 0, name) != fourccDxbc)
    throw Failure(name + " is not a dxbc container");
  const uint32_t declaredSize = readAt<uint32_t>(data, 24U, name);
  const uint32_t chunkCount = readAt<uint32_t>(data, 28U, name);
  if (declaredSize < 32U || declaredSize > data.size())
    throw Failure(name + " has an invalid dxbc container size");
  if (chunkCount == 0U || chunkCount > (declaredSize - 32U) / 4U)
    throw Failure(name + " has an invalid dxbc chunk count");
  const size_t headerEnd = 32U + static_cast<size_t>(chunkCount) * 4U;
  std::vector<std::pair<size_t, size_t>> ranges;
  ranges.reserve(chunkCount);
  bool hasComputeBytecode = false;
  for (uint32_t index = 0; index < chunkCount; ++index) {
    const uint32_t offset =
        readAt<uint32_t>(data, 32U + static_cast<size_t>(index) * 4U, name);
    if (offset < headerEnd || offset > declaredSize ||
        8U > declaredSize - offset)
      throw Failure(name + " has an invalid dxbc chunk offset");
    const uint32_t type = readAt<uint32_t>(data, offset, name);
    const uint32_t size = readAt<uint32_t>(data, offset + 4U, name);
    if (size > declaredSize - offset - 8U)
      throw Failure(name + " has a truncated dxbc chunk");
    ranges.emplace_back(offset, static_cast<size_t>(offset) + 8U + size);
    hasComputeBytecode =
        hasComputeBytecode || type == fourccShdr || type == fourccShex;
  }
  std::ranges::sort(ranges);
  for (size_t index = 1; index < ranges.size(); ++index)
    if (ranges[index].first < ranges[index - 1U].second)
      throw Failure(name + " has overlapping dxbc chunks");
  if (!hasComputeBytecode)
    throw Failure(name + " has no dxbc shader bytecode chunk");
}

void validateDxbcContract(const std::span<const uint8_t> data,
                          const ShaderContract &contract,
                          const std::string &name) {
  validateDxbcContainer(data, name);
  const uint32_t count = readAt<uint32_t>(data, 28U, name);
  std::optional<std::span<const uint8_t>> reflection;
  for (uint32_t index = 0; index < count; ++index) {
    const size_t offset =
        readAt<uint32_t>(data, 32U + static_cast<size_t>(index) * 4U, name);
    if (readAt<uint32_t>(data, offset, name) != fourccRdef)
      continue;
    if (reflection)
      throw Failure(name + " has ambiguous dxbc reflection");
    reflection =
        data.subspan(offset + 8U, readAt<uint32_t>(data, offset + 4U, name));
  }
  if (!reflection || reflection->size() < 28U)
    throw Failure(name + " lacks resource reflection");
  const auto rdef = *reflection;
  if (readAt<uint32_t>(rdef, 16U, name) != sm50Reflection)
    throw Failure(name + " has unsupported resource reflection");
  const size_t bindingCount = readAt<uint32_t>(rdef, 8U, name);
  const size_t bindingOffset = readAt<uint32_t>(rdef, 12U, name);
  if (bindingOffset < 28U || bindingOffset > rdef.size() ||
      bindingCount > (rdef.size() - bindingOffset) / 32U)
    throw Failure(name + " has truncated reflection bindings");

  std::set<std::pair<uint32_t, uint32_t>> expected;
  const auto add = [&expected](const uint32_t type, const size_t slots) {
    for (size_t index = 0; index < slots; ++index)
      expected.emplace(type, static_cast<uint32_t>(index));
  };
  add(0U, contract.uniformBuffers);
  add(2U, contract.sampledImages);
  add(3U, contract.samplers);
  add(4U, contract.storageImages);

  std::set<std::pair<uint32_t, uint32_t>> actual;
  for (size_t index = 0; index < bindingCount; ++index) {
    const size_t offset = bindingOffset + index * 32U;
    const uint32_t type = readAt<uint32_t>(rdef, offset + 4U, name);
    const uint32_t dimension = readAt<uint32_t>(rdef, offset + 12U, name);
    const uint32_t slot = readAt<uint32_t>(rdef, offset + 20U, name);
    const uint32_t slots = readAt<uint32_t>(rdef, offset + 24U, name);
    if (slots != 1U ||
        ((type == 2U || type == 4U)
             ? dimension != 4U
             : (type != 0U && type != 3U) || dimension != 0U) ||
        !actual.emplace(type, slot).second)
      throw Failure(name + " has incompatible resource bindings");
  }
  if (actual != expected)
    throw Failure(name + " has incompatible resource bindings");
}

void patchStorageFormat(std::vector<uint8_t> &data,
                        const uint32_t imageFormat) {
  if (data.size() < 5U * sizeof(uint32_t) ||
      data.size() % sizeof(uint32_t) != 0U)
    throw Failure("translated shader has an invalid spirv size");
  if (readWord(data, 0) != spirvMagic)
    throw Failure("translated shader has invalid spirv magic");

  const bool needsExtended = imageFormat == imageFormatR8;
  const size_t totalWords = data.size() / sizeof(uint32_t);
  bool hasExtended = false;
  bool patchedImage = false;
  size_t firstCapability = 0;
  for (size_t index = 5U; index < totalWords;) {
    const uint32_t instruction = readWord(data, index);
    const uint16_t count = static_cast<uint16_t>(instruction >> 16U);
    const uint16_t opcode = static_cast<uint16_t>(instruction & 0xffffU);
    if (count == 0U || count > totalWords - index)
      throw Failure("translated shader contains invalid spirv");
    if (opcode == opCapability && count >= 2U) {
      if (firstCapability == 0)
        firstCapability = index;
      const uint32_t capability = readWord(data, index + 1U);
      if (capability == capabilityStorageImageWriteWithoutFormat) {
        const uint32_t replacement = needsExtended
                                         ? capabilityStorageImageExtendedFormats
                                         : capabilityShader;
        writeWord(data, index + 1U, replacement);
        if (replacement == capabilityStorageImageExtendedFormats)
          hasExtended = true;
      } else if (capability == capabilityStorageImageExtendedFormats)
        hasExtended = true;
    }
    if (opcode == opTypeImage && count >= 9U &&
        readWord(data, index + 7U) == 2U) {
      writeWord(data, index + 8U, imageFormat);
      patchedImage = true;
    }
    index += count;
  }
  if (!patchedImage)
    throw Failure("translated shader has no storage image");
  if (needsExtended && !hasExtended) {
    if (firstCapability == 0)
      throw Failure("translated shader declares no capabilities");
    std::vector<uint8_t> extended(
        data.begin(),
        data.begin() + static_cast<std::ptrdiff_t>(firstCapability * 4U));
    const uint32_t header = (2U << 16U) | opCapability;
    extended.resize(firstCapability * 4U + 8U);
    std::memcpy(extended.data() + firstCapability * 4U, &header,
                sizeof(header));
    const uint32_t capability = capabilityStorageImageExtendedFormats;
    std::memcpy(extended.data() + firstCapability * 4U + 4U, &capability,
                sizeof(capability));
    extended.insert(extended.end(),
                    data.begin() +
                        static_cast<std::ptrdiff_t>(firstCapability * 4U),
                    data.end());
    data = std::move(extended);
  }
}

struct ShaderCode {
  const void *code{nullptr};
  size_t size{0};
};

struct DescriptorBinding {
  uint32_t set;
  uint32_t binding;
  uint32_t count;
};

enum class BindingFlags : uint32_t {
  Empty = 0,
  Buffer = 0x1,
  Image = 0x2,
};

struct ResourceBinding {
  int32_t type;
  uint32_t registerSpace;
  uint32_t registerIndex;
  int32_t visibility;
  uint32_t flags;
  DescriptorBinding binding;
};

struct InterfaceInfo {
  int32_t type;
  const void *next;
  const ResourceBinding *bindings;
  uint32_t bindingCount;
  const void *pushConstantBuffers;
  uint32_t pushConstantBufferCount;
  const void *combinedSamplers;
  uint32_t combinedSamplerCount;
  const void *uavCounters;
  uint32_t uavCounterCount;
};

struct SpirvTargetInfo {
  int32_t type;
  const void *next;
  const char *entryPoint;
  int32_t environment;
  const void *extensions;
  uint32_t extensionCount;
  const void *parameters;
  uint32_t parameterCount;
  bool dualSourceBlending;
  const uint32_t *outputSwizzles;
  uint32_t outputSwizzleCount;
};

struct CompileInfo {
  int32_t type;
  const void *next;
  ShaderCode source;
  int32_t sourceType;
  int32_t targetType;
  const void *options;
  uint32_t optionCount;
  int32_t logLevel;
  const char *sourceName;
};

constexpr int32_t structureCompileInfo = 0;
constexpr int32_t structureInterfaceInfo = 1;
constexpr int32_t structureSpirvTargetInfo = 4;
constexpr int32_t sourceDxbcTpf = 1;
constexpr int32_t targetSpirvBinary = 1;
constexpr int32_t logWarning = 2;
constexpr int32_t descriptorSrv = 0;
constexpr int32_t descriptorUav = 1;
constexpr int32_t descriptorCbv = 2;
constexpr int32_t descriptorSampler = 3;
constexpr int32_t visibilityCompute = 1000000000;
constexpr int32_t environmentVulkan10 = 2;

using CompileFunction = int (*)(const CompileInfo *, ShaderCode *, char **);
using FreeCodeFunction = void (*)(ShaderCode *);
using FreeMessagesFunction = void (*)(char *);

struct Translator {
  void *library{nullptr};
  CompileFunction compile{nullptr};
  FreeCodeFunction freeCode{nullptr};
  FreeMessagesFunction freeMessages{nullptr};
  std::string path;
};

[[nodiscard]] void *loadLibrary(const std::string &path) {
  return dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
}

[[nodiscard]] Translator loadTranslator() {
  std::vector<std::string> candidates;
  if (const char *configured = std::getenv("UNIFG_VKD3D_SHADER_PATH");
      configured && *configured != '\0')
    candidates.emplace_back(configured);
  candidates.emplace_back("libvkd3d-shader.so.1");

  std::string lastError;
  for (const std::string &candidate : candidates) {
    void *handle = loadLibrary(candidate);
    if (!handle) {
      if (const char *error = dlerror())
        lastError = error;
      continue;
    }
    const auto compile = reinterpret_cast<CompileFunction>(
        dlsym(handle, "vkd3d_shader_compile"));
    const auto freeCode = reinterpret_cast<FreeCodeFunction>(
        dlsym(handle, "vkd3d_shader_free_shader_code"));
    const auto freeMessages = reinterpret_cast<FreeMessagesFunction>(
        dlsym(handle, "vkd3d_shader_free_messages"));
    if (!compile || !freeCode || !freeMessages) {
      dlclose(handle);
      lastError = "vkd3d-shader symbols are missing";
      continue;
    }
    return {
        .library = handle,
        .compile = compile,
        .freeCode = freeCode,
        .freeMessages = freeMessages,
        .path = candidate,
    };
  }
  throw Failure("unable to load libvkd3d-shader.so.1 for model "
                "translation" +
                (lastError.empty() ? std::string{} : ": " + lastError));
}

void closeTranslator(const Translator &translator) {
  if (translator.library)
    dlclose(translator.library);
}

struct CodeOwner {
  ShaderCode code{};
  FreeCodeFunction freeCode{};

  ~CodeOwner() {
    if (code.code && freeCode)
      freeCode(&code);
  }
};

struct MessageOwner {
  char *data{};
  FreeMessagesFunction freeMessages{};

  ~MessageOwner() {
    if (data && freeMessages)
      freeMessages(data);
  }
};

[[nodiscard]] ResourceBinding resourceBinding(const int32_t type,
                                              const uint32_t source,
                                              const uint32_t destination,
                                              const bool image) {
  return {
      .type = type,
      .registerSpace = 0,
      .registerIndex = source,
      .visibility = visibilityCompute,
      .flags = image ? static_cast<uint32_t>(BindingFlags::Image)
               : type == descriptorCbv
                   ? static_cast<uint32_t>(BindingFlags::Buffer)
                   : static_cast<uint32_t>(BindingFlags::Empty),
      .binding = {.set = 0, .binding = destination, .count = 1},
  };
}

[[nodiscard]] std::vector<uint8_t>
translate(const Translator &translator, const std::span<const uint8_t> dxbc,
          const ShaderContract &contract, const std::string &name) {
  std::vector<ResourceBinding> bindings;
  bindings.reserve(contract.sampledImages + contract.storageImages +
                   contract.samplers + contract.uniformBuffers);
  for (uint32_t index = 0; index < contract.uniformBuffers; ++index)
    bindings.push_back(resourceBinding(descriptorCbv, index, index, false));
  for (uint32_t index = 0; index < contract.samplers; ++index)
    bindings.push_back(
        resourceBinding(descriptorSampler, index, 16U + index, false));
  for (uint32_t index = 0; index < contract.sampledImages; ++index)
    bindings.push_back(
        resourceBinding(descriptorSrv, index, 32U + index, true));
  for (uint32_t index = 0; index < contract.storageImages; ++index)
    bindings.push_back(
        resourceBinding(descriptorUav, index, 48U + index, true));

  const SpirvTargetInfo target{
      .type = structureSpirvTargetInfo,
      .next = nullptr,
      .entryPoint = nullptr,
      .environment = environmentVulkan10,
  };
  const InterfaceInfo interfaceInfo{
      .type = structureInterfaceInfo,
      .next = &target,
      .bindings = bindings.data(),
      .bindingCount = static_cast<uint32_t>(bindings.size()),
  };
  const CompileInfo compileInfo{
      .type = structureCompileInfo,
      .next = &interfaceInfo,
      .source = {.code = dxbc.data(), .size = dxbc.size()},
      .sourceType = sourceDxbcTpf,
      .targetType = targetSpirvBinary,
      .options = nullptr,
      .optionCount = 0,
      .logLevel = logWarning,
      .sourceName = name.c_str(),
  };

  CodeOwner output{.freeCode = translator.freeCode};
  MessageOwner messages{.freeMessages = translator.freeMessages};
  const int result =
      translator.compile(&compileInfo, &output.code, &messages.data);
  const std::string diagnostic =
      messages.data ? std::string(messages.data) : std::string{};
  if (result != 0 || !output.code.code || output.code.size == 0)
    throw Failure("vkd3d-shader failed to translate " + name +
                  (diagnostic.empty() ? std::string{} : ": " + diagnostic));

  std::vector<uint8_t> spirv(output.code.size);
  std::memcpy(spirv.data(), output.code.code, output.code.size);
  return spirv;
}

[[nodiscard]] const ShaderSpec &findSpec(const uint32_t logicalId,
                                         const Model model) {
  const auto specs = shaderSpecs(model);
  const auto found =
      std::ranges::find(specs, logicalId, &ShaderSpec::logicalId);
  if (found == specs.end())
    throw Failure("unknown LSFG shader contract: " + std::to_string(logicalId));
  return *found;
}

void validateTable(const Archive &archive, const Table &table) {
  const auto validate = [&](const ShaderSpec &spec,
                            const int64_t performanceOffset) {
    const uint32_t id = static_cast<uint32_t>(spec.logicalId + table.offset +
                                              performanceOffset);
    const auto payload = resourcePayload(archive, id);
    const std::string name = "LSFG resource " + std::to_string(id);
    if (table.container == Container::Spirv) {
      validateSpirv(payload, contractOf(spec), name, false);
      if (payload.size() >= 4U &&
          readAt<uint32_t>(payload, 0, name) != spirvMagic)
        throw Failure(name + " is not a spirv module");
    } else {
      validateDxbcContract(payload, contractOf(spec), name);
    }
  };
  for (const ShaderSpec &spec : qualitySpecs)
    validate(spec, 0);
  for (const ShaderSpec &spec : performanceSpecs)
    validate(spec, performanceIdOffset);
}

[[nodiscard]] std::optional<Table> attemptTable(const Archive &archive,
                                                const int64_t offset,
                                                const Container container,
                                                const Precision precision) {
  if (container == Container::Dxbc && precision == Precision::Fp16)
    return std::nullopt;
  const uint32_t anchor = static_cast<uint32_t>(qualityAnchorLogical + offset);
  const auto probe = archive.resources.find(anchor);
  if (probe == archive.resources.end())
    return std::nullopt;
  const bool isSpirv =
      probe->second.size() >= 4U &&
      readAt<uint32_t>(probe->second, 0, "resource") == spirvMagic;
  const bool isDxbc =
      probe->second.size() >= 4U &&
      readAt<uint32_t>(probe->second, 0, "resource") == fourccDxbc;
  if ((container == Container::Spirv && !isSpirv) ||
      (container == Container::Dxbc && !isDxbc))
    return std::nullopt;
  try {
    validateTable(archive, Table{
                               .offset = offset,
                               .container = container,
                           });
  } catch (const Failure &) {
    return std::nullopt;
  }
  return Table{.offset = offset, .container = container};
}

[[nodiscard]] Table findTable(const Archive &archive,
                              const Precision precision) {
  std::vector<std::pair<int64_t, Container>> preferred;
  if (precision == Precision::Fp16) {
    preferred.emplace_back(canonicalSpirvFp16Offset, Container::Spirv);
  } else {
    preferred.emplace_back(canonicalSpirvFp32Offset, Container::Spirv);
    preferred.emplace_back(canonicalDxbcOffset, Container::Dxbc);
  }
  for (const auto &[offset, container] : preferred) {
    const auto found = attemptTable(archive, offset, container, precision);
    if (found)
      return *found;
  }

  std::vector<int64_t> discovered;
  for (const auto &[id, payload] : archive.resources) {
    const int64_t offset = static_cast<int64_t>(id) - qualityAnchorLogical;
    if (std::ranges::find(preferred, offset,
                          &std::pair<int64_t, Container>::first) !=
        preferred.end())
      continue;
    discovered.push_back(offset);
  }
  std::ranges::sort(discovered);
  std::optional<Table> unique;
  for (const int64_t offset : discovered) {
    const uint32_t anchor =
        static_cast<uint32_t>(qualityAnchorLogical + offset);
    const auto probe = archive.resources.find(anchor);
    if (probe == archive.resources.end() || probe->second.size() < 4U)
      continue;
    const uint32_t magic = readAt<uint32_t>(probe->second, 0, "resource");
    const Container container = magic == spirvMagic   ? Container::Spirv
                                : magic == fourccDxbc ? Container::Dxbc
                                                      : Container::Spirv;
    const auto found = attemptTable(archive, offset, container, precision);
    if (!found)
      continue;
    if (unique && unique->offset != found->offset)
      throw Failure("the model dll contains multiple supported LSFG "
                    "resource tables");
    unique = found;
  }
  if (!unique) {
    throw Failure(precision == Precision::Fp16
                      ? "the model dll has no fp16 LSFG shaders"
                      : "the model dll does not contain a supported LSFG "
                        "resource table");
  }
  return *unique;
}

[[nodiscard]] uint32_t storageImageFormat(const uint32_t logicalId) {
  if (logicalId == 255U || logicalId == 279U)
    return imageFormatR8;
  if (logicalId == 262U || logicalId == 266U || logicalId == 274U)
    return imageFormatRgba16f;
  return imageFormatRgba8;
}

[[nodiscard]] std::vector<uint8_t> cachedTranslation(
    const Archive &archive, const Table &table, const uint32_t logicalId,
    const bool performance, const ShaderContract &contract,
    const std::span<const uint8_t> dxbc, const std::string &name) {
  const std::string key =
      archive.key + ":" +
      std::to_string(logicalId + table.offset +
                     (performance ? performanceIdOffset : 0));
  {
    const std::lock_guard lock(translationMutex);
    const auto found = translations.find(key);
    if (found != translations.end())
      return found->second;
  }
  const Translator translator = loadTranslator();
  std::vector<uint8_t> spirv;
  try {
    spirv = translate(translator, dxbc, contract, name);
  } catch (...) {
    closeTranslator(translator);
    throw;
  }
  closeTranslator(translator);
  const std::lock_guard lock(translationMutex);
  translations.insert_or_assign(key, spirv);
  return spirv;
}

[[nodiscard]] LoadedShader
loadShader(const Archive &archive, const Table &table, const uint32_t logicalId,
           const bool performance, const Model model,
           const std::optional<uint32_t> forcedFormat,
           const bool requireExact) {
  const ShaderSpec &spec = findSpec(logicalId, model);
  const ShaderContract contract = contractOf(spec);
  const uint32_t id = static_cast<uint32_t>(
      logicalId + table.offset + (performance ? performanceIdOffset : 0));
  const auto payload = resourcePayload(archive, id);
  const std::string name = "LSFG shader " + std::to_string(logicalId);

  std::vector<uint8_t> spirv;
  if (table.container == Container::Dxbc) {
    validateDxbcContainer(payload, name);
    spirv = cachedTranslation(archive, table, logicalId, performance, contract,
                              payload, name);
  } else {
    spirv.assign(payload.begin(), payload.end());
  }
  if (forcedFormat) {
    patchStorageFormat(spirv, *forcedFormat);
    validateSpirv(spirv, contract, name, requireExact);
    return {.spirv = std::move(spirv), .contract = contract};
  }
  validateSpirv(spirv, contract, name, requireExact);
  return {.spirv = std::move(spirv), .contract = contract};
}
} // namespace

std::span<const ShaderSpec> shaderSpecs(const Model model) {
  return model == Model::Quality
             ? std::span<const ShaderSpec>{qualitySpecs}
             : std::span<const ShaderSpec>{performanceSpecs};
}

void validateModel(const std::string &dll, const Precision precision) {
  const auto archive = loadArchive(dll);
  const Table table = findTable(*archive, precision);
  log("model dll inspected: container=" +
      std::string(table.container == Container::Spirv ? "spirv" : "dxbc") +
      " offset=" + std::to_string(table.offset) +
      " resources=" + std::to_string(archive->resources.size()));
}

ModelShaders loadModelShaders(const std::string &dll, const Model model,
                              const Precision precision) {
  const auto archive = loadArchive(dll);
  const Table table = findTable(*archive, precision);
  const bool patchedAll = table.container == Container::Dxbc;
  const bool requireExact = table.container == Container::Dxbc;
  const bool performance = model == Model::Performance;

  ModelShaders shaders;
  shaders.mipmaps = loadShader(
      *archive, table, 255U, false, Model::Quality,
      patchedAll ? std::optional<uint32_t>(imageFormatR8) : std::nullopt,
      requireExact);
  const auto generateSource = loadShader(*archive, table, 256U, false,
                                         Model::Quality, std::nullopt, false);
  {
    std::vector<uint8_t> sdr = generateSource.spirv;
    patchStorageFormat(sdr, imageFormatRgba8);
    validateSpirv(sdr, generateSource.contract, "LSFG shader 256",
                  requireExact);
    shaders.generate = {
        .spirv = std::move(sdr),
        .contract = generateSource.contract,
    };
    std::vector<uint8_t> hdr = generateSource.spirv;
    patchStorageFormat(hdr, imageFormatRgba16f);
    validateSpirv(hdr, generateSource.contract, "LSFG shader 256",
                  requireExact);
    shaders.generateHdr = {
        .spirv = std::move(hdr),
        .contract = generateSource.contract,
    };
  }

  constexpr std::array alphaLogical{267U, 268U, 269U, 270U};
  constexpr std::array betaLogical{275U, 276U, 277U, 278U, 279U};
  constexpr std::array gammaLogical{257U, 259U, 260U, 261U, 262U};
  constexpr std::array deltaLogical{257U, 263U, 264U, 265U, 266U,
                                    258U, 271U, 272U, 273U, 274U};

  const auto load = [&](const uint32_t logicalId) {
    const std::optional<uint32_t> format =
        patchedAll ? std::optional<uint32_t>(storageImageFormat(logicalId))
                   : std::nullopt;
    return loadShader(*archive, table, logicalId, performance, model, format,
                      requireExact);
  };
  for (size_t index = 0; index < alphaLogical.size(); ++index)
    shaders.alpha.at(index) = load(alphaLogical.at(index));
  for (size_t index = 0; index < betaLogical.size(); ++index)
    shaders.beta.at(index) = load(betaLogical.at(index));
  for (size_t index = 0; index < gammaLogical.size(); ++index)
    shaders.gamma.at(index) = load(gammaLogical.at(index));
  for (size_t index = 0; index < deltaLogical.size(); ++index)
    shaders.delta.at(index) = load(deltaLogical.at(index));

  log("model shaders loaded: precision=" +
      std::string(precision == Precision::Fp16 ? "fp16" : "fp32") +
      " model=" + std::string(performance ? "performance" : "quality"));
  return shaders;
}

} // namespace unifg

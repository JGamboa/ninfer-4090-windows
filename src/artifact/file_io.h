// Derived from sybrix/qwen3.8-flash-next-ninfer@a2fd69b (Apache-2.0): src/artifact/file_io.h.
// Changes: MappedRegion and InputFile::map as in the source; the file's Windows handle members
// are kept; the Windows implementation of map() is new (file_io.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>

namespace ninfer::artifact {

// Read-only shared mapping of a byte range. Pages come from the page cache on demand, so a
// mapping larger than free RAM stays evictable. The range need not be aligned to the system
// mapping granularity; data() points at its first byte.
class MappedRegion {
public:
    MappedRegion() = default;
    MappedRegion(void* mapping, std::size_t length, const std::byte* data, std::uint64_t bytes)
        : mapping_(mapping), length_(length), data_(data), bytes_(bytes) {}
    ~MappedRegion();
    MappedRegion(MappedRegion&& other) noexcept;
    MappedRegion& operator=(MappedRegion&& other) noexcept;
    MappedRegion(const MappedRegion&)            = delete;
    MappedRegion& operator=(const MappedRegion&) = delete;

    [[nodiscard]] const std::byte* data() const noexcept { return data_; }
    [[nodiscard]] std::uint64_t bytes() const noexcept { return bytes_; }

private:
    void release() noexcept;

    void* mapping_         = nullptr;
    std::size_t length_    = 0;
    const std::byte* data_ = nullptr;
    std::uint64_t bytes_   = 0;
};

// Byte range of a mapped region, for prefetch_pages.
struct PrefetchRange {
    const void* address = nullptr;
    std::size_t bytes   = 0;
};

// Asks the OS to bring the pages under `ranges` of file mappings into memory without waiting for
// them: all ranges are queued at once, so a set of scattered rows costs one storage round trip
// instead of one per row. Purely a hint (PrefetchVirtualMemory on Windows, madvise(MADV_WILLNEED)
// elsewhere); failures are ignored and the first real access then faults the page in.
void prefetch_pages(std::span<const PrefetchRange> ranges) noexcept;

// Direct reads require aligned offsets and buffers. A short final direct block is allowed;
// read_exact always requires the complete requested byte range.
class InputFile {
public:
    explicit InputFile(std::filesystem::path path);
    ~InputFile();
    InputFile(const InputFile&)            = delete;
    InputFile& operator=(const InputFile&) = delete;

    [[nodiscard]] std::uint64_t bytes() const noexcept { return bytes_; }

    void read_exact(std::uint64_t offset, std::span<std::byte> destination) const;
    [[nodiscard]] std::size_t read_direct(std::uint64_t offset,
                                          std::span<std::byte> destination) const;
    // Maps [offset, offset + bytes) of the file read-only; the range must lie within the file.
    [[nodiscard]] MappedRegion map(std::uint64_t offset, std::uint64_t bytes) const;

private:
    std::filesystem::path path_;
#ifdef _WIN32
    // Real type is HANDLE (== void*); kept as void* here so this header does not need
    // <windows.h>. nullptr means "not open"; a Win32 HANDLE is never nullptr on success.
    void* handle_                = nullptr;
    mutable void* direct_handle_ = nullptr;
#else
    int fd_                = -1;
    mutable int direct_fd_ = -1;
#endif
    std::uint64_t bytes_ = 0;
};

} // namespace ninfer::artifact

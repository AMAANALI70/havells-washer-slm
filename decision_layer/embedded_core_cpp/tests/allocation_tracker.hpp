#pragma once

// MinGW GCC 6 / 32-bit Itanium ABI allocation probes. The executable links
// libstdc++ and libgcc statically and GNU ld wraps the four allocation and four
// deallocation symbols. Wrappers forward the original operation to the real
// operator after adding/removing an aligned private header; ownership therefore
// remains with the original C++ runtime allocator.
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>

namespace allocation_tracker {

union Header {
  struct Fields { std::size_t requested; std::uint32_t epoch; } fields;
  std::max_align_t alignment;
};

struct Stats {
  std::uint64_t allocations;
  std::uint64_t deallocations;
  std::uint64_t gross_bytes;
  std::uint64_t freed_bytes;
  std::uint64_t current_live_bytes;
  std::uint64_t peak_live_bytes;
  std::uint64_t largest_allocation;
  std::uint64_t wrapper_header_bytes_live;
  std::uint64_t peak_wrapper_header_bytes_live;
  std::uint64_t gross_wrapper_header_bytes;
  std::uint64_t peak_live_forwarded_bytes;
  std::uint64_t live_at_epoch_start_bytes;
  std::uint64_t peak_total_live_bytes;
  std::uint64_t total_live_at_snapshot_bytes;
  std::uint64_t histogram[9];
};

static bool enabled = false;
static std::uint32_t epoch = 0;
static Stats stats = {};
static std::uint64_t global_live_bytes = 0;
static std::uint64_t global_wrapper_header_bytes_live = 0;

inline void begin() {
  ++epoch;
  if (epoch == 0) ++epoch;
  stats = Stats();
  stats.live_at_epoch_start_bytes = global_live_bytes;
  stats.peak_total_live_bytes = global_live_bytes;
  enabled = true;
}

inline Stats snapshot() {
  Stats result = stats;
  result.total_live_at_snapshot_bytes = global_live_bytes;
  return result;
}
inline void end() { enabled = false; }

inline void recordAllocation(Header* header, std::size_t size) {
  header->fields.requested = size;
  header->fields.epoch = enabled ? epoch : 0;
  global_live_bytes += size;
  global_wrapper_header_bytes_live += sizeof(Header);
  if (!enabled) return;
  ++stats.allocations;
  stats.gross_bytes += size;
  stats.gross_wrapper_header_bytes += sizeof(Header);
  stats.current_live_bytes += size;
  stats.wrapper_header_bytes_live += sizeof(Header);
  if (stats.current_live_bytes > stats.peak_live_bytes)
    stats.peak_live_bytes = stats.current_live_bytes;
  if (global_live_bytes > stats.peak_total_live_bytes)
    stats.peak_total_live_bytes = global_live_bytes;
  if (stats.wrapper_header_bytes_live > stats.peak_wrapper_header_bytes_live)
    stats.peak_wrapper_header_bytes_live = stats.wrapper_header_bytes_live;
  const std::uint64_t forwarded_live = stats.current_live_bytes + stats.wrapper_header_bytes_live;
  if (forwarded_live > stats.peak_live_forwarded_bytes)
    stats.peak_live_forwarded_bytes = forwarded_live;
  if (size > stats.largest_allocation) stats.largest_allocation = size;
  const std::size_t limits[] = {16, 32, 64, 128, 256, 512, 1024, 4096};
  std::size_t bin = 0;
  while (bin < 8 && size > limits[bin]) ++bin;
  ++stats.histogram[bin];
}

inline void recordFree(Header* header) {
  global_live_bytes -= header->fields.requested;
  global_wrapper_header_bytes_live -= sizeof(Header);
  if (!enabled || header->fields.epoch != epoch) return;
  ++stats.deallocations;
  stats.freed_bytes += header->fields.requested;
  stats.current_live_bytes -= header->fields.requested;
  stats.wrapper_header_bytes_live -= sizeof(Header);
}

}  // namespace allocation_tracker

extern "C" {
void* __real__Znwj(unsigned int);
void* __real__Znaj(unsigned int);
void* __real__ZnwjRKSt9nothrow_t(unsigned int, const std::nothrow_t&);
void* __real__ZnajRKSt9nothrow_t(unsigned int, const std::nothrow_t&);
void __real__ZdlPv(void*);
void __real__ZdaPv(void*);
void __real__ZdlPvRKSt9nothrow_t(void*, const std::nothrow_t&);
void __real__ZdaPvRKSt9nothrow_t(void*, const std::nothrow_t&);
void __real__ZdlPvj(void*, unsigned int);
void __real__ZdaPvj(void*, unsigned int);

void* __wrap__Znwj(unsigned int size) {
  if (size > (std::numeric_limits<unsigned int>::max)() - sizeof(allocation_tracker::Header))
    throw std::bad_alloc();
  allocation_tracker::Header* header = static_cast<allocation_tracker::Header*>(
      __real__Znwj(size + static_cast<unsigned int>(sizeof(allocation_tracker::Header))));
  allocation_tracker::recordAllocation(header, size);
  return header + 1;
}

void* __wrap__Znaj(unsigned int size) {
  if (size > (std::numeric_limits<unsigned int>::max)() - sizeof(allocation_tracker::Header))
    throw std::bad_alloc();
  allocation_tracker::Header* header = static_cast<allocation_tracker::Header*>(
      __real__Znaj(size + static_cast<unsigned int>(sizeof(allocation_tracker::Header))));
  allocation_tracker::recordAllocation(header, size);
  return header + 1;
}

void* __wrap__ZnwjRKSt9nothrow_t(unsigned int size, const std::nothrow_t&) noexcept {
  try { return __wrap__Znwj(size); } catch (...) { return 0; }
}

void* __wrap__ZnajRKSt9nothrow_t(unsigned int size, const std::nothrow_t&) noexcept {
  try { return __wrap__Znaj(size); } catch (...) { return 0; }
}

void __wrap__ZdlPv(void* pointer) {
  if (!pointer) return;
  allocation_tracker::Header* header = static_cast<allocation_tracker::Header*>(pointer) - 1;
  allocation_tracker::recordFree(header);
  __real__ZdlPv(header);
}

void __wrap__ZdaPv(void* pointer) {
  if (!pointer) return;
  allocation_tracker::Header* header = static_cast<allocation_tracker::Header*>(pointer) - 1;
  allocation_tracker::recordFree(header);
  __real__ZdaPv(header);
}

void __wrap__ZdlPvRKSt9nothrow_t(void* pointer, const std::nothrow_t&) {
  __wrap__ZdlPv(pointer);
}

void __wrap__ZdaPvRKSt9nothrow_t(void* pointer, const std::nothrow_t&) {
  __wrap__ZdaPv(pointer);
}

void __wrap__ZdlPvj(void* pointer, unsigned int) { __wrap__ZdlPv(pointer); }
void __wrap__ZdaPvj(void* pointer, unsigned int) { __wrap__ZdaPv(pointer); }
}  // extern "C"

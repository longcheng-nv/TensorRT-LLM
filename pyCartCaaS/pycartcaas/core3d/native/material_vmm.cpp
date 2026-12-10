// CUDA driver-backed segments for a process-local PyTorch material memory pool.
#include <cuda.h>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace {
struct Region {
  CUcontext context;
  std::size_t bytes;
  bool mapped;
  bool compressible;
};
std::mutex lock;
std::unordered_map<CUdeviceptr, Region> regions;
std::atomic<std::uint64_t> counts[2][4]{};

void* allocate(std::size_t bytes, int device, bool compress) noexcept {
  CUcontext context = nullptr;
  CUdeviceptr ptr = 0;
  CUmemGenericAllocationHandle handle{};
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location = {CU_MEM_LOCATION_TYPE_DEVICE, device};
  prop.allocFlags.compressionType = compress ? CU_MEM_ALLOCATION_COMP_GENERIC : CU_MEM_ALLOCATION_COMP_NONE;
  if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || !context || !bytes) return nullptr;

  std::size_t granularity = 0;
  std::size_t rounded = bytes;
  bool reserved = false, created = false, mapped = false, acknowledged = false;
  if (cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS
      && granularity && bytes <= SIZE_MAX - (granularity - 1)) {
    rounded = (bytes + granularity - 1) / granularity * granularity;
    reserved = cuMemAddressReserve(&ptr, rounded, 0, 0, 0) == CUDA_SUCCESS;
    created = reserved && cuMemCreate(&handle, rounded, &prop, 0) == CUDA_SUCCESS;
    CUmemAllocationProp actual{};
    if (created && cuMemGetAllocationPropertiesFromHandle(&actual, handle) == CUDA_SUCCESS) {
      acknowledged = actual.allocFlags.compressionType == CU_MEM_ALLOCATION_COMP_GENERIC;
      mapped = cuMemMap(ptr, rounded, 0, handle, 0) == CUDA_SUCCESS;
    }
    if (created) cuMemRelease(handle);
    if (mapped) {
      CUmemAccessDesc access{prop.location, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
      if (cuMemSetAccess(ptr, rounded, &access, 1) != CUDA_SUCCESS) {
        cuMemUnmap(ptr, rounded);
        mapped = false;
      }
    }
  }
  if (!mapped) {
    if (reserved) cuMemAddressFree(ptr, rounded);
    ptr = 0;
    if (cuMemAlloc(&ptr, bytes) != CUDA_SUCCESS) return nullptr;
    rounded = bytes;
  }
  try {
    std::lock_guard<std::mutex> g(lock);
    regions.emplace(ptr, Region{context, rounded, mapped, mapped && acknowledged});
  } catch (...) {
    if (mapped) { cuMemUnmap(ptr, rounded); cuMemAddressFree(ptr, rounded); }
    else cuMemFree(ptr);
    return nullptr;
  }
  counts[compress][0]++;
  counts[compress][1] += rounded;
  if (mapped && acknowledged) counts[compress][2] += rounded;
  if (!mapped) counts[compress][3] += rounded;
  return reinterpret_cast<void*>(ptr);
}
}

extern "C" void* pcc_material_plain(std::size_t n, int device, CUstream) {
  return allocate(n, device, false);
}
extern "C" void* pcc_material_compressed(std::size_t n, int device, CUstream) {
  return allocate(n, device, true);
}
extern "C" void pcc_material_free(void* address, std::size_t, int, CUstream) {
  CUdeviceptr ptr = reinterpret_cast<CUdeviceptr>(address);
  Region r{};
  {
    std::lock_guard<std::mutex> g(lock);
    auto it = regions.find(ptr);
    if (it == regions.end()) return;
    r = it->second;
    regions.erase(it);
  }
  if (cuCtxPushCurrent(r.context) != CUDA_SUCCESS) return;
  if (r.mapped) {
    // The caching allocator has retired recorded secondary streams. As with
    // cuMemFree, wait for outstanding work before removing the final mapping.
    if (cuCtxSynchronize() == CUDA_SUCCESS) {
      cuMemUnmap(ptr, r.bytes);
      cuMemAddressFree(ptr, r.bytes);
    }
  } else cuMemFree(ptr);
  CUcontext previous;
  cuCtxPopCurrent(&previous);
}
extern "C" std::uint64_t pcc_material_stat(int mode, int stat) {
  return (mode >= 0 && mode < 2 && stat >= 0 && stat < 4) ? counts[mode][stat].load() : 0;
}
extern "C" int pcc_material_supported(int device, int compressed) {
  int attr = 0;
  auto key = compressed ? CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED
                        : CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED;
  return cuDeviceGetAttribute(&attr, key, device) == CUDA_SUCCESS ? attr : 0;
}

extern "C" int pcc_material_kind(void* address) {
  auto ptr = reinterpret_cast<CUdeviceptr>(address);
  std::lock_guard<std::mutex> g(lock);
  for (const auto& record : regions) {
    if (ptr >= record.first && ptr - record.first < record.second.bytes)
      return record.second.compressible ? 2 : (record.second.mapped ? 1 : 0);
  }
  return -1;
}

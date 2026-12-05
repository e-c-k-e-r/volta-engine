#pragma once

#include "engine/backend/runtime.h"
#include <mutex>
#include <string>
#include <vector>

// Vulkan-only layer below the portable runtime.h: availability, compute pipelines from SPIR-V and dispatch recording.
// The kernels take their parameters as a push-constant block (Slang `uniform Params p`, std430 layout: natural C layout with
// 8-byte device pointers) and read buffers through physical-storage-buffer pointers, so there are no descriptors.
namespace engine::backend::vk {

struct Pipeline;

// Before the first Vulkan call (the library): which physical device logical device 0 is, by index (-1: ENGINE_VK_DEVICE, else 0) or by
// VkPhysicalDeviceProperties::deviceID (when not 0); the logical devices after it take the physical devices after it
void select_device( int index, uint32_t pci_device_id );

// Or a host application's device, the only one (logical device 0): its VkInstance, VkPhysicalDevice, VkDevice and a VkQueue of a family with
// compute, never destroyed here; what the device was created with (the VkPhysicalDeviceFeatures2 chain, the extension names), which must hold
// every feature the backend enables on its own devices; and the mutex held around submissions to the queue (null: no one else submits to it)
struct HostDevice {
	void* instance = nullptr;
	void* physical_device = nullptr;
	void* device = nullptr;
	void* queue = nullptr;
	uint32_t queue_family = 0;
	std::mutex* queue_mutex = nullptr;
	const void* enabled_features = nullptr;
	std::vector<std::string> enabled_extensions;
};
// Before the first Vulkan call; false with *error when the device lacks a feature or extension the kernels need
bool adopt_device( const HostDevice& host, std::string* error );

// True when an instance and a device with the required features (BDA, Float16, Int64, timeline semaphores) exist
bool available();
const char* device_name();
uint32_t max_push_constants_bytes();
// Packed 4 x int8 dot products (VK_KHR_shader_integer_dot_product) are enabled on the current device
bool int_dot();
// Cooperative matrices (VK_KHR_cooperative_matrix, a 16 x 16 x 16 FP16 x FP16 -> FP32 shape at subgroup scope) are enabled on the current device
bool coopmat();

// SPIR-V file (entry point "main"); push_bytes = sizeof( Params ), at most max_push_constants_bytes(). nullptr on failure
Pipeline* pipeline_create( const char* spv_path, uint32_t push_bytes );
void pipeline_destroy( Pipeline* p );
// A pipeline whose shader reads `buffers` storage buffers at bindings 0 .. buffers - 1 of set 0 (GLSL shaders, e.g. the vendored ggml ones),
// with spec_count 32-bit specialization constants (constant_id 0 .. spec_count - 1). Needs bound_pipelines(); nullptr on failure
Pipeline* pipeline_create_bound( const char* spv_path, uint32_t push_bytes, uint32_t buffers, const uint32_t* spec, uint32_t spec_count );
// VK_KHR_push_descriptor is enabled: pipelines with bound buffers can be created and recorded (also into graphs)
bool bound_pipelines();
// The stream is recording a graph capture (commands recorded now run later, with the addresses they hold now)
bool capturing( stream_t stream );

// Cross-device synchronization without the host (the multi-device collective): a host allocation every device imports as addressable memory
// (VK_EXT_external_memory_host) and timeline semaphores one device signals and the others wait on (VK_KHR_external_semaphore_fd)
bool shared_sync();
size_t host_import_alignment();   // the host pointer and size of import_host_memory must be multiples of it
// The host block as a device pointer on the current device (nullptr on failure); memcpy and kernels reach it over the bus
void* import_host_memory( void* host, size_t bytes );
void* shared_timeline_create();          // an exportable timeline semaphore of the current device
int shared_timeline_fd( void* sem );     // a new fd for importing it elsewhere (each import consumes one)
void* shared_timeline_import( int fd );  // that semaphore on the current device
// What is recorded on s so far is submitted, signalling sem = value when it completes
void stream_signal( stream_t s, void* sem, uint64_t value );
// What is recorded on s from now on waits until every sems[i] reaches values[i]
void stream_wait( stream_t s, void* const* sems, const uint64_t* values, int n );
// The forms a graph capture holds (the fixed-value ones make a capture fall back to running): stream_signal_next advances *counter and signals
// sem with the new value, stream_wait_counter waits until every sems[i] reaches *counter; a replay advances and reads the counters again, so a
// collective whose every rank keeps one counter in step replays with fresh values
void stream_signal_next( stream_t s, void* sem, uint64_t* counter );
void stream_wait_counter( stream_t s, void* const* sems, int n, const uint64_t* counter );

// Record bind + push constants + dispatch( gx, gy, gz workgroups ) + a compute/transfer barrier into the stream
// (nullptr = default stream; in a run of independent ops the barrier waits for the next command). While a graph capture is active this records into the graph.
void dispatch( stream_t s, Pipeline* p, const void* push, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1 );
// An op takes a shared scratch buffer: in a run of independent ops a second op doing so is ordered after everything before it (the two would
// share the buffer)
void scratch_use( stream_t s );
// The run of independent ops s is recording (concurrent_begin .. concurrent_end): a number no other run had, 0 outside one (and under
// vulkan_profile, which runs none). An op of a run may read what an earlier op of the same run wrote before its own barrier was paid, i.e.
// anything but the earlier op's last command
uint64_t concurrent_run( stream_t s );
// dispatch for a pipeline_create_bound pipeline: buffers[i] (device pointers, 16-byte aligned) bound at binding i, each up to the end of
// its allocation
void dispatch_bound( stream_t s, Pipeline* p, const void* push, const void* const* buffers, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1 );

// CUDA kernels on NVIDIA devices (VK_NV_cuda_kernel_launch, enabled where the device has it and the option vk_cuda_launch allows): PTX
// modules whose kernels take device pointers as they are, recorded into a stream like dispatches (the same barriers, graph capture and
// vulkan_profile rows). A launch has at most 48 KiB of shared memory.
struct CudaFunction;
bool cuda_launch_available();
// Kernel `name` (an extern "C" entry) of the PTX module at ptx_path (the library's embedded copy by the file's name first, as for SPIR-V),
// loaded once per device; nullptr where unavailable
CudaFunction* cuda_function( const char* ptx_path, const char* name );
// Record fn over grid (gx, gy, gz) of blocks (bx, by, bz) with smem bytes of dynamic shared memory; params[i] points at argument i's value
// (read while recording)
void cuda_launch( stream_t s, CudaFunction* fn, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t by, uint32_t bz, uint32_t smem,
	const void* const* params, uint32_t nparams );
// The device's streaming multiprocessors (VK_NV_shader_sm_builtins), 0 where unknown
uint32_t sm_count();

} // namespace engine::backend::vk

#ifndef RENDER_DEVICE_HPP
#define RENDER_DEVICE_HPP

#include "../descriptor/bindlessTable.hpp"
#include "../gpuTask/gpuTask.hpp"
#include "../utils/extMeshShaderCompat.hpp"
#include "../utils/utils.hpp"
#include "../utils/vkHandle.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <future>
#include <mutex>
#include <string>
#include <vector>
#include <vulkan/vulkan_core.h>

namespace renderApi::instance {
	class RenderInstance;
}

namespace renderApi::device {

	enum gpuLoopThreadResult : int { THREAD_LOOP_SUCCESS = 0 };

	enum InitDeviceResult : int {
		INIT_DEVICE_SUCCESS		 = 0,
		EXTENSIONS_NOT_AVAILABLE = 1,
		VK_GET_EXTENSION_FAILED	 = 2,
		VK_CREATE_DEVICE_FAILED	 = 3,
		THREAD_INIT_FAILED		 = 4,
		VK_INSTANCE_NULL		 = 5,
		RENDER_INSTANCE_NULL	 = 6,
		NO_PHYSICAL_DEVICE_FOUND = 7,
		FEATURES_NOT_SUPPORTED	 = 8
	};

	// With neither graphics nor compute queues asked for, the GPU gets one graphics queue.
	struct Config {
		VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
		uint32_t		 graphics		= 1;
		uint32_t		 compute		= 0;
		uint32_t		 transfer		= 0; // for the user: the library copies on the graphics (else compute) queue
		// Images the bindless table holds (textures, depth...), fewer when the card takes fewer.
		uint32_t		 bindlessCapacity = descriptor::BINDLESS_DEFAULT_CAPACITY;
		std::string		 name			= generateRandomString();
	};

	struct PhysicalDeviceInfo {
		VkPhysicalDevice		   device;
		VkPhysicalDeviceProperties properties;
		VkPhysicalDeviceFeatures   features;
		std::string				   name;
		uint32_t				   memoryMB;
		bool					   discreteGPU;
	};

	struct QueueFamilies {
		int graphicsFamily = -1;
		int computeFamily  = -1;
		int transferFamily = -1;
	};

	// Owns the device and what the device-wide work needs. The members are destroyed in the reverse
	// order of their declaration: everything made from the device goes before it.
	struct GPU {
		VkInstance								  instance		 = VK_NULL_HANDLE; // not owned
		VkPhysicalDevice						  physicalDevice = VK_NULL_HANDLE;
		vk::Device								  device;
		std::vector<VkQueue>					  graphicsQueues;
		std::vector<VkQueue>					  computeQueues;
		std::vector<VkQueue>					  transferQueues;
		QueueFamilies							  queueFamilies;
		vk::CommandPool							  commandPool;
		std::recursive_mutex					  commandPoolMutex; // held by each OneTimeCommands while it lives
		std::atomic<bool>						  running	  = false;
		std::future<gpuLoopThreadResult>		  finishCode;
		std::vector<renderApi::gpuTask::GpuTask*> GpuTasks;
		std::mutex								  GpuTasksMutex;

		std::atomic<uint32_t>					  tasksLockRequests = 0;
		std::mutex								  queueMutex;
		std::string								  name;
		std::atomic_bool						  renderEnabled = true; // off: the GPU thread runs no task

		bool					 meshShaderSupported = false;
		PFN_vkCmdDrawMeshTasksEXT cmdDrawMeshTasks	  = nullptr; // loaded when meshShaderSupported
		VkPhysicalDeviceFeatures features{}; // the core features turned on at creation

		// Images read by index in every pipeline (set descriptor::BINDLESS_SET), made with the device.
		descriptor::BindlessTable bindless;

		// Copies between the CPU and buffers the CPU cannot see go through one staging buffer,
		// command buffer and fence, made on first use and reused (transferMutex guards them).
		struct Transfer {
			vk::CommandPool	 pool;
			VkCommandBuffer	 cmd = VK_NULL_HANDLE; // freed with its pool
			vk::Fence		 fence;
			vk::DeviceMemory memory;
			vk::Buffer		 staging;
			void*			 mapped = nullptr;
		} transfer;
		std::mutex transferMutex;

		GPU() = default;
		// Stops the GPU thread and waits for the device before anything is destroyed.
		~GPU();
		GPU(const GPU&)			   = delete;
		GPU& operator=(const GPU&) = delete;

		// Synchronous copies, ordered after the work already submitted to the queue: they wait for
		// the GPU to have finished with the buffer, and later work sees what they wrote.
		bool uploadToBuffer(VkBuffer dst, VkDeviceSize offset, const void* data, VkDeviceSize size);
		bool downloadFromBuffer(VkBuffer src, VkDeviceSize offset, void* data, VkDeviceSize size);
		bool copyBuffer(VkBuffer src, VkBuffer dst, VkDeviceSize size);
		// Memory type with all the wanted properties, or UINT32_MAX when there is none.
		uint32_t findMemoryTypeIndex(uint32_t typeBits, VkMemoryPropertyFlags properties) const;
		// vkDeviceWaitIdle under queueMutex: it uses every queue, which no other thread may use meanwhile.
		void waitIdle() {
			std::lock_guard<std::mutex> lock(queueMutex);
			if (device)
				vkDeviceWaitIdle(device);
		}

		std::unique_lock<std::mutex> lockTasks() {
			++tasksLockRequests;
			std::unique_lock<std::mutex> lock(GpuTasksMutex);
			--tasksLockRequests;
			return lock;
		}
		// The graphics queue: it presents too (createSwapchain checks that the surface accepts it).
		VkQueue getPresentQueue() const { return getGraphicsQueue(); }

	  private:
		bool createTransfer();
		void destroyTransfer();
		bool runTransfer(const std::function<void(VkCommandBuffer)>& record);

	  public:
		// Queue of the one-time and transfer commands, and its family (the family of their command pools):
		// graphics, else compute.
		VkQueue submitQueue() const;
		int		submitFamily() const;
		// Queue a task submits to, and its family: graphics for a task that draws, the queue of the
		// copies (submitQueue) for a compute task, so that both use the resources from one family.
		VkQueue taskQueue(bool graphics) const;
		int		taskFamily(bool graphics) const;

		VkInstance getInstance() const { return instance; }
		VkPhysicalDevice getPhysicalDevice() const { return physicalDevice; }
		VkDevice getDevice() const { return device; }
		VkQueue getGraphicsQueue() const { return graphicsQueues.empty() ? VK_NULL_HANDLE : graphicsQueues[0]; }
		uint32_t getGraphicsQueueFamilyIndex() const { return queueFamilies.graphicsFamily; }
	};

	// A command buffer recorded once and run right away, from any thread (they take turns on the pool). submit() runs it and waits for it; the
	// buffer is freed when the object goes, whether it was submitted or not (early return,
	// exception). Throws when the buffer cannot be made.
	class OneTimeCommands {
	  public:
		explicit OneTimeCommands(GPU& gpu);
		~OneTimeCommands();

		OneTimeCommands(const OneTimeCommands&)			   = delete;
		OneTimeCommands& operator=(const OneTimeCommands&) = delete;

		operator VkCommandBuffer() const { return cmd_; }

		bool submit();

	  private:
		GPU&									gpu_;
		std::unique_lock<std::recursive_mutex> poolLock_; // the pool is used by one thread at a time
		VkCommandBuffer							cmd_	   = VK_NULL_HANDLE;
		bool			recording_ = false;
	};

	gpuLoopThreadResult				gpuThreadLoop(renderApi::device::GPU& gpu);
	std::vector<PhysicalDeviceInfo> enumeratePhysicalDevices(VkInstance instance);
	VkPhysicalDevice				selectBestPhysicalDevice(VkInstance instance);
	InitDeviceResult				finishDeviceInitialization(GPU& gpu, uint32_t bindlessCapacity = descriptor::BINDLESS_DEFAULT_CAPACITY);
	QueueFamilies					findQueueFamilies(VkPhysicalDevice device);
	bool							queueSupportsPresentation(VkPhysicalDevice physicalDevice, uint32_t familyIndex, VkSurfaceKHR surface);
};

#endif

#ifndef RENDER_DEVICE_HPP
#define RENDER_DEVICE_HPP

#include "../gpuTask/gpuTask.hpp"
#include "../utils/utils.hpp"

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

	enum gpuLoopThreadResult { THEARD_LOOP_SUCCESS = 0 };

	enum InitDeviceResult : int {
		INIT_DEVICE_SUCCESS		 = 0,
		EXTENTIONS_NOT_AVAILABLE = 1,
		VK_GET_EXTENTION_FAILED	 = 2,
		VK_CREATE_DEVICE_FAILED	 = 3,
		THREAD_INIT_FAILED		 = 4,
		VK_INSTANCE_NULL		 = 5,
		RENDER_INSTANCE_NULL	 = 6,
		NO_PHYSICAL_DEVICE_FOUND = 7
	};

	struct Config {
		VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
		uint32_t		 graphics		= 0;
		uint32_t		 compute		= 0;
		uint32_t		 transfer		= 0;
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
		int presentFamily  = -1;
	};

	struct GPU {
		VkInstance								  instance		 = VK_NULL_HANDLE;
		VkPhysicalDevice						  physicalDevice = VK_NULL_HANDLE;
		VkDevice								  device		 = VK_NULL_HANDLE;
		std::vector<VkQueue>					  graphicsQueues;
		std::vector<VkQueue>					  computeQueues;
		std::vector<VkQueue>					  transferQueues;
		std::vector<VkQueue>					  presentQueues;
		QueueFamilies							  queueFamilies;
		VkCommandPool							  commandPool = VK_NULL_HANDLE;
		std::atomic<bool>						  running	  = false;
		std::future<gpuLoopThreadResult>		  finishCode;
		std::vector<renderApi::gpuTask::GpuTask*> GpuTasks;
		std::mutex								  GpuTasksMutex;

		std::atomic<uint32_t>					  tasksLockRequests = 0;
		std::mutex								  queueMutex;
		std::string								  name;
		std::atomic_bool						  renderEnabled = true;

		bool meshShaderSupported = false;

		// Copies between the CPU and buffers the CPU cannot see go through one staging buffer,
		// command buffer and fence, made on first use and reused (transferMutex guards them).
		struct Transfer {
			VkCommandPool	pool	= VK_NULL_HANDLE;
			VkCommandBuffer cmd		= VK_NULL_HANDLE;
			VkFence			fence	= VK_NULL_HANDLE;
			VkBuffer		staging = VK_NULL_HANDLE;
			VkDeviceMemory	memory	= VK_NULL_HANDLE;
			void*			mapped	= nullptr;
		} transfer;
		std::mutex transferMutex;

		~GPU();
		void			cleanup();
		VkCommandBuffer beginOneTimeCommands();
		void			endOneTimeCommands(VkCommandBuffer commandBuffer);

		// Synchronous copies, ordered after the work already submitted to the queue: they wait for
		// the GPU to have finished with the buffer, and later work sees what they wrote.
		bool uploadToBuffer(VkBuffer dst, VkDeviceSize offset, const void* data, VkDeviceSize size);
		bool downloadFromBuffer(VkBuffer src, VkDeviceSize offset, void* data, VkDeviceSize size);
		bool copyBuffer(VkBuffer src, VkBuffer dst, VkDeviceSize size);
		// Memory type with all the wanted properties, or UINT32_MAX when there is none.
		uint32_t findMemoryTypeIndex(uint32_t typeBits, VkMemoryPropertyFlags properties) const;

		std::unique_lock<std::mutex> lockTasks() {
			++tasksLockRequests;
			std::unique_lock<std::mutex> lock(GpuTasksMutex);
			--tasksLockRequests;
			return lock;
		}
		VkQueue			getPresentQueue();

	  private:
		bool createTransfer();
		void destroyTransfer();
		bool runTransfer(const std::function<void(VkCommandBuffer)>& record);
		VkQueue submitQueue() const;

	  public:

		VkInstance getInstance() const { return instance; }
		VkPhysicalDevice getPhysicalDevice() const { return physicalDevice; }
		VkDevice getDevice() const { return device; }
		VkQueue getGraphicsQueue() const { return graphicsQueues.empty() ? VK_NULL_HANDLE : graphicsQueues[0]; }
		uint32_t getGraphicsQueueFamilyIndex() const { return queueFamilies.graphicsFamily; }
		VkCommandBuffer beginSingleTimeCommands() { return beginOneTimeCommands(); }
		void endSingleTimeCommands(VkCommandBuffer cmd) { endOneTimeCommands(cmd); }
	};

	gpuLoopThreadResult				gpuThreadLoop(renderApi::device::GPU& gpu);
	std::vector<PhysicalDeviceInfo> enumeratePhysicalDevices(VkInstance instance);
	VkPhysicalDevice				selectBestPhysicalDevice(VkInstance instance);
	InitDeviceResult				finishDeviceInitialization(GPU& gpu);
	QueueFamilies					findQueueFamilies(VkPhysicalDevice device);
	uint32_t						findMemoryType(VkPhysicalDevice physicalDevice, uint32_t typeFilter, VkMemoryPropertyFlags properties);
	bool							queueSupportsPresentation(VkPhysicalDevice physicalDevice, uint32_t familyIndex, VkSurfaceKHR surface);
};

#endif

#include "renderDevice.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <future>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <vulkan/vulkan_core.h>

using namespace renderApi::device;

// Graphics on the first family that has it; compute and transfer on families of their own when
// the card has some (they then run beside the graphics work), else on the graphics family.
QueueFamilies renderApi::device::findQueueFamilies(VkPhysicalDevice device) {
	QueueFamilies families;

	uint32_t queueFamilyCount = 0;
	vkGetPhysicalDeviceQueueFamilyProperties(device, &queueFamilyCount, nullptr);
	std::vector<VkQueueFamilyProperties> queueFamilies(queueFamilyCount);
	vkGetPhysicalDeviceQueueFamilyProperties(device, &queueFamilyCount, queueFamilies.data());

	auto dedicated = [&](VkQueueFlags flag) {
		for (uint32_t i = 0; i < queueFamilyCount; i++)
			if ((queueFamilies[i].queueFlags & flag) && !(queueFamilies[i].queueFlags & VK_QUEUE_GRAPHICS_BIT))
				return static_cast<int>(i);
		return -1;
	};

	for (uint32_t i = 0; i < queueFamilyCount && families.graphicsFamily < 0; i++)
		if (queueFamilies[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)
			families.graphicsFamily = static_cast<int>(i);

	families.computeFamily = dedicated(VK_QUEUE_COMPUTE_BIT);
	if (families.computeFamily < 0)
		families.computeFamily = families.graphicsFamily;

	families.transferFamily = dedicated(VK_QUEUE_TRANSFER_BIT);
	if (families.transferFamily < 0)
		families.transferFamily = families.computeFamily;

	return families;
}

bool renderApi::device::queueSupportsPresentation(VkPhysicalDevice physicalDevice, uint32_t familyIndex, VkSurfaceKHR surface) {
	VkBool32 supported = VK_FALSE;
	vkGetPhysicalDeviceSurfaceSupportKHR(physicalDevice, familyIndex, surface, &supported);
	return supported == VK_TRUE;
}

std::vector<PhysicalDeviceInfo> renderApi::device::enumeratePhysicalDevices(VkInstance instance) {
	std::vector<PhysicalDeviceInfo> devices;

	uint32_t deviceCount = 0;
	vkEnumeratePhysicalDevices(instance, &deviceCount, nullptr);

	if (deviceCount == 0) return devices;

	std::vector<VkPhysicalDevice> physicalDevices(deviceCount);
	vkEnumeratePhysicalDevices(instance, &deviceCount, physicalDevices.data());

	for (auto& device : physicalDevices) {
		PhysicalDeviceInfo info;
		info.device = device;
		vkGetPhysicalDeviceProperties(device, &info.properties);
		vkGetPhysicalDeviceFeatures(device, &info.features);
		info.name		 = info.properties.deviceName;
		info.discreteGPU = (info.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU);

		VkPhysicalDeviceMemoryProperties memProperties;
		vkGetPhysicalDeviceMemoryProperties(device, &memProperties);
		VkDeviceSize totalMemory = 0;
		for (uint32_t i = 0; i < memProperties.memoryHeapCount; i++) {
			if (memProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
				totalMemory += memProperties.memoryHeaps[i].size;
			}
		}
		info.memoryMB = static_cast<uint32_t>(totalMemory / (1024 * 1024));

		devices.push_back(info);
	}

	return devices;
}

VkPhysicalDevice renderApi::device::selectBestPhysicalDevice(VkInstance instance) {
	auto devices = enumeratePhysicalDevices(instance);

	if (devices.empty()) return VK_NULL_HANDLE;

	std::sort(devices.begin(), devices.end(), [](const PhysicalDeviceInfo& a, const PhysicalDeviceInfo& b) {
		if (a.discreteGPU != b.discreteGPU) return a.discreteGPU > b.discreteGPU;
		return a.memoryMB > b.memoryMB;
	});
	return devices[0].device;
}

// The command pool of the one-time commands, on the family of submitQueue().
InitDeviceResult renderApi::device::finishDeviceInitialization(GPU& gpu, uint32_t bindlessCapacity) {
	if (!gpu.device) return VK_CREATE_DEVICE_FAILED;

	VkCommandPoolCreateInfo poolInfo{};
	poolInfo.sType			  = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
	if (gpu.submitFamily() < 0)
		return VK_CREATE_DEVICE_FAILED; // no queue to run anything on
	poolInfo.queueFamilyIndex = static_cast<uint32_t>(gpu.submitFamily());
	poolInfo.flags			  = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;

	if (vkCreateCommandPool(gpu.device, &poolInfo, nullptr, gpu.commandPool.replace(gpu.device)) != VK_SUCCESS)
		return VK_CREATE_DEVICE_FAILED;

	if (!gpu.bindless.create(&gpu, bindlessCapacity))
		return VK_CREATE_DEVICE_FAILED;

	return INIT_DEVICE_SUCCESS;
}

GPU::~GPU() {
	running = false;
	// The thread runs tasks on the device: it is waited for, however long it takes, before
	// anything it may use is destroyed.
	if (finishCode.valid())
		finishCode.wait();
	waitIdle();
	// The members then go: transfer resources and command pool, then the device.
}

OneTimeCommands::OneTimeCommands(GPU& gpu) : gpu_(gpu), poolLock_(gpu.commandPoolMutex) {
	VkCommandBufferAllocateInfo allocInfo{};
	allocInfo.sType				 = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
	allocInfo.level				 = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
	allocInfo.commandPool		 = gpu_.commandPool;
	allocInfo.commandBufferCount = 1;
	if (vkAllocateCommandBuffers(gpu_.device, &allocInfo, &cmd_) != VK_SUCCESS) {
		cmd_ = VK_NULL_HANDLE;
		throw std::runtime_error("GPU '" + gpu_.name + "': failed to allocate a command buffer");
	}

	VkCommandBufferBeginInfo beginInfo{};
	beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
	beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	if (vkBeginCommandBuffer(cmd_, &beginInfo) != VK_SUCCESS) {
		vkFreeCommandBuffers(gpu_.device, gpu_.commandPool, 1, &cmd_);
		throw std::runtime_error("GPU '" + gpu_.name + "': failed to begin a command buffer");
	}
	recording_ = true;
}

OneTimeCommands::~OneTimeCommands() { vkFreeCommandBuffers(gpu_.device, gpu_.commandPool, 1, &cmd_); }

bool OneTimeCommands::submit() {
	if (!recording_)
		return false;
	recording_ = false;
	if (vkEndCommandBuffer(cmd_) != VK_SUCCESS)
		return false;

	const VkQueue queue = gpu_.submitQueue();
	if (queue == VK_NULL_HANDLE)
		return false;

	VkSubmitInfo submitInfo{};
	submitInfo.sType			  = VK_STRUCTURE_TYPE_SUBMIT_INFO;
	submitInfo.commandBufferCount = 1;
	submitInfo.pCommandBuffers	  = &cmd_;

	// Only these commands are waited for, with their own fence: not the frames on the same queue,
	// and the queue is free for the GPU thread meanwhile.
	VkFenceCreateInfo fenceInfo{};
	fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
	vk::Fence fence;
	if (vkCreateFence(gpu_.device, &fenceInfo, nullptr, fence.replace(gpu_.device)) != VK_SUCCESS)
		return false;
	{
		std::lock_guard<std::mutex> lock(gpu_.queueMutex);
		if (vkQueueSubmit(queue, 1, &submitInfo, fence) != VK_SUCCESS)
			return false;
	}
	return vkWaitForFences(gpu_.device, 1, fence.ptr(), VK_TRUE, UINT64_MAX) == VK_SUCCESS;
}

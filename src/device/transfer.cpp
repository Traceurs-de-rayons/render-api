#include "renderDevice.hpp"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <mutex>
#include <vulkan/vulkan_core.h>

using namespace renderApi::device;

namespace {
	// Bigger copies go through the staging buffer in several pieces.
	constexpr VkDeviceSize kStagingSize = 16ull << 20;

	// Waits for the work submitted before (the buffer may still be read or written by a frame)
	// and makes the copy wait for earlier writes to finish.
	void barrierBeforeCopy(VkCommandBuffer cmd) {
		VkMemoryBarrier barrier{};
		barrier.sType		  = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
		barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
		barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
		vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
	}

	// What the copy wrote is visible to the work submitted after it, and to the CPU.
	void barrierAfterCopy(VkCommandBuffer cmd) {
		VkMemoryBarrier barrier{};
		barrier.sType		  = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
		barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
		barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
		vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0,
							 nullptr, 0, nullptr);
	}
}

uint32_t GPU::findMemoryTypeIndex(uint32_t typeBits, VkMemoryPropertyFlags properties) const {
	VkPhysicalDeviceMemoryProperties memProperties;
	vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memProperties);
	for (uint32_t i = 0; i < memProperties.memoryTypeCount; i++)
		if ((typeBits & (1u << i)) && (memProperties.memoryTypes[i].propertyFlags & properties) == properties)
			return i;
	return UINT32_MAX;
}

VkQueue GPU::submitQueue() const {
	if (!graphicsQueues.empty())
		return graphicsQueues[0];
	if (!computeQueues.empty())
		return computeQueues[0];
	return VK_NULL_HANDLE;
}

int GPU::submitFamily() const {
	if (!graphicsQueues.empty())
		return queueFamilies.graphicsFamily;
	if (!computeQueues.empty())
		return queueFamilies.computeFamily;
	return -1;
}

// Compute tasks run on the queue of the copies (graphics, else compute): the buffers and images are
// EXCLUSIVE to one family, which would otherwise have to hand them over between the queues.
VkQueue GPU::taskQueue(bool graphics) const { return graphics ? getGraphicsQueue() : submitQueue(); }

int GPU::taskFamily(bool graphics) const {
	if (graphics)
		return graphicsQueues.empty() ? -1 : queueFamilies.graphicsFamily;
	return submitFamily();
}

bool GPU::createTransfer() {
	if (transfer.cmd != VK_NULL_HANDLE)
		return true;
	if (!device)
		return false;

	VkCommandPoolCreateInfo poolInfo{};
	poolInfo.sType			  = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
	poolInfo.flags			  = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT | VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
	if (submitFamily() < 0)
		return false;
	poolInfo.queueFamilyIndex = static_cast<uint32_t>(submitFamily());

	VkCommandBufferAllocateInfo cmdInfo{};
	cmdInfo.sType			   = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
	cmdInfo.level			   = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
	cmdInfo.commandBufferCount = 1;

	VkFenceCreateInfo fenceInfo{};
	fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;

	VkBufferCreateInfo bufferInfo{};
	bufferInfo.sType	   = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
	bufferInfo.size		   = kStagingSize;
	bufferInfo.usage	   = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

	bool ok = vkCreateCommandPool(device, &poolInfo, nullptr, transfer.pool.replace(device)) == VK_SUCCESS;
	if (ok) {
		cmdInfo.commandPool = transfer.pool;
		ok					= vkAllocateCommandBuffers(device, &cmdInfo, &transfer.cmd) == VK_SUCCESS;
	}
	ok = ok && vkCreateFence(device, &fenceInfo, nullptr, transfer.fence.replace(device)) == VK_SUCCESS;
	ok = ok && vkCreateBuffer(device, &bufferInfo, nullptr, transfer.staging.replace(device)) == VK_SUCCESS;

	if (ok) {
		VkMemoryRequirements requirements;
		vkGetBufferMemoryRequirements(device, transfer.staging, &requirements);
		VkMemoryAllocateInfo allocInfo{};
		allocInfo.sType			  = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
		allocInfo.allocationSize  = requirements.size;
		allocInfo.memoryTypeIndex = findMemoryTypeIndex(requirements.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
		ok = allocInfo.memoryTypeIndex != UINT32_MAX && vkAllocateMemory(device, &allocInfo, nullptr, transfer.memory.replace(device)) == VK_SUCCESS &&
			 vkBindBufferMemory(device, transfer.staging, transfer.memory, 0) == VK_SUCCESS &&
			 vkMapMemory(device, transfer.memory, 0, VK_WHOLE_SIZE, 0, &transfer.mapped) == VK_SUCCESS;
	}

	if (!ok) {
		std::cerr << "GPU '" << name << "': failed to create the transfer resources" << std::endl;
		destroyTransfer();
	}
	return ok;
}

void GPU::destroyTransfer() {
	transfer.staging.reset();
	transfer.memory.reset(); // unmaps it
	transfer.fence.reset();
	transfer.pool.reset(); // frees the command buffer
	transfer.cmd	= VK_NULL_HANDLE;
	transfer.mapped = nullptr;
}

bool GPU::runTransfer(const std::function<void(VkCommandBuffer)>& record) {
	const VkQueue queue = submitQueue();
	if (queue == VK_NULL_HANDLE)
		return false;

	VkCommandBufferBeginInfo beginInfo{};
	beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
	beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	if (vkResetCommandBuffer(transfer.cmd, 0) != VK_SUCCESS || vkBeginCommandBuffer(transfer.cmd, &beginInfo) != VK_SUCCESS)
		return false;
	barrierBeforeCopy(transfer.cmd);
	record(transfer.cmd);
	barrierAfterCopy(transfer.cmd);
	if (vkEndCommandBuffer(transfer.cmd) != VK_SUCCESS)
		return false;

	VkSubmitInfo submitInfo{};
	submitInfo.sType			  = VK_STRUCTURE_TYPE_SUBMIT_INFO;
	submitInfo.commandBufferCount = 1;
	submitInfo.pCommandBuffers	  = &transfer.cmd;

	VkResult result;
	{
		std::lock_guard<std::mutex> lock(queueMutex);
		result = vkQueueSubmit(queue, 1, &submitInfo, transfer.fence);
	}
	if (result != VK_SUCCESS)
		return false;
	// Only this copy is waited for, not everything else on the queue.
	result = vkWaitForFences(device, 1, transfer.fence.ptr(), VK_TRUE, UINT64_MAX);
	vkResetFences(device, 1, transfer.fence.ptr());
	return result == VK_SUCCESS;
}

bool GPU::uploadToBuffer(VkBuffer dst, VkDeviceSize offset, const void* data, VkDeviceSize size) {
	std::lock_guard<std::mutex> lock(transferMutex);
	if (!createTransfer())
		return false;

	const auto* bytes = static_cast<const char*>(data);
	for (VkDeviceSize done = 0; done < size;) {
		const VkDeviceSize chunk = std::min(kStagingSize, size - done);
		std::memcpy(transfer.mapped, bytes + done, chunk);
		const bool ok = runTransfer([&](VkCommandBuffer cmd) {
			VkBufferCopy region{0, offset + done, chunk};
			vkCmdCopyBuffer(cmd, transfer.staging, dst, 1, &region);
		});
		if (!ok)
			return false;
		done += chunk;
	}
	return true;
}

bool GPU::downloadFromBuffer(VkBuffer src, VkDeviceSize offset, void* data, VkDeviceSize size) {
	std::lock_guard<std::mutex> lock(transferMutex);
	if (!createTransfer())
		return false;

	auto* bytes = static_cast<char*>(data);
	for (VkDeviceSize done = 0; done < size;) {
		const VkDeviceSize chunk = std::min(kStagingSize, size - done);
		const bool		   ok	 = runTransfer([&](VkCommandBuffer cmd) {
			   VkBufferCopy region{offset + done, 0, chunk};
			   vkCmdCopyBuffer(cmd, src, transfer.staging, 1, &region);
		   });
		if (!ok)
			return false;
		std::memcpy(bytes + done, transfer.mapped, chunk);
		done += chunk;
	}
	return true;
}

bool GPU::copyBuffer(VkBuffer src, VkBuffer dst, VkDeviceSize size) {
	std::lock_guard<std::mutex> lock(transferMutex);
	if (!createTransfer())
		return false;
	return runTransfer([&](VkCommandBuffer cmd) {
		VkBufferCopy region{0, 0, size};
		vkCmdCopyBuffer(cmd, src, dst, 1, &region);
	});
}

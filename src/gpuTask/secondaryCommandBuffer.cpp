#include "gpuTask.hpp"
#include "pipeline/graphicsPipeline.hpp"
#include "renderDevice.hpp"

#include <iostream>
#include <mutex>
#include <string>
#include <vector>
#include <vulkan/vulkan.h>

using namespace renderApi::gpuTask;

// The command pool is used by the GPU thread while it records: every call here takes stateMutex_.

VkCommandBuffer GpuTask::createSecondaryCommandBuffer(const std::string& name) {
	std::lock_guard<std::recursive_mutex> lock(stateMutex_);
	if (!gpu_ || !gpu_->device || commandPool_ == VK_NULL_HANDLE) {
		std::cerr << "GpuTask: Cannot create secondary command buffer, task not built" << std::endl;
		return VK_NULL_HANDLE;
	}

	for (const auto& scb : secondaryCommandBuffers_) {
		if (scb.name == name) {
			std::cerr << "GpuTask: Secondary command buffer '" << name << "' already exists" << std::endl;
			return scb.buffers.empty() ? VK_NULL_HANDLE : scb.buffers[0];
		}
	}

	VkCommandBufferAllocateInfo allocInfo{};
	allocInfo.sType				 = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
	allocInfo.commandPool		 = commandPool_;
	allocInfo.level				 = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
	allocInfo.commandBufferCount = 1;

	VkCommandBuffer secondaryBuffer = VK_NULL_HANDLE;
	if (vkAllocateCommandBuffers(gpu_->device, &allocInfo, &secondaryBuffer) != VK_SUCCESS) {
		std::cerr << "GpuTask: Failed to allocate secondary command buffer '" << name << "'" << std::endl;
		return VK_NULL_HANDLE;
	}

	SecondaryCommandBuffer scb;
	scb.name	= name;
	scb.buffers = {secondaryBuffer};
	scb.enabled = false; // run once recorded
	secondaryCommandBuffers_.push_back(std::move(scb));
	return secondaryBuffer;
}

void GpuTask::recordSecondaryCommandBuffer(const std::string& name, RecordingCallback callback) {
	if (graphicsPipelines_.empty()) {
		std::cerr << "GpuTask: Secondary command buffer '" << name << "' needs a graphics pipeline" << std::endl;
		return;
	}

	// Re-recording a buffer the GPU may still run is not allowed.
	wait();
	std::lock_guard<std::recursive_mutex> lock(stateMutex_);

	SecondaryCommandBuffer* target = nullptr;
	for (auto& scb : secondaryCommandBuffers_)
		if (scb.name == name && !scb.automatic)
			target = &scb;
	if (!target || target->buffers.empty()) {
		std::cerr << "GpuTask: Secondary command buffer '" << name << "' not found" << std::endl;
		return;
	}
	VkCommandBuffer secondaryBuffer = target->buffers[0];

	VkCommandBufferInheritanceInfo inheritanceInfo{};
	inheritanceInfo.sType		= VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
	inheritanceInfo.renderPass	= graphicsPipelines_[0]->getRenderPass();
	inheritanceInfo.subpass		= 0;
	inheritanceInfo.framebuffer = VK_NULL_HANDLE;

	VkCommandBufferBeginInfo beginInfo{};
	beginInfo.sType			   = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
	beginInfo.flags			   = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT | VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
	beginInfo.pInheritanceInfo = &inheritanceInfo;

	if (vkBeginCommandBuffer(secondaryBuffer, &beginInfo) != VK_SUCCESS) {
		std::cerr << "GpuTask: Failed to begin secondary command buffer '" << name << "'" << std::endl;
		return;
	}
	callback(secondaryBuffer, currentFrame_, 0);
	if (vkEndCommandBuffer(secondaryBuffer) != VK_SUCCESS) {
		std::cerr << "GpuTask: Failed to end secondary command buffer '" << name << "'" << std::endl;
		return;
	}
	target->enabled = true;
}

void GpuTask::executeSecondaryCommandBuffers(VkCommandBuffer primaryCmd) {
	std::lock_guard<std::recursive_mutex> lock(stateMutex_);
	std::vector<VkCommandBuffer> secondariesToExecute;
	for (const auto& scb : secondaryCommandBuffers_)
		if (!scb.automatic && scb.enabled && !scb.buffers.empty())
			secondariesToExecute.push_back(scb.buffers[0]);

	if (!secondariesToExecute.empty())
		vkCmdExecuteCommands(primaryCmd, static_cast<uint32_t>(secondariesToExecute.size()), secondariesToExecute.data());
}

void GpuTask::enableSecondaryCommandBuffer(const std::string& name, bool enable) {
	std::lock_guard<std::recursive_mutex> lock(stateMutex_);
	for (auto& scb : secondaryCommandBuffers_) {
		if (scb.name == name) {
			scb.enabled = enable;
			return;
		}
	}
	std::cerr << "GpuTask: Secondary command buffer '" << name << "' not found" << std::endl;
}

void GpuTask::destroySecondaryCommandBuffer(const std::string& name) {
	wait(); // the GPU may still run it
	std::lock_guard<std::recursive_mutex> lock(stateMutex_);
	for (auto it = secondaryCommandBuffers_.begin(); it != secondaryCommandBuffers_.end(); ++it) {
		if (it->name == name) {
			if (!it->buffers.empty() && commandPool_ != VK_NULL_HANDLE && gpu_ && gpu_->device)
				vkFreeCommandBuffers(gpu_->device, commandPool_, static_cast<uint32_t>(it->buffers.size()), it->buffers.data());
			secondaryCommandBuffers_.erase(it);
			return;
		}
	}
	std::cerr << "GpuTask: Secondary command buffer '" << name << "' not found" << std::endl;
}

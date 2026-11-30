#include "gpuTask.hpp"
#include "pipeline/graphicsPipeline.hpp"
#include "query/queryPool.hpp"
#include "renderDevice.hpp"

#include <cstdint>
#include <iostream>
#include <mutex>
#include <vulkan/vulkan.h>

using namespace renderApi::gpuTask;

void GpuTask::execute() {
	std::lock_guard<std::mutex> lock(executionMutex_);
	// Checked under the lock: destroy() may have run since the GPU thread looked.
	if (!isBuilt_ || !gpu_ || !gpu_->device)
		return;

	const bool usesSwapchain = !graphicsPipelines_.empty() && graphicsPipelines_[0]->getSwapchain() != VK_NULL_HANDLE;
	uint32_t   imageIndex	 = 0;

	if (!acquireFrame(usesSwapchain, imageIndex))
		return;

	// The command buffer of the frame whose fence was just waited for.
	currentFrame_				  = usesSwapchain ? graphicsPipelines_[0]->getCurrentFrame() : 0;
	VkCommandBuffer commandBuffer = commandBuffers_[currentFrame_];

	bool recorded = false;
	{
		std::lock_guard<std::recursive_mutex> state(stateMutex_);

		VkCommandBufferBeginInfo beginInfo{};
		beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
		beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

		if (vkResetCommandBuffer(commandBuffer, 0) != VK_SUCCESS || vkBeginCommandBuffer(commandBuffer, &beginInfo) != VK_SUCCESS) {
			std::cerr << "Failed to begin command buffer" << std::endl;
		} else {
			if (queryPool_.isValid())
				queryPool_.beginFrame(commandBuffer, currentFrame_);
			recordCommands(commandBuffer, imageIndex, usesSwapchain);
			recorded = vkEndCommandBuffer(commandBuffer) == VK_SUCCESS;
			if (!recorded)
				std::cerr << "Failed to end command buffer" << std::endl;
		}
	}

	if (!recorded) {
		if (usesSwapchain)
			abortFrame(imageIndex);
		return;
	}

	if (submitFrame(commandBuffer, imageIndex, usesSwapchain) && queryPool_.isValid())
		queryPool_.markSubmitted();
}

void GpuTask::recordCommands(VkCommandBuffer commandBuffer, uint32_t imageIndex, bool usesSwapchain) {
	if (useCustomRecording_ && !recordingCallbacks_.empty()) {
		for (const auto& callback : recordingCallbacks_) {
			callback(commandBuffer, currentFrame_, imageIndex);
		}
	} else if (!graphicsPipelines_.empty() && !useCustomRecording_) {
		if (usesSecondaries())
			recordGraphicsSecondary(commandBuffer, imageIndex, usesSwapchain);
		else
			recordGraphicsInline(commandBuffer, imageIndex, usesSwapchain);
	} else if (!pipelines_.empty() && !useCustomRecording_) {
		recordCompute(commandBuffer);
	}
}

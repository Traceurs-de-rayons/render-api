#include "gpuTask.hpp"
#include "pipeline/graphicsPipeline.hpp"
#include "renderDevice.hpp"

#include <cstdint>
#include <iostream>
#include <mutex>
#include <vulkan/vulkan.h>

using namespace renderApi::gpuTask;

VkQueue GpuTask::queue() const { return gpu_->taskQueue(!graphicsPipelines_.empty()); }

// The fences are only reset right before the submit that signals them again: a frame that stops
// earlier leaves them signaled, and the next wait does not block forever.
bool GpuTask::acquireFrame(bool usesSwapchain, uint32_t& imageIndex) {
	if (!usesSwapchain) {
		if (vkWaitForFences(gpu_->device, 1, fence_.ptr(), VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
			std::cerr << "GpuTask " << name_ << ": waiting for the previous frame failed (device lost?)" << std::endl;
			return false;
		}
		return true;
	}

	auto& pipeline = *graphicsPipelines_[0];
	if (!pipeline.followWindowSize())
		return false;

	VkFence inFlightFence = pipeline.getInFlightFence();
	if (inFlightFence != VK_NULL_HANDLE && vkWaitForFences(gpu_->device, 1, &inFlightFence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
		std::cerr << "GpuTask " << name_ << ": waiting for the frame in flight failed (device lost?)" << std::endl;
		return false;
	}

	VkResult result = vkAcquireNextImageKHR(gpu_->device, pipeline.getSwapchain(), UINT64_MAX, pipeline.getImageAvailableSemaphore(), VK_NULL_HANDLE,
											&imageIndex);

	if (result == VK_TIMEOUT) {
		std::cerr << "Warning: Acquire image timeout!" << std::endl;
		return false;
	} else if (result == VK_ERROR_OUT_OF_DATE_KHR) {
		pipeline.recreateSwapchain();
		return false;
	} else if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR) {
		std::cerr << "Failed to acquire swapchain image: " << result << std::endl;
		return false;
	}

	// The image may still be drawn by an earlier frame that used another fence.
	auto& imagesInFlight = pipeline.imagesInFlight_;
	if (imageIndex < imagesInFlight.size()) {
		if (imagesInFlight[imageIndex] != VK_NULL_HANDLE && imagesInFlight[imageIndex] != inFlightFence)
			vkWaitForFences(gpu_->device, 1, &imagesInFlight[imageIndex], VK_TRUE, UINT64_MAX);
		imagesInFlight[imageIndex] = inFlightFence;
	}
	return true;
}

bool GpuTask::submitFrame(VkCommandBuffer commandBuffer, uint32_t imageIndex, bool usesSwapchain) {
	const VkQueue submitQueue = queue();
	if (submitQueue == VK_NULL_HANDLE) {
		std::cerr << "Failed to submit queue: no available graphics or compute queue" << std::endl;
		if (usesSwapchain)
			abortFrame(imageIndex);
		return false;
	}

	VkSubmitInfo submitInfo{};
	submitInfo.sType			  = VK_STRUCTURE_TYPE_SUBMIT_INFO;
	submitInfo.commandBufferCount = 1;
	submitInfo.pCommandBuffers	  = &commandBuffer;

	VkSemaphore			 waitSemaphore	 = VK_NULL_HANDLE;
	VkSemaphore			 signalSemaphore = VK_NULL_HANDLE;
	VkPipelineStageFlags waitStage		 = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;

	if (usesSwapchain) {
		waitSemaphore	= graphicsPipelines_[0]->getImageAvailableSemaphore();
		signalSemaphore = graphicsPipelines_[0]->getRenderFinishedSemaphore(imageIndex);

		submitInfo.waitSemaphoreCount	= 1;
		submitInfo.pWaitSemaphores		= &waitSemaphore;
		submitInfo.pWaitDstStageMask	= &waitStage;
		submitInfo.signalSemaphoreCount = 1;
		submitInfo.pSignalSemaphores	= &signalSemaphore;
	}

	VkFence submitFence = usesSwapchain ? graphicsPipelines_[0]->getInFlightFence() : fence_.get();

	{
		std::lock_guard<std::mutex> lock(gpu_->queueMutex);
		if (submitFence != VK_NULL_HANDLE)
			vkResetFences(gpu_->device, 1, &submitFence);

		VkResult submitResult = vkQueueSubmit(submitQueue, 1, &submitInfo, submitFence);
		if (submitResult != VK_SUCCESS) {
			std::cerr << "Failed to submit queue: " << submitResult << std::endl;
			// An empty submit signals the fence again, so that the next wait returns.
			if (submitFence != VK_NULL_HANDLE)
				vkQueueSubmit(submitQueue, 0, nullptr, submitFence);
			return false;
		}
	}

	if (usesSwapchain) {
		auto&		   pipeline	 = *graphicsPipelines_[0];
		VkSwapchainKHR swapchain = pipeline.getSwapchain();

		VkPresentInfoKHR presentInfo{};
		presentInfo.sType			   = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
		presentInfo.waitSemaphoreCount = 1;
		presentInfo.pWaitSemaphores	   = &signalSemaphore;
		presentInfo.swapchainCount	   = 1;
		presentInfo.pSwapchains		   = &swapchain;
		presentInfo.pImageIndices	   = &imageIndex;

		VkResult presentResult = VK_ERROR_UNKNOWN;
		{
			std::lock_guard<std::mutex> lock(gpu_->queueMutex);
			presentResult = vkQueuePresentKHR(gpu_->getPresentQueue(), &presentInfo);
		}
		pipeline.advanceFrame();
		if (presentResult == VK_ERROR_OUT_OF_DATE_KHR || presentResult == VK_SUBOPTIMAL_KHR) {
			pipeline.recreateSwapchain();
		} else if (presentResult != VK_SUCCESS) {
			std::cerr << "Failed to present swapchain image" << std::endl;
		}
	}
	return true;
}

void GpuTask::abortFrame(uint32_t imageIndex) {
	auto& pipeline = *graphicsPipelines_[0];

	VkSemaphore			 waitSemaphore	 = pipeline.getImageAvailableSemaphore();
	VkSemaphore			 signalSemaphore = pipeline.getRenderFinishedSemaphore(imageIndex);
	VkPipelineStageFlags waitStage		 = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
	VkFence				 fence			 = pipeline.getInFlightFence();

	// Nothing is drawn: the semaphores and the fence go through an empty submit, and the image is
	// presented as it is so that it can be acquired again.
	VkSubmitInfo submitInfo{};
	submitInfo.sType				= VK_STRUCTURE_TYPE_SUBMIT_INFO;
	submitInfo.waitSemaphoreCount	= 1;
	submitInfo.pWaitSemaphores		= &waitSemaphore;
	submitInfo.pWaitDstStageMask	= &waitStage;
	submitInfo.signalSemaphoreCount = 1;
	submitInfo.pSignalSemaphores	= &signalSemaphore;

	VkSwapchainKHR	 swapchain = pipeline.getSwapchain();
	VkPresentInfoKHR presentInfo{};
	presentInfo.sType			   = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
	presentInfo.waitSemaphoreCount = 1;
	presentInfo.pWaitSemaphores	   = &signalSemaphore;
	presentInfo.swapchainCount	   = 1;
	presentInfo.pSwapchains		   = &swapchain;
	presentInfo.pImageIndices	   = &imageIndex;

	const VkQueue graphicsQueue = gpu_->getGraphicsQueue();
	if (graphicsQueue == VK_NULL_HANDLE)
		return;
	std::lock_guard<std::mutex> lock(gpu_->queueMutex);
	if (fence != VK_NULL_HANDLE)
		vkResetFences(gpu_->device, 1, &fence);
	if (vkQueueSubmit(graphicsQueue, 1, &submitInfo, fence) == VK_SUCCESS)
		vkQueuePresentKHR(graphicsQueue, &presentInfo);
	else if (fence != VK_NULL_HANDLE)
		vkQueueSubmit(graphicsQueue, 0, nullptr, fence); // signaled again: the next wait returns
	pipeline.advanceFrame();
}

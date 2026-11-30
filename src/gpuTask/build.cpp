#include "buffer/buffer.hpp"
#include "descriptor/descriptorSetManager.hpp"
#include "gpuTask.hpp"
#include "pipeline/computePipeline.hpp"
#include "pipeline/graphicsPipeline.hpp"
#include "query/queryPool.hpp"
#include "renderDevice.hpp"

#include <exception>
#include <iostream>
#include <memory>
#include <vector>
#include <vulkan/vulkan.h>
#include <vulkan/vulkan_core.h>

using namespace renderApi::gpuTask;

bool GpuTask::build(uint32_t renderWidth, uint32_t renderHeight) {
	std::lock_guard<std::mutex> lock(executionMutex_);
	return buildUnlocked(renderWidth, renderHeight);
}

bool GpuTask::buildUnlocked(uint32_t renderWidth, uint32_t renderHeight) {
	if (isBuilt_) {
		return true;
	}

	if (!gpu_ || !gpu_->device) {
		std::cerr << "GPU not initialized" << std::endl;
		return false;
	}

	// The buffers given to addBuffer() become set 0 of the descriptor manager, binding i for buffer i.
	if (!buffers_.empty()) {
		if (usesDescriptorManager()) {
			std::cerr << "GpuTask " << name_ << ": addBuffer() and descriptor manager sets cannot be mixed" << std::endl;
			return false;
		}
		auto* set = descriptorManager_.createSet(0);
		for (size_t i = 0; i < buffers_.size(); ++i) {
			const auto type = buffers_[i]->getType() == BufferType::UNIFORM ? descriptor::DescriptorType::UNIFORM_BUFFER
																			: descriptor::DescriptorType::STORAGE_BUFFER;
			set->addBuffer(static_cast<uint32_t>(i), buffers_[i], type, bufferStages_[i]);
		}
		useDescriptorManager_ = true;
		setFromBuffers_		  = true;
	}

	if (usesDescriptorManager()) {
		if (!descriptorManager_.build(gpu_)) {
			std::cerr << "Failed to build descriptor manager" << std::endl;
			destroyUnlocked();
			return false;
		}
	}

	const bool graphics = !graphicsPipelines_.empty();
	if (gpu_->taskFamily(graphics) < 0) {
		std::cerr << "GpuTask " << name_ << ": the GPU has no " << (graphics ? "graphics" : "graphics or compute") << " queue" << std::endl;
		destroyUnlocked();
		return false;
	}

	VkCommandPoolCreateInfo cmdPoolInfo{};
	cmdPoolInfo.sType			 = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
	cmdPoolInfo.queueFamilyIndex = static_cast<uint32_t>(gpu_->taskFamily(graphics)); // the family of queue()
	cmdPoolInfo.flags			 = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;

	if (vkCreateCommandPool(gpu_->device, &cmdPoolInfo, nullptr, commandPool_.replace(gpu_->device)) != VK_SUCCESS) {
		std::cerr << "Failed to create command pool" << std::endl;
		destroyUnlocked();
		return false;
	}

	// One swapchain per task, on the first pipeline: it is the one the frames acquire and present.
	framesInFlight_ = 1;
	for (size_t i = 0; i < graphicsPipelines_.size(); ++i) {
		if (graphicsPipelines_[i]->outputTarget_ != OutputTarget::SURFACE)
			continue;
		if (i != 0) {
			std::cerr << "GpuTask " << name_ << ": only the first graphics pipeline can draw to a surface" << std::endl;
			destroyUnlocked();
			return false;
		}
		framesInFlight_ = maxFramesInFlight_;
	}

	commandBuffers_.resize(framesInFlight_);

	VkCommandBufferAllocateInfo cmdAllocInfo{};
	cmdAllocInfo.sType				= VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
	cmdAllocInfo.commandPool		= commandPool_;
	cmdAllocInfo.level				= VK_COMMAND_BUFFER_LEVEL_PRIMARY;
	cmdAllocInfo.commandBufferCount = framesInFlight_;

	if (vkAllocateCommandBuffers(gpu_->device, &cmdAllocInfo, commandBuffers_.data()) != VK_SUCCESS) {
		std::cerr << "Failed to allocate command buffers" << std::endl;
		destroyUnlocked();
		return false;
	}

	// Every pipeline is recorded in a secondary buffer of its own when the task has several, or when the
	// user has secondary buffers to run with them (a render pass takes inline or secondary commands, not both).
	if (graphics && !useCustomRecording_) {
		for (size_t i = 0; i < graphicsPipelines_.size(); ++i) {
			SecondaryCommandBuffer scb;
			scb.name	  = "pipeline_" + std::to_string(i);
			scb.automatic = true;
			scb.buffers.resize(framesInFlight_);

			VkCommandBufferAllocateInfo allocInfo{};
			allocInfo.sType				 = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
			allocInfo.commandPool		 = commandPool_;
			allocInfo.level				 = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
			allocInfo.commandBufferCount = framesInFlight_;
			if (vkAllocateCommandBuffers(gpu_->device, &allocInfo, scb.buffers.data()) != VK_SUCCESS) {
				std::cerr << "Failed to create secondary command buffers for pipeline " << i << std::endl;
				destroyUnlocked();
				return false;
			}
			secondaryCommandBuffers_.push_back(std::move(scb));
		}
	}

	VkFenceCreateInfo fenceInfo{};
	fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
	fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;

	if (vkCreateFence(gpu_->device, &fenceInfo, nullptr, fence_.replace(gpu_->device)) != VK_SUCCESS) {
		std::cerr << "Failed to create fence" << std::endl;
		destroyUnlocked();
		return false;
	}

	// A pipeline layout holds one set: the set the pipeline uses, bound as set 0.
	auto* defaultSet = usesDescriptorManager() ? descriptorManager_.getSet(0) : nullptr;
	const VkDescriptorSetLayout defaultLayout = defaultSet ? defaultSet->getLayout() : VK_NULL_HANDLE;

	for (auto& pipeline : pipelines_) {
		if (!pipeline->build(defaultLayout)) {
			std::cerr << "Failed to build pipeline: " << pipeline->getName() << std::endl;
			destroyUnlocked();
			return false;
		}
	}

	if (graphics) {
		if (renderWidth == 0 || renderHeight == 0) {
			std::cerr << "Graphics pipeline requires render width and height" << std::endl;
			destroyUnlocked();
			return false;
		}
		// Recorded by the task, every pipeline draws in the render pass of the first one; with custom
		// recording each pipeline has its own (a pass of a render graph).
		for (size_t i = 0; i < graphicsPipelines_.size(); ++i)
			graphicsPipelines_[i]->passOwner_ = (!useCustomRecording_ && i > 0) ? graphicsPipelines_[0].get() : nullptr;

		for (auto& pipeline : graphicsPipelines_) {
			VkDescriptorSetLayout pipelineLayout = defaultLayout;
			if (pipeline->descriptorSetIndex_ && usesDescriptorManager()) {
				auto* set = descriptorManager_.getSet(*pipeline->descriptorSetIndex_);
				if (!set) {
					std::cerr << "Graphics pipeline " << pipeline->getName() << " references missing descriptor set "
							  << *pipeline->descriptorSetIndex_ << std::endl;
					destroyUnlocked();
					return false;
				}
				pipelineLayout = set->getLayout();
			}
			const uint32_t width  = pipeline->fixedWidth_ ? pipeline->fixedWidth_ : renderWidth;
			const uint32_t height = pipeline->fixedHeight_ ? pipeline->fixedHeight_ : renderHeight;
			if (!pipeline->build(pipelineLayout, width, height)) {
				std::cerr << "Failed to build graphics pipeline: " << pipeline->getName() << std::endl;
				destroyUnlocked();
				return false;
			}
		}
	}

	isBuilt_ = true;
	return true;
}

void GpuTask::destroy() {
	std::lock_guard<std::mutex> lock(executionMutex_);
	destroyUnlocked();
}

void GpuTask::destroyUnlocked() {
	wait(); // nothing it made is still in use by the GPU

	for (auto& pipeline : pipelines_)
		pipeline->destroy();
	for (auto& pipeline : graphicsPipelines_)
		pipeline->destroy();
	descriptorManager_.destroy(); // the query pool stays: build() does not make it

	if (setFromBuffers_) { // made again from the buffers by the next build()
		descriptorManager_.removeSet(0);
		useDescriptorManager_ = false;
		setFromBuffers_		  = false;
	}

	fence_.reset();
	secondaryCommandBuffers_.clear(); // freed with their pool
	commandBuffers_.clear();
	commandPool_.reset();

	currentFrame_ = 0;
	isBuilt_	  = false;
}

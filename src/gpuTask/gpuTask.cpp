#include "gpuTask.hpp"

#include "buffer/buffer.hpp"
#include "descriptor/descriptorSetManager.hpp"
#include "pipeline/computePipeline.hpp"
#include "pipeline/graphicsPipeline.hpp"
#include "query/queryPool.hpp"
#include "renderDevice.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>
#include <vulkan/vulkan.h>
#include <vulkan/vulkan_core.h>

using namespace renderApi::gpuTask;
using namespace renderApi;

GpuTask::GpuTask(const std::string& name, device::GPU* gpu) : name_(name), gpu_(gpu) {}

// The GPU thread must not run a task being destroyed: it runs and waits for tasks under the
// task lock, so once unregistered it is done with this one.
GpuTask::~GpuTask() {
	unregisterFromGPU();
	wait();
	destroy();
}

void GpuTask::addBuffer(Buffer* buffer, VkShaderStageFlags stageFlags) {
	if (isBuilt_) {
		std::cerr << "Cannot add buffer to built GPU task. Call destroy() first." << std::endl;
		return;
	}
	buffers_.push_back(buffer);
	bufferStages_.push_back(stageFlags);
}

void GpuTask::addVertexBuffer(Buffer* buffer) {
	if (isBuilt_) {
		std::cerr << "Cannot add vertex buffer to built GPU task. Call destroy() first." << std::endl;
		return;
	}
	vertexBuffers_.push_back(buffer);
}

void GpuTask::setIndexBuffer(Buffer* buffer, VkIndexType indexType) {
	if (isBuilt_) {
		std::cerr << "Cannot set index buffer to built GPU task. Call destroy() first." << std::endl;
		return;
	}
	indexBuffer_ = buffer;
	indexType_	 = indexType;
}

void GpuTask::setDrawParams(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex, uint32_t firstInstance) {
	std::lock_guard<std::recursive_mutex> lock(stateMutex_);
	vertexCount_   = vertexCount;
	instanceCount_ = instanceCount;
	firstVertex_   = firstVertex;
	firstInstance_ = firstInstance;
}

void GpuTask::setIndexedDrawParams(uint32_t indexCount, uint32_t instanceCount, uint32_t firstIndex, int32_t vertexOffset, uint32_t firstInstance) {
	std::lock_guard<std::recursive_mutex> lock(stateMutex_);
	indexCount_	   = indexCount;
	instanceCount_ = instanceCount;
	firstIndex_	   = firstIndex;
	vertexOffset_  = vertexOffset;
	firstInstance_ = firstInstance;
}

void GpuTask::setIndirectDrawBuffer(Buffer* buffer, uint32_t drawCount) {
	std::lock_guard<std::recursive_mutex> lock(stateMutex_);
	indirectBuffer_	   = buffer;
	indirectDrawCount_ = drawCount;
}

void GpuTask::setMeshTaskCount(uint32_t x, uint32_t y, uint32_t z) {
	std::lock_guard<std::recursive_mutex> lock(stateMutex_);
	meshTaskCountX_ = x;
	meshTaskCountY_ = y;
	meshTaskCountZ_ = z;
}

void GpuTask::removeBuffer(Buffer* buffer) {
	if (isBuilt_) {
		std::cerr << "Cannot remove buffer from built GPU task. Call destroy() first." << std::endl;
		return;
	}
	for (size_t i = 0; i < buffers_.size(); ++i) {
		if (buffers_[i] == buffer) {
			buffers_.erase(buffers_.begin() + i);
			bufferStages_.erase(bufferStages_.begin() + i);
			break;
		}
	}
}

void GpuTask::clearBuffers() {
	if (isBuilt_) {
		std::cerr << "Cannot clear buffers from built GPU task. Call destroy() first." << std::endl;
		return;
	}
	buffers_.clear();
	bufferStages_.clear();
}

void GpuTask::pushConstants(VkShaderStageFlags stageFlags, uint32_t offset, uint32_t size, const void* data) {
	std::lock_guard<std::recursive_mutex> lock(stateMutex_);
	auto it = std::find_if(pushConstants_.begin(), pushConstants_.end(),
						   [&](const PushConstantData& pc) { return pc.stageFlags == stageFlags && pc.offset == offset; });
	if (it == pushConstants_.end())
		it = pushConstants_.insert(pushConstants_.end(), PushConstantData{stageFlags, offset, 0, {}});
	it->size = size;
	it->data.assign(static_cast<const uint8_t*>(data), static_cast<const uint8_t*>(data) + size);
}

void GpuTask::clearPushConstants() {
	std::lock_guard<std::recursive_mutex> lock(stateMutex_);
	pushConstants_.clear();
}

void GpuTask::setClearColor(float r, float g, float b, float a) {
	std::lock_guard<std::recursive_mutex> lock(stateMutex_);
	clearColor_ = {{r, g, b, a}};
}

void GpuTask::addRecordingCallback(RecordingCallback callback) {
	std::lock_guard<std::recursive_mutex> lock(stateMutex_);
	recordingCallbacks_.push_back(std::move(callback));
}

void GpuTask::clearRecordingCallbacks() {
	std::lock_guard<std::recursive_mutex> lock(stateMutex_);
	recordingCallbacks_.clear();
}

void GpuTask::addRenderPassCallback(RecordingCallback callback) {
	std::lock_guard<std::recursive_mutex> lock(stateMutex_);
	renderPassCallbacks_.push_back(std::move(callback));
}

void GpuTask::clearRenderPassCallbacks() {
	std::lock_guard<std::recursive_mutex> lock(stateMutex_);
	renderPassCallbacks_.clear();
}

void GpuTask::beginDefaultRenderPass(VkCommandBuffer commandBuffer, uint32_t imageIndex) {
	if (graphicsPipelines_.empty()) {
		std::cerr << "GpuTask: No graphics pipeline available for render pass" << std::endl;
		return;
	}
	const bool usesSwapchain = graphicsPipelines_[0]->getSwapchain() != VK_NULL_HANDLE;
	beginGraphicsRenderPass(commandBuffer, imageIndex, usesSwapchain, VK_SUBPASS_CONTENTS_INLINE);
}

void GpuTask::endDefaultRenderPass(VkCommandBuffer commandBuffer) { vkCmdEndRenderPass(commandBuffer); }

descriptor::DescriptorSetManager* GpuTask::getDescriptorManager() { return &descriptorManager_; }

void GpuTask::enableDescriptorManager(bool enable) { useDescriptorManager_ = enable; }

query::QueryPool* GpuTask::createQueryPool(uint32_t queryCount) {
	if (!queryPool_.isValid())
		queryPool_ = query::createTimestampPool(gpu_, queryCount, maxFramesInFlight_); // a range per frame in flight
	return queryPool_.isValid() ? &queryPool_ : nullptr;
}

ComputePipeline* GpuTask::createComputePipeline(const std::string& name) {
	if (isBuilt_) {
		std::cerr << "GpuTask " << name_ << ": cannot add a pipeline to a built task. Call destroy() first." << std::endl;
		return nullptr;
	}
	auto  pipeline = std::make_unique<ComputePipeline>(gpu_, name);
	auto* ptr	   = pipeline.get();
	pipelines_.push_back(std::move(pipeline));
	return ptr;
}

GraphicsPipeline* GpuTask::createGraphicsPipeline(const std::string& name) {
	if (isBuilt_) {
		std::cerr << "GpuTask " << name_ << ": cannot add a pipeline to a built task. Call destroy() first." << std::endl;
		return nullptr;
	}
	auto  pipeline = std::make_unique<GraphicsPipeline>(gpu_, name);
	auto* ptr	   = pipeline.get();
	graphicsPipelines_.push_back(std::move(pipeline));
	return ptr;
}

void GpuTask::waitOffscreenFrame() {
	if (gpu_ && gpu_->device && fence_ != VK_NULL_HANDLE)
		vkWaitForFences(gpu_->device, 1, fence_.ptr(), VK_TRUE, UINT64_MAX);
}

void GpuTask::wait() {
	if (!gpu_ || !gpu_->device)
		return;
	if (fence_ != VK_NULL_HANDLE)
		vkWaitForFences(gpu_->device, 1, fence_.ptr(), VK_TRUE, UINT64_MAX);
	for (auto& pipeline : graphicsPipelines_)
		pipeline->waitFramesInFlight();
}

void GpuTask::pause() {
	setEnabled(false);
	// A frame being recorded ends first; then the frames it and the others submitted are waited for.
	std::lock_guard<std::mutex> lock(executionMutex_);
	wait();
}

void GpuTask::registerWithGPU() {
	if (!gpu_) {
		std::cerr << "Cannot register GpuTask: GPU is null" << std::endl;
		return;
	}

	const auto lock = gpu_->lockTasks();

	for (auto* task : gpu_->GpuTasks) {
		if (task == this) {
			return;
		}
	}

	gpu_->GpuTasks.push_back(this);
}

void GpuTask::unregisterFromGPU() {
	if (!gpu_) {
		return;
	}

	const auto lock = gpu_->lockTasks();
	auto	   it	= std::find(gpu_->GpuTasks.begin(), gpu_->GpuTasks.end(), this);
	if (it != gpu_->GpuTasks.end())
		gpu_->GpuTasks.erase(it);
}

#include "buffer/buffer.hpp"
#include "descriptor/descriptorSetManager.hpp"
#include "gpuTask.hpp"
#include "pipeline/graphicsPipeline.hpp"
#include "renderDevice.hpp"

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>
#include <vulkan/vulkan.h>

using namespace renderApi::gpuTask;

void GpuTask::beginGraphicsRenderPass(VkCommandBuffer commandBuffer, uint32_t imageIndex, bool usesSwapchain, VkSubpassContents contents) {
	auto& pipeline = *graphicsPipelines_[0];

	// One per attachment, in the order of the render pass: the color ones, then the depth one if any.
	std::vector<VkClearValue> clearValues(pipeline.getColorAttachmentCount());
	for (auto& value : clearValues)
		value.color = clearColor_;
	if (pipeline.hasDepth()) {
		VkClearValue depthClear{};
		depthClear.depthStencil = {1.0f, 0};
		clearValues.push_back(depthClear);
	}

	VkRenderPassBeginInfo renderPassInfo{};
	renderPassInfo.sType			 = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
	renderPassInfo.renderPass		 = pipeline.getRenderPass();
	renderPassInfo.framebuffer		 = usesSwapchain ? pipeline.getSwapchainFramebuffer(imageIndex) : pipeline.getFramebuffer();
	renderPassInfo.renderArea.offset = {0, 0};
	renderPassInfo.renderArea.extent = {pipeline.getWidth(), pipeline.getHeight()};
	renderPassInfo.clearValueCount	 = static_cast<uint32_t>(clearValues.size());
	renderPassInfo.pClearValues		 = clearValues.data();

	vkCmdBeginRenderPass(commandBuffer, &renderPassInfo, contents);
}

VkDescriptorSet GpuTask::descriptorSetFor(const GraphicsPipeline& pipeline) {
	if (!usesDescriptorManager())
		return VK_NULL_HANDLE;
	auto* set = descriptorManager_.getSet(pipeline.descriptorSetIndex_.value_or(0));
	return set ? set->getHandle() : VK_NULL_HANDLE;
}

bool GpuTask::usesSecondaries() const {
	if (graphicsPipelines_.size() > 1)
		return true;
	for (const auto& scb : secondaryCommandBuffers_)
		if (!scb.automatic && scb.enabled)
			return true;
	return false;
}

void GpuTask::drawMeshTasks(VkCommandBuffer commandBuffer) {
	if (meshTaskCountX_ == 0 || meshTaskCountY_ == 0 || meshTaskCountZ_ == 0) {
		std::cerr << "GpuTask: Mesh shader pipeline used but no task count set. Call setMeshTaskCount() or use classic draw." << std::endl;
		return;
	}
	if (!gpu_->cmdDrawMeshTasks) {
		std::cerr << "GpuTask: Mesh shader function not available" << std::endl;
		return;
	}
	gpu_->cmdDrawMeshTasks(commandBuffer, meshTaskCountX_, meshTaskCountY_, meshTaskCountZ_);
}

// A missing vertex buffer leaves its binding alone: binding VK_NULL_HANDLE needs the nullDescriptor feature.
void GpuTask::bindGeometry(VkCommandBuffer commandBuffer) {
	for (size_t i = 0; i < vertexBuffers_.size(); ++i) {
		if (!vertexBuffers_[i] || !vertexBuffers_[i]->isValid())
			continue;
		const VkBuffer	   buffer = vertexBuffers_[i]->getHandle();
		const VkDeviceSize offset = 0;
		vkCmdBindVertexBuffers(commandBuffer, static_cast<uint32_t>(i), 1, &buffer, &offset);
	}
	if (indexBuffer_ != nullptr && indexBuffer_->isValid())
		vkCmdBindIndexBuffer(commandBuffer, indexBuffer_->getHandle(), 0, indexType_);
}

void GpuTask::drawPipeline(VkCommandBuffer commandBuffer, GraphicsPipeline& pipeline) {
	vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline.getPipeline());
	if (pipeline.dynamicViewport_) { // the whole target (of the render pass it draws in), like a static viewport
		const GraphicsPipeline& target = pipeline.passOwner_ ? *pipeline.passOwner_ : pipeline;
		vkCmdSetViewport(commandBuffer, 0, 1, &target.viewport_);
		vkCmdSetScissor(commandBuffer, 0, 1, &target.scissor_);
	}

	const VkDescriptorSet descriptorSet = descriptorSetFor(pipeline);
	if (descriptorSet != VK_NULL_HANDLE)
		vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline.getLayout(), 0, 1, &descriptorSet, 0, nullptr);
	gpu_->bindless.bind(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline.getLayout());

	for (const auto& pc : pushConstants_)
		vkCmdPushConstants(commandBuffer, pipeline.getLayout(), pc.stageFlags, pc.offset, pc.size, pc.data.data());

	const bool indexed = indexBuffer_ != nullptr && indexBuffer_->isValid();
	if (pipeline.isUsingMeshShader()) {
		drawMeshTasks(commandBuffer);
	} else if (indirectBuffer_ != nullptr && indirectBuffer_->isValid() && indirectDrawCount_ > 0) {
		if (indexed)
			vkCmdDrawIndexedIndirect(commandBuffer, indirectBuffer_->getHandle(), 0, indirectDrawCount_, sizeof(VkDrawIndexedIndirectCommand));
		else
			vkCmdDrawIndirect(commandBuffer, indirectBuffer_->getHandle(), 0, indirectDrawCount_, sizeof(VkDrawIndirectCommand));
	} else if (indexed) {
		vkCmdDrawIndexed(commandBuffer, indexCount_, instanceCount_, firstIndex_, vertexOffset_, firstInstance_);
	} else {
		vkCmdDraw(commandBuffer, vertexCount_, instanceCount_, firstVertex_, firstInstance_);
	}
}

void GpuTask::recordGraphicsInline(VkCommandBuffer commandBuffer, uint32_t imageIndex, bool usesSwapchain) {
	beginGraphicsRenderPass(commandBuffer, imageIndex, usesSwapchain, VK_SUBPASS_CONTENTS_INLINE);
	bindGeometry(commandBuffer);

	for (auto& pipeline : graphicsPipelines_)
		if (pipeline->isEnabled())
			drawPipeline(commandBuffer, *pipeline);

	for (const auto& callback : renderPassCallbacks_)
		callback(commandBuffer, currentFrame_, imageIndex);

	vkCmdEndRenderPass(commandBuffer);
}

void GpuTask::recordPipelineSecondary(VkCommandBuffer secondaryBuffer, GraphicsPipeline& pipeline) {
	bindGeometry(secondaryBuffer);
	drawPipeline(secondaryBuffer, pipeline);
}

// Each pipeline is recorded in its own buffer for the current frame in flight, then the buffers
// the user recorded run after them. The render pass callbacks are not run: a render pass with
// secondary buffers takes no inline commands.
void GpuTask::recordGraphicsSecondary(VkCommandBuffer commandBuffer, uint32_t imageIndex, bool usesSwapchain) {
	beginGraphicsRenderPass(commandBuffer, imageIndex, usesSwapchain, VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);

	std::vector<VkCommandBuffer> secondariesToExecute;

	VkCommandBufferInheritanceInfo inheritanceInfo{};
	inheritanceInfo.sType		= VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
	inheritanceInfo.renderPass	= graphicsPipelines_[0]->getRenderPass();
	inheritanceInfo.subpass		= 0;
	inheritanceInfo.framebuffer = usesSwapchain ? graphicsPipelines_[0]->getSwapchainFramebuffer(imageIndex) : graphicsPipelines_[0]->getFramebuffer();

	VkCommandBufferBeginInfo beginInfo{};
	beginInfo.sType			   = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
	beginInfo.flags			   = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT | VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	beginInfo.pInheritanceInfo = &inheritanceInfo;

	for (size_t pipelineIdx = 0; pipelineIdx < graphicsPipelines_.size(); ++pipelineIdx) {
		auto& pipeline = *graphicsPipelines_[pipelineIdx];
		if (!pipeline.isEnabled())
			continue;

		const std::string bufferName	  = "pipeline_" + std::to_string(pipelineIdx);
		VkCommandBuffer	  secondaryBuffer = VK_NULL_HANDLE;
		for (const auto& scb : secondaryCommandBuffers_) {
			if (scb.automatic && scb.name == bufferName && scb.enabled) {
				secondaryBuffer = scb.buffers[currentFrame_];
				break;
			}
		}
		if (secondaryBuffer == VK_NULL_HANDLE)
			continue;

		vkResetCommandBuffer(secondaryBuffer, 0);
		if (vkBeginCommandBuffer(secondaryBuffer, &beginInfo) == VK_SUCCESS) {
			recordPipelineSecondary(secondaryBuffer, pipeline);
			if (vkEndCommandBuffer(secondaryBuffer) == VK_SUCCESS)
				secondariesToExecute.push_back(secondaryBuffer);
		}
	}

	for (const auto& scb : secondaryCommandBuffers_)
		if (!scb.automatic && scb.enabled && !scb.buffers.empty())
			secondariesToExecute.push_back(scb.buffers[0]);

	if (!secondariesToExecute.empty())
		vkCmdExecuteCommands(commandBuffer, static_cast<uint32_t>(secondariesToExecute.size()), secondariesToExecute.data());

	vkCmdEndRenderPass(commandBuffer);
}

#include "pipeline/graphicsPipeline.hpp"

#include "buffer/buffer.hpp"
#include "device/renderDevice.hpp"
#include "graphicsPipeline.hpp"
#include "utils/extMeshShaderCompat.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <optional>
#include <vector>
#include <vulkan/vulkan.h>
#include <vulkan/vulkan_core.h>

using namespace renderApi::gpuTask;
using namespace renderApi;

void GraphicsPipeline::setVertexInputState(const VkPipelineVertexInputStateCreateInfo& vertexInputInfo) { vertexInputInfo_ = vertexInputInfo; }

void GraphicsPipeline::setInputAssemblyState(const VkPipelineInputAssemblyStateCreateInfo& inputAssemblyInfo) {
	inputAssemblyInfo_ = inputAssemblyInfo;
}

void GraphicsPipeline::setViewport(uint32_t width, uint32_t height, float x, float y) {
	viewport_.x		   = x;
	viewport_.y		   = y;
	viewport_.width	   = static_cast<float>(width);
	viewport_.height   = static_cast<float>(height);
	viewport_.minDepth = 0.0f;
	viewport_.maxDepth = 1.0f;

	scissor_.extent.width  = width;
	scissor_.extent.height = height;
}

void GraphicsPipeline::setRasterizer(VkPolygonMode polygonMode, VkCullModeFlags cullMode, VkFrontFace frontFace) {
	rasterizer_.polygonMode = polygonMode;
	rasterizer_.cullMode	= cullMode;
	rasterizer_.frontFace	= frontFace;
}

void GraphicsPipeline::setMultisampling(VkSampleCountFlagBits samples) { multisampling_.rasterizationSamples = samples; }

void GraphicsPipeline::setDepthStencil(bool depthTestEnable, bool depthWriteEnable, VkCompareOp depthCompareOp) {
	depthStencil_.depthTestEnable  = depthTestEnable;
	depthStencil_.depthWriteEnable = depthWriteEnable;
	depthStencil_.depthCompareOp   = depthCompareOp;
}

void GraphicsPipeline::addVertexBinding(uint32_t binding, uint32_t stride, VkVertexInputRate inputRate) {
	VkVertexInputBindingDescription desc{};
	desc.binding   = binding;
	desc.stride	   = stride;
	desc.inputRate = inputRate;
	vertexBindings_.push_back(desc);
}

void GraphicsPipeline::addVertexAttribute(uint32_t location, uint32_t binding, VkFormat format, uint32_t offset) {
	VkVertexInputAttributeDescription desc{};
	desc.location = location;
	desc.binding  = binding;
	desc.format	  = format;
	desc.offset	  = offset;
	vertexAttributes_.push_back(desc);
}

void GraphicsPipeline::setColorBlendAttachment(bool blendEnable, VkColorComponentFlags colorWriteMask) {
	colorBlendAttachment_.blendEnable		  = blendEnable;
	colorBlendAttachment_.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
	colorBlendAttachment_.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
	colorBlendAttachment_.colorBlendOp		  = VK_BLEND_OP_ADD;
	colorBlendAttachment_.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
	colorBlendAttachment_.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
	colorBlendAttachment_.alphaBlendOp		  = VK_BLEND_OP_ADD;
	colorBlendAttachment_.colorWriteMask	  = colorWriteMask; // used for every color attachment by build()
}

void GraphicsPipeline::setColorFormat(VkFormat format) {
	if (!colorFormats_.empty()) {
		colorFormats_[0] = format;
	}
}

void GraphicsPipeline::setDepthFormat(VkFormat format) { depthFormat_ = format; }

void GraphicsPipeline::addPushConstantRange(VkShaderStageFlags stageFlags, uint32_t offset, uint32_t size) {
	VkPushConstantRange range{};
	range.stageFlags = stageFlags;
	range.offset	 = offset;
	range.size		 = size;
	pushConstantRanges_.push_back(range);
}

void GraphicsPipeline::setColorAttachmentCount(uint32_t count) {
	colorAttachmentCount_ = count;
	colorFormats_.resize(count, VK_FORMAT_R8G8B8A8_UNORM);
}

void GraphicsPipeline::setColorAttachmentFormat(uint32_t index, VkFormat format) {
	if (index >= colorFormats_.size()) {
		colorFormats_.resize(index + 1, VK_FORMAT_R8G8B8A8_UNORM);
	}
	colorFormats_[index]  = format;
	colorAttachmentCount_ = std::max(colorAttachmentCount_, index + 1);
}

void GraphicsPipeline::setOutputTarget(OutputTarget target) { outputTarget_ = target; }

void GraphicsPipeline::setSurface(VkSurfaceKHR surface, std::function<VkExtent2D()> getDrawableSize) {
	surface_		 = vk::Surface(gpu_->instance, surface);
	getDrawableSize_ = std::move(getDrawableSize);
}

void GraphicsPipeline::setPresentMode(VkPresentModeKHR mode) { preferredPresentMode_ = mode; }

void GraphicsPipeline::setSwapchainImageCount(uint32_t count) { requestedImageCount_ = count; }

VkFramebuffer GraphicsPipeline::getSwapchainFramebuffer(uint32_t index) const {
	if (index < swapchainFramebuffers_.size()) {
		return swapchainFramebuffers_[index];
	}
	return VK_NULL_HANDLE;
}

uint32_t GraphicsPipeline::getSwapchainImageCount() const { return static_cast<uint32_t>(swapchainImages_.size()); }

VkImage GraphicsPipeline::getSwapchainImage(uint32_t index) const {
	if (index < swapchainImages_.size()) {
		return swapchainImages_[index];
	}
	return VK_NULL_HANDLE;
}

// Submitted to the graphics queue like the frames: it copies what the frames submitted before it
// rendered, and the frames after it wait for the copy (the barriers below).
std::optional<Buffer> GraphicsPipeline::getOutputImageToBuffer() {
	if (!gpu_ || !gpu_->device) {
		std::cerr << "Cannot get output image: pipeline not initialized" << std::endl;
		return std::nullopt;
	}

	const VkImage outputImage = getColorImage(0);
	if (outputImage == VK_NULL_HANDLE) {
		std::cerr << "GraphicsPipeline: No color image to copy from" << std::endl;
		return std::nullopt;
	}
	const uint32_t pixelSize = formatBytesPerPixel(getColorFormat(0));
	if (pixelSize == 0) {
		std::cerr << "GraphicsPipeline: getOutputImageToBuffer does not know the size of the color format" << std::endl;
		return std::nullopt;
	}

	const VkDeviceSize imageSize	= static_cast<VkDeviceSize>(width_) * height_ * pixelSize;
	Buffer			   outputBuffer = createStagingBuffer(gpu_, imageSize);
	if (!outputBuffer.isValid())
		return std::nullopt;

	device::OneTimeCommands cmdBuffer(*gpu_);

	VkImageMemoryBarrier barrier{};
	barrier.sType							= VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
	barrier.oldLayout						= VK_IMAGE_LAYOUT_GENERAL; // the final layout of the render pass
	barrier.newLayout						= VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
	barrier.srcQueueFamilyIndex				= VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex				= VK_QUEUE_FAMILY_IGNORED;
	barrier.image							= outputImage;
	barrier.subresourceRange.aspectMask		= VK_IMAGE_ASPECT_COLOR_BIT;
	barrier.subresourceRange.baseMipLevel	= 0;
	barrier.subresourceRange.levelCount		= 1;
	barrier.subresourceRange.baseArrayLayer = 0;
	barrier.subresourceRange.layerCount		= 1;
	barrier.srcAccessMask					= VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
	barrier.dstAccessMask					= VK_ACCESS_TRANSFER_READ_BIT;

	vkCmdPipelineBarrier(cmdBuffer, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);

	VkBufferImageCopy region{};
	region.imageSubresource.aspectMask	   = VK_IMAGE_ASPECT_COLOR_BIT;
	region.imageSubresource.mipLevel	   = 0;
	region.imageSubresource.baseArrayLayer = 0;
	region.imageSubresource.layerCount	   = 1;
	region.imageOffset					   = {0, 0, 0};
	region.imageExtent					   = {width_, height_, 1};

	vkCmdCopyImageToBuffer(cmdBuffer, outputImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, outputBuffer.getHandle(), 1, &region);

	barrier.oldLayout	  = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
	barrier.newLayout	  = VK_IMAGE_LAYOUT_GENERAL;
	barrier.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
	barrier.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;

	vkCmdPipelineBarrier(
			cmdBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);

	if (!cmdBuffer.submit())
		return std::nullopt;

	return outputBuffer;
}

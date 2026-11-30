#include "image.hpp"

#include "buffer/buffer.hpp"
#include "renderDevice.hpp"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <vulkan/vulkan_core.h>

using namespace renderApi;

// A sampled image may be read by any shader stage.
static constexpr VkPipelineStageFlags kShaderReadStages =
		VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

void Image::transitionLayout(VkCommandBuffer cmd, ImageLayout newLayout) {
	VkImageMemoryBarrier barrier{};
	barrier.sType							= VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
	barrier.oldLayout						= convertLayout(currentLayout_);
	barrier.newLayout						= convertLayout(newLayout);
	barrier.srcQueueFamilyIndex				= VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex				= VK_QUEUE_FAMILY_IGNORED;
	barrier.image							= image_;
	barrier.subresourceRange.aspectMask		= getBarrierAspect();
	barrier.subresourceRange.baseMipLevel	= 0;
	barrier.subresourceRange.levelCount		= mipLevels_;
	barrier.subresourceRange.baseArrayLayer = 0;
	barrier.subresourceRange.layerCount		= arrayLayers_;

	VkPipelineStageFlags srcStage;
	VkPipelineStageFlags dstStage;

	if (currentLayout_ == ImageLayout::UNDEFINED && newLayout == ImageLayout::TRANSFER_DST) {
		barrier.srcAccessMask = 0;
		barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
		srcStage			  = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
		dstStage			  = VK_PIPELINE_STAGE_TRANSFER_BIT;
	} else if (currentLayout_ == ImageLayout::TRANSFER_DST && newLayout == ImageLayout::SHADER_READ_ONLY) {
		barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
		barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
		srcStage			  = VK_PIPELINE_STAGE_TRANSFER_BIT;
		dstStage			  = kShaderReadStages;
	} else if (currentLayout_ == ImageLayout::UNDEFINED && newLayout == ImageLayout::DEPTH_STENCIL_ATTACHMENT) {
		barrier.srcAccessMask = 0;
		barrier.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
		srcStage			  = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
		dstStage			  = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
	} else if (currentLayout_ == ImageLayout::UNDEFINED && newLayout == ImageLayout::COLOR_ATTACHMENT) {
		barrier.srcAccessMask = 0;
		barrier.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
		srcStage			  = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
		dstStage			  = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
	} else if (currentLayout_ == ImageLayout::COLOR_ATTACHMENT && newLayout == ImageLayout::SHADER_READ_ONLY) {
		barrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
		barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
		srcStage			  = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
		dstStage			  = kShaderReadStages;
	} else if (currentLayout_ == ImageLayout::COLOR_ATTACHMENT && newLayout == ImageLayout::TRANSFER_SRC) {
		barrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
		barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
		srcStage			  = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
		dstStage			  = VK_PIPELINE_STAGE_TRANSFER_BIT;
	} else if (currentLayout_ == ImageLayout::TRANSFER_SRC && newLayout == ImageLayout::SHADER_READ_ONLY) {
		barrier.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
		barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
		srcStage			  = VK_PIPELINE_STAGE_TRANSFER_BIT;
		dstStage			  = kShaderReadStages;
	} else if (currentLayout_ == ImageLayout::SHADER_READ_ONLY && newLayout == ImageLayout::TRANSFER_DST) {
		barrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
		barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
		srcStage			  = kShaderReadStages;
		dstStage			  = VK_PIPELINE_STAGE_TRANSFER_BIT;
	} else if (currentLayout_ == ImageLayout::COLOR_ATTACHMENT && newLayout == ImageLayout::PRESENT_SRC) {
		barrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
		barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
		srcStage			  = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
		dstStage			  = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
	} else {
		// General transition
		barrier.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
		barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
		srcStage			  = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
		dstStage			  = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
	}

	vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &barrier);

	currentLayout_ = newLayout;
}

bool Image::transitionLayout(ImageLayout newLayout) {
	if (!isValid())
		return false;
	device::OneTimeCommands cmd(*gpu_);
	transitionLayout(cmd, newLayout);
	return cmd.submit();
}

bool Image::uploadDataStaged(const void* data, size_t size) {
	if (!isValid() || !data)
		return false;

	const size_t expected = levelZeroSize();
	if (expected != 0 && size < expected) {
		std::cerr << "Image: upload of " << size << " bytes, level 0 needs " << expected << std::endl;
		return false;
	}
	const size_t copySize = expected != 0 ? expected : size;

	Buffer staging = createStagingBuffer(gpu_, copySize);
	if (!staging.isValid() || !staging.upload(data, copySize))
		return false;

	device::OneTimeCommands cmd(*gpu_);

	transitionLayout(cmd, ImageLayout::TRANSFER_DST);

	VkBufferImageCopy region{};
	region.imageSubresource.aspectMask	   = aspectMask_;
	region.imageSubresource.mipLevel	   = 0;
	region.imageSubresource.baseArrayLayer = 0;
	region.imageSubresource.layerCount	   = arrayLayers_;
	region.imageOffset					   = {0, 0, 0};
	region.imageExtent					   = {width_, height_, depth_};

	vkCmdCopyBufferToImage(cmd, staging.getHandle(), image_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

	// The other levels are made from level 0, each half the one above, for every layer. Without
	// that (3D images, formats that cannot be filtered) they stay undefined.
	if (mipLevels_ > 1 && type_ != ImageType::IMAGE_3D && recordMipmaps(cmd))
		return cmd.submit();
	if (mipLevels_ > 1)
		std::cerr << "Image: mip levels not made, only level 0 holds the data" << std::endl;
	transitionLayout(cmd, ImageLayout::SHADER_READ_ONLY);
	return cmd.submit();
}

bool Image::generateMipmaps() {
	if (!isValid())
		return false;
	if (mipLevels_ <= 1)
		return true;
	device::OneTimeCommands cmd(*gpu_);
	return recordMipmaps(cmd) && cmd.submit();
}

// Level 0 in TRANSFER_DST on entry; every level in SHADER_READ_ONLY on exit.
bool Image::recordMipmaps(VkCommandBuffer cmd) {
	VkFormatProperties properties;
	vkGetPhysicalDeviceFormatProperties(gpu_->physicalDevice, format_, &properties);
	if (!(properties.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT)) {
		std::cerr << "Image: format " << format_ << " cannot be blitted with linear filtering, no mip levels" << std::endl;
		return false;
	}

	VkImageMemoryBarrier barrier{};
	barrier.sType							= VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
	barrier.image							= image_;
	barrier.srcQueueFamilyIndex				= VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex				= VK_QUEUE_FAMILY_IGNORED;
	barrier.subresourceRange.aspectMask		= aspectMask_;
	barrier.subresourceRange.baseArrayLayer = 0;
	barrier.subresourceRange.layerCount		= arrayLayers_;
	barrier.subresourceRange.levelCount		= 1;

	// The levels above 0 are still UNDEFINED: they become blit destinations.
	barrier.subresourceRange.baseMipLevel = 1;
	barrier.subresourceRange.levelCount	  = mipLevels_ - 1;
	barrier.oldLayout					  = VK_IMAGE_LAYOUT_UNDEFINED;
	barrier.newLayout					  = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	barrier.srcAccessMask				  = 0;
	barrier.dstAccessMask				  = VK_ACCESS_TRANSFER_WRITE_BIT;
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
	barrier.subresourceRange.levelCount = 1;

	int32_t mipWidth  = static_cast<int32_t>(width_);
	int32_t mipHeight = static_cast<int32_t>(height_);

	for (uint32_t i = 1; i < mipLevels_; i++) {
		barrier.subresourceRange.baseMipLevel = i - 1;
		barrier.oldLayout					  = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
		barrier.newLayout					  = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
		barrier.srcAccessMask				  = VK_ACCESS_TRANSFER_WRITE_BIT;
		barrier.dstAccessMask				  = VK_ACCESS_TRANSFER_READ_BIT;
		vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);

		VkImageBlit blit{};
		blit.srcOffsets[0]				   = {0, 0, 0};
		blit.srcOffsets[1]				   = {mipWidth, mipHeight, 1};
		blit.srcSubresource.aspectMask	   = aspectMask_;
		blit.srcSubresource.mipLevel	   = i - 1;
		blit.srcSubresource.baseArrayLayer = 0;
		blit.srcSubresource.layerCount	   = arrayLayers_;
		blit.dstOffsets[0]				   = {0, 0, 0};
		blit.dstOffsets[1]				   = {mipWidth > 1 ? mipWidth / 2 : 1, mipHeight > 1 ? mipHeight / 2 : 1, 1};
		blit.dstSubresource.aspectMask	   = aspectMask_;
		blit.dstSubresource.mipLevel	   = i;
		blit.dstSubresource.baseArrayLayer = 0;
		blit.dstSubresource.layerCount	   = arrayLayers_;
		vkCmdBlitImage(cmd, image_, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, image_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);

		barrier.oldLayout	  = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
		barrier.newLayout	  = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		barrier.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
		barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
		vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, kShaderReadStages, 0, 0, nullptr, 0, nullptr, 1, &barrier);

		if (mipWidth > 1) mipWidth /= 2;
		if (mipHeight > 1) mipHeight /= 2;
	}

	barrier.subresourceRange.baseMipLevel = mipLevels_ - 1;
	barrier.oldLayout					  = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	barrier.newLayout					  = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	barrier.srcAccessMask				  = VK_ACCESS_TRANSFER_WRITE_BIT;
	barrier.dstAccessMask				  = VK_ACCESS_SHADER_READ_BIT;
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, kShaderReadStages, 0, 0, nullptr, 0, nullptr, 1, &barrier);

	currentLayout_ = ImageLayout::SHADER_READ_ONLY;
	return true;
}

bool Image::copyToBuffer(Buffer& buffer) {
	if (!isValid() || !buffer.isValid())
		return false;
	const size_t needed = levelZeroSize();
	if (needed != 0 && buffer.getSize() < needed) {
		std::cerr << "Image: copyToBuffer needs a buffer of " << needed << " bytes" << std::endl;
		return false;
	}

	const ImageLayout previous = currentLayout_;
	device::OneTimeCommands cmd(*gpu_);
	transitionLayout(cmd, ImageLayout::TRANSFER_SRC);

	VkBufferImageCopy region{};
	region.imageSubresource.aspectMask	   = aspectMask_;
	region.imageSubresource.mipLevel	   = 0;
	region.imageSubresource.baseArrayLayer = 0;
	region.imageSubresource.layerCount	   = arrayLayers_;
	region.imageOffset					   = {0, 0, 0};
	region.imageExtent					   = {width_, height_, depth_};
	vkCmdCopyImageToBuffer(cmd, image_, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer.getHandle(), 1, &region);

	if (previous != ImageLayout::UNDEFINED && previous != ImageLayout::TRANSFER_SRC)
		transitionLayout(cmd, previous);
	return cmd.submit();
}

bool Image::copyFromBuffer(const Buffer& buffer) {
	if (!isValid() || !buffer.isValid())
		return false;
	const size_t needed = levelZeroSize();
	if (needed != 0 && buffer.getSize() < needed) {
		std::cerr << "Image: copyFromBuffer needs a buffer of " << needed << " bytes" << std::endl;
		return false;
	}

	device::OneTimeCommands cmd(*gpu_);
	transitionLayout(cmd, ImageLayout::TRANSFER_DST);

	VkBufferImageCopy region{};
	region.imageSubresource.aspectMask	   = aspectMask_;
	region.imageSubresource.mipLevel	   = 0;
	region.imageSubresource.baseArrayLayer = 0;
	region.imageSubresource.layerCount	   = arrayLayers_;
	region.imageOffset					   = {0, 0, 0};
	region.imageExtent					   = {width_, height_, depth_};
	vkCmdCopyBufferToImage(cmd, buffer.getHandle(), image_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

	transitionLayout(cmd, ImageLayout::SHADER_READ_ONLY);
	return cmd.submit();
}

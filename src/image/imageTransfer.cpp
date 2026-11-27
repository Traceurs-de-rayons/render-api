#include "image.hpp"

#include "buffer/buffer.hpp"
#include "renderDevice.hpp"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <vulkan/vulkan_core.h>

using namespace renderApi;

void Image::transitionLayout(VkCommandBuffer cmd, ImageLayout newLayout) {
	VkImageMemoryBarrier barrier{};
	barrier.sType							= VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
	barrier.oldLayout						= convertLayout(currentLayout_);
	barrier.newLayout						= convertLayout(newLayout);
	barrier.srcQueueFamilyIndex				= VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex				= VK_QUEUE_FAMILY_IGNORED;
	barrier.image							= image_;
	barrier.subresourceRange.aspectMask		= aspectMask_;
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
		dstStage			  = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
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
		dstStage			  = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
	} else if (currentLayout_ == ImageLayout::COLOR_ATTACHMENT && newLayout == ImageLayout::TRANSFER_SRC) {
		barrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
		barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
		srcStage			  = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
		dstStage			  = VK_PIPELINE_STAGE_TRANSFER_BIT;
	} else if (currentLayout_ == ImageLayout::TRANSFER_SRC && newLayout == ImageLayout::SHADER_READ_ONLY) {
		barrier.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
		barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
		srcStage			  = VK_PIPELINE_STAGE_TRANSFER_BIT;
		dstStage			  = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
	} else if (currentLayout_ == ImageLayout::SHADER_READ_ONLY && newLayout == ImageLayout::TRANSFER_DST) {
		barrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
		barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
		srcStage			  = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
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

void Image::transitionLayout(ImageLayout newLayout) {
	VkCommandBuffer cmd = gpu_->beginOneTimeCommands();
	transitionLayout(cmd, newLayout);
	gpu_->endOneTimeCommands(cmd);
}

bool Image::uploadData(const void* data, size_t size) {
	return uploadDataStaged(data, size);
}

bool Image::uploadDataStaged(const void* data, size_t size) {
	if (!isValid() || !data) return false;

	Buffer staging;
	if (!staging.create(gpu_, size, BufferType::STAGING, BufferUsage::STREAM)) {
		return false;
	}

	staging.upload(data, size);

	VkCommandBuffer cmd = gpu_->beginOneTimeCommands();

	transitionLayout(cmd, ImageLayout::TRANSFER_DST);

	VkBufferImageCopy region{};
	region.bufferOffset						= 0;
	region.bufferRowLength					= 0;
	region.bufferImageHeight				= 0;
	region.imageSubresource.aspectMask		= aspectMask_;
	region.imageSubresource.mipLevel		= 0;
	region.imageSubresource.baseArrayLayer	= 0;
	region.imageSubresource.layerCount		= arrayLayers_;
	region.imageOffset						= {0, 0, 0};
	region.imageExtent						= {width_, height_, depth_};

	vkCmdCopyBufferToImage(cmd, staging.getHandle(), image_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

	// With mip levels, the upload is the first one and the others are made from it, each half
	// the one above (generateMipmaps leaves the whole image ready to be read).
	if (mipLevels_ > 1 && arrayLayers_ == 1 && type_ == ImageType::IMAGE_2D) {
		gpu_->endOneTimeCommands(cmd);
		generateMipmaps();
		return true;
	}
	transitionLayout(cmd, ImageLayout::SHADER_READ_ONLY);

	gpu_->endOneTimeCommands(cmd);

	return true;
}

void Image::generateMipmaps() {
	if (mipLevels_ <= 1) return;

	VkCommandBuffer cmd = gpu_->beginOneTimeCommands();

	VkImageMemoryBarrier barrier{};
	barrier.sType							= VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
	barrier.image							= image_;
	barrier.srcQueueFamilyIndex				= VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex				= VK_QUEUE_FAMILY_IGNORED;
	barrier.subresourceRange.aspectMask		= VK_IMAGE_ASPECT_COLOR_BIT;
	barrier.subresourceRange.baseArrayLayer = 0;
	barrier.subresourceRange.layerCount		= arrayLayers_;
	barrier.subresourceRange.levelCount		= 1;

	int32_t mipWidth  = width_;
	int32_t mipHeight = height_;

	for (uint32_t i = 1; i < mipLevels_; i++) {
		barrier.subresourceRange.baseMipLevel = i - 1;
		barrier.oldLayout					  = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
		barrier.newLayout					  = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
		barrier.srcAccessMask				  = VK_ACCESS_TRANSFER_WRITE_BIT;
		barrier.dstAccessMask				  = VK_ACCESS_TRANSFER_READ_BIT;

		vkCmdPipelineBarrier(cmd,
							 VK_PIPELINE_STAGE_TRANSFER_BIT,
							 VK_PIPELINE_STAGE_TRANSFER_BIT,
							 0,
							 0,
							 nullptr,
							 0,
							 nullptr,
							 1,
							 &barrier);

		VkImageBlit blit{};
		blit.srcOffsets[0]					 = {0, 0, 0};
		blit.srcOffsets[1]					 = {mipWidth, mipHeight, 1};
		blit.srcSubresource.aspectMask		 = VK_IMAGE_ASPECT_COLOR_BIT;
		blit.srcSubresource.mipLevel		 = i - 1;
		blit.srcSubresource.baseArrayLayer	 = 0;
		blit.srcSubresource.layerCount		 = arrayLayers_;
		blit.dstOffsets[0]					 = {0, 0, 0};
		blit.dstOffsets[1]					 = {mipWidth > 1 ? mipWidth / 2 : 1, mipHeight > 1 ? mipHeight / 2 : 1, 1};
		blit.dstSubresource.aspectMask		 = VK_IMAGE_ASPECT_COLOR_BIT;
		blit.dstSubresource.mipLevel		 = i;
		blit.dstSubresource.baseArrayLayer	 = 0;
		blit.dstSubresource.layerCount		 = arrayLayers_;

		vkCmdBlitImage(cmd,
					   image_,
					   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
					   image_,
					   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
					   1,
					   &blit,
					   VK_FILTER_LINEAR);

		barrier.oldLayout	  = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
		barrier.newLayout	  = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		barrier.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
		barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

		vkCmdPipelineBarrier(cmd,
							 VK_PIPELINE_STAGE_TRANSFER_BIT,
							 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
							 0,
							 0,
							 nullptr,
							 0,
							 nullptr,
							 1,
							 &barrier);

		if (mipWidth > 1) mipWidth /= 2;
		if (mipHeight > 1) mipHeight /= 2;
	}

	barrier.subresourceRange.baseMipLevel = mipLevels_ - 1;
	barrier.oldLayout					  = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	barrier.newLayout					  = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	barrier.srcAccessMask				  = VK_ACCESS_TRANSFER_WRITE_BIT;
	barrier.dstAccessMask				  = VK_ACCESS_SHADER_READ_BIT;

	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);

	gpu_->endOneTimeCommands(cmd);

	currentLayout_ = ImageLayout::SHADER_READ_ONLY;
}

void Image::copyToBuffer(Buffer& buffer) {
	VkCommandBuffer cmd = gpu_->beginOneTimeCommands();

	transitionLayout(cmd, ImageLayout::TRANSFER_SRC);

	VkBufferImageCopy region{};
	region.bufferOffset						= 0;
	region.bufferRowLength					= 0;
	region.bufferImageHeight				= 0;
	region.imageSubresource.aspectMask		= aspectMask_;
	region.imageSubresource.mipLevel		= 0;
	region.imageSubresource.baseArrayLayer	= 0;
	region.imageSubresource.layerCount		= arrayLayers_;
	region.imageOffset						= {0, 0, 0};
	region.imageExtent						= {width_, height_, depth_};

	vkCmdCopyImageToBuffer(cmd, image_, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer.getHandle(), 1, &region);

	gpu_->endOneTimeCommands(cmd);
}

void Image::copyFromBuffer(const Buffer& buffer) {
	VkCommandBuffer cmd = gpu_->beginOneTimeCommands();

	transitionLayout(cmd, ImageLayout::TRANSFER_DST);

	VkBufferImageCopy region{};
	region.bufferOffset						= 0;
	region.bufferRowLength					= 0;
	region.bufferImageHeight				= 0;
	region.imageSubresource.aspectMask		= aspectMask_;
	region.imageSubresource.mipLevel		= 0;
	region.imageSubresource.baseArrayLayer	= 0;
	region.imageSubresource.layerCount		= arrayLayers_;
	region.imageOffset						= {0, 0, 0};
	region.imageExtent						= {width_, height_, depth_};

	vkCmdCopyBufferToImage(cmd, buffer.getHandle(), image_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

	transitionLayout(cmd, ImageLayout::SHADER_READ_ONLY);

	gpu_->endOneTimeCommands(cmd);
}

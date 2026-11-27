#include "buffer/buffer.hpp"
#include "device/renderDevice.hpp"
#include "pipeline/graphicsPipeline.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <optional>
#include <vector>
#include <vulkan/vulkan.h>
#include <vulkan/vulkan_core.h>

using namespace renderApi::gpuTask;

// Color and depth images of an offscreen target, and the framebuffer rendering into them.
bool GraphicsPipeline::createAttachments(uint32_t width, uint32_t height) {
	colorImages_.resize(colorAttachmentCount_);
	colorImageViews_.resize(colorAttachmentCount_);
	colorImageMemories_.resize(colorAttachmentCount_);

	for (uint32_t i = 0; i < colorAttachmentCount_; ++i) {
		VkImageCreateInfo imageInfo{};
		imageInfo.sType			= VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
		imageInfo.imageType		= VK_IMAGE_TYPE_2D;
		imageInfo.extent.width	= width;
		imageInfo.extent.height = height;
		imageInfo.extent.depth	= 1;
		imageInfo.mipLevels		= 1;
		imageInfo.arrayLayers	= 1;
		imageInfo.format		= colorFormats_[i];
		imageInfo.tiling		= VK_IMAGE_TILING_OPTIMAL;
		imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
		imageInfo.usage			= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
		imageInfo.samples		= multisampling_.rasterizationSamples;
		imageInfo.sharingMode	= VK_SHARING_MODE_EXCLUSIVE;

		if (vkCreateImage(gpu_->device, &imageInfo, nullptr, &colorImages_[i]) != VK_SUCCESS) {
			std::cerr << "GraphicsPipeline: Failed to create color image " << i << std::endl;
			return false;
		}

		VkMemoryRequirements memRequirements;
		vkGetImageMemoryRequirements(gpu_->device, colorImages_[i], &memRequirements);

		VkMemoryAllocateInfo allocInfo{};
		allocInfo.sType			  = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
		allocInfo.allocationSize  = memRequirements.size;
		allocInfo.memoryTypeIndex = device::findMemoryType(gpu_->physicalDevice, memRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

		if (vkAllocateMemory(gpu_->device, &allocInfo, nullptr, &colorImageMemories_[i]) != VK_SUCCESS) {
			std::cerr << "GraphicsPipeline: Failed to allocate color image memory " << i << std::endl;
			return false;
		}

		vkBindImageMemory(gpu_->device, colorImages_[i], colorImageMemories_[i], 0);

		VkImageViewCreateInfo colorViewInfo{};
		colorViewInfo.sType							  = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
		colorViewInfo.image							  = colorImages_[i];
		colorViewInfo.viewType						  = VK_IMAGE_VIEW_TYPE_2D;
		colorViewInfo.format						  = colorFormats_[i];
		colorViewInfo.subresourceRange.aspectMask	  = VK_IMAGE_ASPECT_COLOR_BIT;
		colorViewInfo.subresourceRange.baseMipLevel	  = 0;
		colorViewInfo.subresourceRange.levelCount	  = 1;
		colorViewInfo.subresourceRange.baseArrayLayer = 0;
		colorViewInfo.subresourceRange.layerCount	  = 1;

		if (vkCreateImageView(gpu_->device, &colorViewInfo, nullptr, &colorImageViews_[i]) != VK_SUCCESS) {
			std::cerr << "GraphicsPipeline: Failed to create color image view " << i << std::endl;
			return false;
		}
	}

	VkImageCreateInfo depthImageInfo{};
	depthImageInfo.sType		 = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
	depthImageInfo.imageType	 = VK_IMAGE_TYPE_2D;
	depthImageInfo.extent.width	 = width;
	depthImageInfo.extent.height = height;
	depthImageInfo.extent.depth	 = 1;
	depthImageInfo.mipLevels	 = 1;
	depthImageInfo.arrayLayers	 = 1;
	depthImageInfo.format		 = depthFormat_;
	depthImageInfo.tiling		 = VK_IMAGE_TILING_OPTIMAL;
	depthImageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	depthImageInfo.usage		 = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
	depthImageInfo.samples		 = multisampling_.rasterizationSamples;
	depthImageInfo.sharingMode	 = VK_SHARING_MODE_EXCLUSIVE;

	if (vkCreateImage(gpu_->device, &depthImageInfo, nullptr, &depthImage_) != VK_SUCCESS) {
		std::cerr << "GraphicsPipeline: Failed to create depth image" << std::endl;
		return false;
	}

	VkMemoryRequirements depthMemRequirements;
	vkGetImageMemoryRequirements(gpu_->device, depthImage_, &depthMemRequirements);

	VkMemoryAllocateInfo depthAllocInfo{};
	depthAllocInfo.sType		  = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
	depthAllocInfo.allocationSize = depthMemRequirements.size;
	depthAllocInfo.memoryTypeIndex =
			device::findMemoryType(gpu_->physicalDevice, depthMemRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

	if (vkAllocateMemory(gpu_->device, &depthAllocInfo, nullptr, &depthImageMemory_) != VK_SUCCESS) {
		std::cerr << "GraphicsPipeline: Failed to allocate depth image memory" << std::endl;
		return false;
	}

	vkBindImageMemory(gpu_->device, depthImage_, depthImageMemory_, 0);

	VkImageViewCreateInfo depthViewInfo{};
	depthViewInfo.sType							  = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
	depthViewInfo.image							  = depthImage_;
	depthViewInfo.viewType						  = VK_IMAGE_VIEW_TYPE_2D;
	depthViewInfo.format						  = depthFormat_;
	depthViewInfo.subresourceRange.aspectMask	  = VK_IMAGE_ASPECT_DEPTH_BIT;
	depthViewInfo.subresourceRange.baseMipLevel	  = 0;
	depthViewInfo.subresourceRange.levelCount	  = 1;
	depthViewInfo.subresourceRange.baseArrayLayer = 0;
	depthViewInfo.subresourceRange.layerCount	  = 1;

	if (vkCreateImageView(gpu_->device, &depthViewInfo, nullptr, &depthImageView_) != VK_SUCCESS) {
		std::cerr << "GraphicsPipeline: Failed to create depth image view" << std::endl;
		return false;
	}

	std::vector<VkImageView> imageViews;
	imageViews.insert(imageViews.end(), colorImageViews_.begin(), colorImageViews_.end());
	imageViews.push_back(depthImageView_);

	VkFramebufferCreateInfo framebufferInfo{};
	framebufferInfo.sType			= VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
	framebufferInfo.renderPass		= renderPass_;
	framebufferInfo.attachmentCount = static_cast<uint32_t>(imageViews.size());
	framebufferInfo.pAttachments	= imageViews.data();
	framebufferInfo.width			= width;
	framebufferInfo.height			= height;
	framebufferInfo.layers			= 1;

	if (vkCreateFramebuffer(gpu_->device, &framebufferInfo, nullptr, &framebuffer_) != VK_SUCCESS) {
		std::cerr << "GraphicsPipeline: Failed to create framebuffer" << std::endl;
		return false;
	}

	return true;
}

void GraphicsPipeline::destroyAttachments() {
	if (framebuffer_ != VK_NULL_HANDLE) {
		vkDestroyFramebuffer(gpu_->device, framebuffer_, nullptr);
		framebuffer_ = VK_NULL_HANDLE;
	}

	for (auto imageView : colorImageViews_) {
		if (imageView != VK_NULL_HANDLE) {
			vkDestroyImageView(gpu_->device, imageView, nullptr);
		}
	}
	colorImageViews_.clear();

	for (auto image : colorImages_) {
		if (image != VK_NULL_HANDLE) {
			vkDestroyImage(gpu_->device, image, nullptr);
		}
	}
	colorImages_.clear();

	for (auto memory : colorImageMemories_) {
		if (memory != VK_NULL_HANDLE) {
			vkFreeMemory(gpu_->device, memory, nullptr);
		}
	}
	colorImageMemories_.clear();

	if (depthImageView_ != VK_NULL_HANDLE) {
		vkDestroyImageView(gpu_->device, depthImageView_, nullptr);
		depthImageView_ = VK_NULL_HANDLE;
	}

	if (depthImage_ != VK_NULL_HANDLE) {
		vkDestroyImage(gpu_->device, depthImage_, nullptr);
		depthImage_ = VK_NULL_HANDLE;
	}

	if (depthImageMemory_ != VK_NULL_HANDLE) {
		vkFreeMemory(gpu_->device, depthImageMemory_, nullptr);
		depthImageMemory_ = VK_NULL_HANDLE;
	}
}

// Recreates the attachments at a new size. The render pass, the layout and the pipeline itself
// do not depend on the extent when the viewport is dynamic, so they are kept: no shader is
// recompiled. The caller makes sure the GPU no longer uses the old images.
bool GraphicsPipeline::resize(uint32_t width, uint32_t height) {
	if (!gpu_ || !gpu_->device || renderPass_ == VK_NULL_HANDLE || width == 0 || height == 0)
		return false;
	if (outputTarget_ != OutputTarget::BUFFER || !dynamicViewport_) {
		std::cerr << "GraphicsPipeline: resize() needs an offscreen target with a dynamic viewport" << std::endl;
		return false;
	}
	if (width == width_ && height == height_)
		return true;

	destroyAttachments();
	width_	= width;
	height_ = height;
	setViewport(width, height);
	return createAttachments(width, height);
}

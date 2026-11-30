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
	ImageCreateInfo info{};
	info.width	 = width;
	info.height	 = height;
	info.samples = multisampling_.rasterizationSamples;

	try {
		info.usage = ImageUsage::RENDER_TARGET;
		colorImages_.clear();
		for (uint32_t i = 0; i < colorAttachmentCount_; ++i) {
			info.format = colorFormats_[i];
			colorImages_.emplace_back(gpu_, info);
		}

		info.usage	= ImageUsage::DEPTH_STENCIL;
		info.format = depthFormat_;
		depthImage_ = Image(gpu_, info);
	} catch (const std::exception& e) {
		std::cerr << "GraphicsPipeline: attachments: " << e.what() << std::endl;
		return false;
	}

	std::vector<VkImageView> imageViews;
	for (const auto& image : colorImages_)
		imageViews.push_back(image.getView());
	imageViews.push_back(depthImage_.getView());

	VkFramebufferCreateInfo framebufferInfo{};
	framebufferInfo.sType			= VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
	framebufferInfo.renderPass		= renderPass_;
	framebufferInfo.attachmentCount = static_cast<uint32_t>(imageViews.size());
	framebufferInfo.pAttachments	= imageViews.data();
	framebufferInfo.width			= width;
	framebufferInfo.height			= height;
	framebufferInfo.layers			= 1;

	if (vkCreateFramebuffer(gpu_->device, &framebufferInfo, nullptr, framebuffer_.replace(gpu_->device)) != VK_SUCCESS) {
		std::cerr << "GraphicsPipeline: Failed to create framebuffer" << std::endl;
		return false;
	}

	return true;
}

void GraphicsPipeline::destroyAttachments() {
	framebuffer_.reset();
	colorImages_.clear();
	depthImage_.destroy();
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

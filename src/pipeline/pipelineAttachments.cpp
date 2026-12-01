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

		if (depthEnabled_) {
			info.usage	= ImageUsage::DEPTH_STENCIL;
			info.format = depthFormat_;
			depthImage_ = Image(gpu_, info);
		} else {
			depthImage_.destroy();
		}
	} catch (const std::exception& e) {
		std::cerr << "GraphicsPipeline: attachments: " << e.what() << std::endl;
		return false;
	}
	registerDepth();

	std::vector<VkImageView> imageViews;
	for (const auto& image : colorImages_)
		imageViews.push_back(image.getView());
	if (depthEnabled_)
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

// A multisampled depth is not a Texture2D: it gets no slot.
void GraphicsPipeline::registerDepth() {
	if (!depthImage_.isValid() || multisampling_.rasterizationSamples != VK_SAMPLE_COUNT_1_BIT) {
		releaseDepthSlot();
		return;
	}
	if (depthBindlessIndex_ == descriptor::BINDLESS_INVALID_INDEX)
		depthBindlessIndex_ = gpu_->bindless.add(depthImage_.getView());
	else
		gpu_->bindless.update(depthBindlessIndex_, depthImage_.getView());
}

// Called once no frame still to run reads the image (destroy(), or a build without depth).
void GraphicsPipeline::releaseDepthSlot() {
	if (depthBindlessIndex_ == descriptor::BINDLESS_INVALID_INDEX)
		return;
	if (gpu_)
		gpu_->bindless.remove(depthBindlessIndex_);
	depthBindlessIndex_ = descriptor::BINDLESS_INVALID_INDEX;
}

// The depth image goes, its bindless slot stays: the next image takes it (see registerDepth()).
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

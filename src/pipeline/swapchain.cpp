#include "device/renderDevice.hpp"
#include "pipeline/graphicsPipeline.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <mutex>
#include <vector>
#include <vulkan/vulkan.h>
#include <vulkan/vulkan_core.h>

using namespace renderApi::gpuTask;

bool GraphicsPipeline::createSwapchain(VkSwapchainKHR oldSwapchain) {
	if (!gpu_ || !gpu_->device || surface_ == VK_NULL_HANDLE) {
		std::cerr << "GraphicsPipeline: Cannot create swapchain without surface" << std::endl;
		return false;
	}

	if (getDrawableSize_) {
		VkExtent2D size = getDrawableSize_(); // pixels, not screen points
		if (size.width == 0 || size.height == 0) {
			std::cerr << "GraphicsPipeline: Window size invalid for swapchain" << std::endl;
			return false;
		}
		windowExtent_ = size;
	}

	// Frames are presented on the graphics queue (GPU::getPresentQueue).
	if (gpu_->getGraphicsQueue() == VK_NULL_HANDLE ||
		!device::queueSupportsPresentation(gpu_->physicalDevice, static_cast<uint32_t>(gpu_->queueFamilies.graphicsFamily), surface_)) {
		std::cerr << "GraphicsPipeline: the graphics queue cannot present to this surface" << std::endl;
		return false;
	}

	VkSurfaceCapabilitiesKHR capabilities;
	vkGetPhysicalDeviceSurfaceCapabilitiesKHR(gpu_->physicalDevice, surface_, &capabilities);

	uint32_t formatCount;
	vkGetPhysicalDeviceSurfaceFormatsKHR(gpu_->physicalDevice, surface_, &formatCount, nullptr);
	std::vector<VkSurfaceFormatKHR> formats(formatCount);
	vkGetPhysicalDeviceSurfaceFormatsKHR(gpu_->physicalDevice, surface_, &formatCount, formats.data());

	uint32_t presentModeCount;
	vkGetPhysicalDeviceSurfacePresentModesKHR(gpu_->physicalDevice, surface_, &presentModeCount, nullptr);
	std::vector<VkPresentModeKHR> presentModes(presentModeCount);
	vkGetPhysicalDeviceSurfacePresentModesKHR(gpu_->physicalDevice, surface_, &presentModeCount, presentModes.data());

	if (formats.empty()) {
		std::cerr << "GraphicsPipeline: the surface offers no format" << std::endl;
		return false;
	}

	// The format asked for, else B8G8R8A8_UNORM, else the first one offered.
	const VkFormat	   preferredFormat = !colorFormats_.empty() ? colorFormats_[0] : VK_FORMAT_B8G8R8A8_UNORM;
	VkSurfaceFormatKHR surfaceFormat   = formats[0];
	bool			   found		   = false;
	for (VkFormat wanted : {preferredFormat, VK_FORMAT_B8G8R8A8_UNORM}) {
		for (const auto& format : formats) {
			if (format.format == wanted && format.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
				surfaceFormat = format;
				found		  = true;
				break;
			}
		}
		if (found)
			break;
	}

	// The render pass draws in the swapchain format: it is made with it, and must keep it.
	if (colorFormats_.empty())
		colorFormats_.push_back(surfaceFormat.format);
	if (colorFormats_[0] != surfaceFormat.format) {
		if (renderPass_ != VK_NULL_HANDLE) {
			std::cerr << "GraphicsPipeline: the surface format changed, the pipeline must be built again" << std::endl;
			return false;
		}
		colorFormats_[0] = surfaceFormat.format;
	}

	VkPresentModeKHR presentMode = VK_PRESENT_MODE_FIFO_KHR;
	for (const auto& mode : presentModes) {
		if (mode == preferredPresentMode_) {
			presentMode = preferredPresentMode_;
			break;
		}
	}

	VkExtent2D extent;
	if (capabilities.currentExtent.width != UINT32_MAX) {
		extent = capabilities.currentExtent;
	} else {
		// Wayland: the surface takes the size of the swapchain, so it is made the size of the window.
		if (getDrawableSize_) {
			width_	= windowExtent_.width;
			height_ = windowExtent_.height;
		}
		extent		  = {width_, height_};
		extent.width  = std::clamp(extent.width, capabilities.minImageExtent.width, capabilities.maxImageExtent.width);
		extent.height = std::clamp(extent.height, capabilities.minImageExtent.height, capabilities.maxImageExtent.height);
	}
	// Viewports and framebuffers follow the real swapchain size, even when the surface imposed it.
	width_	= extent.width;
	height_ = extent.height;

	uint32_t imageCount;
	if (requestedImageCount_ > 0) {
		imageCount = requestedImageCount_;
		if (imageCount < capabilities.minImageCount) {
			imageCount = capabilities.minImageCount;
			std::cerr << "GraphicsPipeline: Requested image count too low, using minimum: " << imageCount << std::endl;
		}
		if (capabilities.maxImageCount > 0 && imageCount > capabilities.maxImageCount) {
			imageCount = capabilities.maxImageCount;
			std::cerr << "GraphicsPipeline: Requested image count too high, using maximum: " << imageCount << std::endl;
		}
	} else {
		imageCount = capabilities.minImageCount + 1;
		if (capabilities.maxImageCount > 0 && imageCount > capabilities.maxImageCount) {
			imageCount = capabilities.maxImageCount;
		}
	}

	VkSwapchainCreateInfoKHR swapchainInfo{};
	swapchainInfo.sType			   = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
	swapchainInfo.surface		   = surface_;
	swapchainInfo.minImageCount	   = imageCount;
	swapchainInfo.imageFormat	   = surfaceFormat.format;
	swapchainInfo.imageColorSpace  = surfaceFormat.colorSpace;
	swapchainInfo.imageExtent	   = extent;
	swapchainInfo.imageArrayLayers = 1;
	swapchainInfo.imageUsage	   = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
	swapchainInfo.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
	swapchainInfo.preTransform	   = capabilities.currentTransform;
	swapchainInfo.compositeAlpha   = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
	swapchainInfo.presentMode	   = presentMode;
	swapchainInfo.clipped		   = VK_TRUE;
	swapchainInfo.oldSwapchain	   = oldSwapchain;

	if (vkCreateSwapchainKHR(gpu_->device, &swapchainInfo, nullptr, swapchain_.replace(gpu_->device)) != VK_SUCCESS) {
		std::cerr << "GraphicsPipeline: Failed to create swapchain" << std::endl;
		return false;
	}

	vkGetSwapchainImagesKHR(gpu_->device, swapchain_, &imageCount, nullptr);
	swapchainImages_.resize(imageCount);
	vkGetSwapchainImagesKHR(gpu_->device, swapchain_, &imageCount, swapchainImages_.data());

	swapchainImageViews_.clear();
	swapchainImageViews_.resize(swapchainImages_.size());
	for (size_t i = 0; i < swapchainImages_.size(); i++) {
		VkImageViewCreateInfo viewInfo{};
		viewInfo.sType							 = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
		viewInfo.image							 = swapchainImages_[i];
		viewInfo.viewType						 = VK_IMAGE_VIEW_TYPE_2D;
		viewInfo.format							 = surfaceFormat.format;
		viewInfo.subresourceRange.aspectMask	 = VK_IMAGE_ASPECT_COLOR_BIT;
		viewInfo.subresourceRange.baseMipLevel	 = 0;
		viewInfo.subresourceRange.levelCount	 = 1;
		viewInfo.subresourceRange.baseArrayLayer = 0;
		viewInfo.subresourceRange.layerCount	 = 1;

		if (vkCreateImageView(gpu_->device, &viewInfo, nullptr, swapchainImageViews_[i].replace(gpu_->device)) != VK_SUCCESS) {
			std::cerr << "GraphicsPipeline: Failed to create swapchain image view" << std::endl;
			return false;
		}
	}

	width_	= extent.width;
	height_ = extent.height;

	// Initialize image tracking (one fence slot per swapchain image)
	imagesInFlight_.resize(swapchainImages_.size(), VK_NULL_HANDLE);

	VkSemaphoreCreateInfo semaphoreInfo{};
	semaphoreInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

	VkFenceCreateInfo fenceInfo{};
	fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
	fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;

	if (imageAvailableSemaphores_.empty()) {
		// Create acquire semaphores per frame (for vkAcquireNextImageKHR)
		imageAvailableSemaphores_.resize(maxFramesInFlight_);
		inFlightFences_.resize(maxFramesInFlight_);

		for (size_t i = 0; i < maxFramesInFlight_; i++) {
			if (vkCreateSemaphore(gpu_->device, &semaphoreInfo, nullptr, imageAvailableSemaphores_[i].replace(gpu_->device)) != VK_SUCCESS) {
				std::cerr << "GraphicsPipeline: Failed to create acquire semaphore for frame " << i << std::endl;
				return false;
			}
		}

		for (size_t i = 0; i < maxFramesInFlight_; i++) {
			if (vkCreateFence(gpu_->device, &fenceInfo, nullptr, inFlightFences_[i].replace(gpu_->device)) != VK_SUCCESS) {
				std::cerr << "GraphicsPipeline: Failed to create fence for frame " << i << std::endl;
				return false;
			}
		}
	}

	if (renderFinishedSemaphores_.size() != swapchainImages_.size()) {
		renderFinishedSemaphores_.clear();
		renderFinishedSemaphores_.resize(swapchainImages_.size());

		for (size_t i = 0; i < swapchainImages_.size(); i++) {
			if (vkCreateSemaphore(gpu_->device, &semaphoreInfo, nullptr, renderFinishedSemaphores_[i].replace(gpu_->device)) != VK_SUCCESS) {
				std::cerr << "GraphicsPipeline: Failed to create render finished semaphore for image " << i << std::endl;
				return false;
			}
		}

	}

	return true;
}

bool GraphicsPipeline::recreateSwapchain() {
	if (!gpu_ || !gpu_->device) {
		return false;
	}

	gpu_->waitIdle();
	// The old swapchain is handed to the new one, then destroyed once it is made.
	vk::Swapchain old = std::move(swapchain_);
	destroySwapchain();
	if (!createSwapchain(old)) {
		return false;
	}
	old.reset();

	setViewport(width_, height_);
	// Without a dynamic viewport the old size is baked in the pipeline: it is made again.
	if (!dynamicViewport_ && pipeline_ != VK_NULL_HANDLE && !createPipelineObject())
		return false;

	if (outputTarget_ == OutputTarget::SURFACE && renderPass_ != VK_NULL_HANDLE) {
		destroyDepthResources();
		if (!createDepthResources()) {
			return false;
		}
		if (!createSwapchainFramebuffers()) {
			return false;
		}
	}

	return true;
}

// Wayland never reports a resized window as out of date: the compositor stretches the old images,
// and the picture no longer lines up with the mouse. The window size is checked before each frame.
bool GraphicsPipeline::followWindowSize() {
	if (!getDrawableSize_ || swapchain_ == VK_NULL_HANDLE)
		return true;

	VkExtent2D size = getDrawableSize_();
	if (size.width == 0 || size.height == 0)
		return false;
	if (size.width == windowExtent_.width && size.height == windowExtent_.height)
		return true;
	return recreateSwapchain();
}

// Framebuffers and views first: they use the swapchain images.
void GraphicsPipeline::destroySwapchain() {
	swapchainFramebuffers_.clear();
	swapchainImageViews_.clear();
	swapchainImages_.clear();
	swapchain_.reset();
}

// The depth image of the swapchain framebuffers, at the swapchain size.
bool GraphicsPipeline::createDepthResources() {
	if (!gpu_ || !gpu_->device)
		return false;
	if (!depthEnabled_) {
		depthImage_.destroy();
		registerDepth(); // gives back a slot of an earlier build with depth
		return true;
	}

	ImageCreateInfo info{};
	info.width	 = width_;
	info.height	 = height_;
	info.format	 = depthFormat_;
	info.samples = multisampling_.rasterizationSamples;
	info.usage	 = ImageUsage::DEPTH_STENCIL;
	try {
		depthImage_ = Image(gpu_, info);
	} catch (const std::exception& e) {
		std::cerr << "GraphicsPipeline: depth image: " << e.what() << std::endl;
		return false;
	}
	registerDepth();
	return true;
}

void GraphicsPipeline::destroyDepthResources() { depthImage_.destroy(); }

bool GraphicsPipeline::createSwapchainFramebuffers() {
	if (!gpu_ || !gpu_->device) {
		return false;
	}
	if (renderPass_ == VK_NULL_HANDLE) {
		return true;
	}
	if (swapchainImageViews_.empty() || (depthEnabled_ && !depthImage_.isValid())) {
		std::cerr << "GraphicsPipeline: Cannot create swapchain framebuffers" << std::endl;
		return false;
	}

	swapchainFramebuffers_.clear();
	swapchainFramebuffers_.resize(swapchainImageViews_.size());
	for (size_t i = 0; i < swapchainImageViews_.size(); i++) {
		std::vector<VkImageView> attachments = {swapchainImageViews_[i].get()};
		if (depthEnabled_)
			attachments.push_back(depthImage_.getView());

		VkFramebufferCreateInfo fbInfo{};
		fbInfo.sType			 = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
		fbInfo.renderPass		 = renderPass_;
		fbInfo.attachmentCount = static_cast<uint32_t>(attachments.size());
		fbInfo.pAttachments	 = attachments.data();
		fbInfo.width		 = width_;
		fbInfo.height		 = height_;
		fbInfo.layers		 = 1;

		if (vkCreateFramebuffer(gpu_->device, &fbInfo, nullptr, swapchainFramebuffers_[i].replace(gpu_->device)) != VK_SUCCESS) {
			std::cerr << "GraphicsPipeline: Failed to create swapchain framebuffer" << std::endl;
			return false;
		}
	}

	return true;
}

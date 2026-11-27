#include "image.hpp"

#include "buffer/buffer.hpp"
#include "renderDevice.hpp"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <vulkan/vulkan_core.h>

using namespace renderApi;

Image::Image()
	: gpu_(nullptr), image_(VK_NULL_HANDLE), imageView_(VK_NULL_HANDLE), memory_(VK_NULL_HANDLE), format_(VK_FORMAT_UNDEFINED), width_(0),
	  height_(0), depth_(0), mipLevels_(1), arrayLayers_(1), type_(ImageType::IMAGE_2D), usage_(ImageUsage::TEXTURE),
	  currentLayout_(ImageLayout::UNDEFINED), aspectMask_(VK_IMAGE_ASPECT_COLOR_BIT) {}

Image::~Image() { destroy(); }

Image::Image(Image&& other) noexcept
	: gpu_(other.gpu_), image_(other.image_), imageView_(other.imageView_), memory_(other.memory_), format_(other.format_), width_(other.width_),
	  height_(other.height_), depth_(other.depth_), mipLevels_(other.mipLevels_), arrayLayers_(other.arrayLayers_), type_(other.type_),
	  usage_(other.usage_), currentLayout_(other.currentLayout_), aspectMask_(other.aspectMask_) {
	other.image_	 = VK_NULL_HANDLE;
	other.imageView_ = VK_NULL_HANDLE;
	other.memory_	 = VK_NULL_HANDLE;
}

Image& Image::operator=(Image&& other) noexcept {
	if (this != &other) {
		destroy();
		gpu_		   = other.gpu_;
		image_		   = other.image_;
		imageView_	   = other.imageView_;
		memory_		   = other.memory_;
		format_		   = other.format_;
		width_		   = other.width_;
		height_		   = other.height_;
		depth_		   = other.depth_;
		mipLevels_	   = other.mipLevels_;
		arrayLayers_   = other.arrayLayers_;
		type_		   = other.type_;
		usage_		   = other.usage_;
		currentLayout_ = other.currentLayout_;
		aspectMask_	   = other.aspectMask_;

		other.image_	 = VK_NULL_HANDLE;
		other.imageView_ = VK_NULL_HANDLE;
		other.memory_	 = VK_NULL_HANDLE;
	}
	return *this;
}

VkImageUsageFlags Image::getVkUsageFlags() const {
	VkImageUsageFlags flags = 0;

	switch (usage_) {
	case ImageUsage::TEXTURE:
		// Read back too: each mip level is made from the one above it (generateMipmaps).
		flags = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
		break;
	case ImageUsage::RENDER_TARGET:
		flags = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
		break;
	case ImageUsage::DEPTH_STENCIL:
		flags = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
		break;
	case ImageUsage::STORAGE:
		flags = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
		break;
	case ImageUsage::TRANSFER_SRC:
		flags = VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
		break;
	case ImageUsage::TRANSFER_DST:
		flags = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
		break;
	case ImageUsage::COMBINED:
		flags = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
				VK_IMAGE_USAGE_TRANSFER_DST_BIT;
		break;
	}

	return flags;
}

VkImageAspectFlags Image::getAspectMask() const {
	if (format_ == VK_FORMAT_D32_SFLOAT || format_ == VK_FORMAT_D32_SFLOAT_S8_UINT || format_ == VK_FORMAT_D24_UNORM_S8_UINT ||
		format_ == VK_FORMAT_D16_UNORM) {
		return VK_IMAGE_ASPECT_DEPTH_BIT;
	}
	return VK_IMAGE_ASPECT_COLOR_BIT;
}

VkImageLayout Image::convertLayout(ImageLayout layout) const {
	switch (layout) {
	case ImageLayout::UNDEFINED:
		return VK_IMAGE_LAYOUT_UNDEFINED;
	case ImageLayout::GENERAL:
		return VK_IMAGE_LAYOUT_GENERAL;
	case ImageLayout::COLOR_ATTACHMENT:
		return VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	case ImageLayout::DEPTH_STENCIL_ATTACHMENT:
		return VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	case ImageLayout::SHADER_READ_ONLY:
		return VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	case ImageLayout::TRANSFER_SRC:
		return VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
	case ImageLayout::TRANSFER_DST:
		return VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	case ImageLayout::PRESENT_SRC:
		return VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
	}
	return VK_IMAGE_LAYOUT_UNDEFINED;
}

bool Image::create(device::GPU* gpu, const ImageCreateInfo& info) {
	destroy();

	gpu_		 = gpu;
	width_		 = info.width;
	height_		 = info.height;
	depth_		 = info.depth;
	format_		 = info.format;
	mipLevels_	 = info.mipLevels;
	arrayLayers_ = info.arrayLayers;
	type_		 = info.type;
	usage_		 = info.usage;
	aspectMask_	 = getAspectMask();

	if (!gpu_ || !gpu_->device) {
		std::cerr << "GPU not initialized" << std::endl;
		return false;
	}

	VkImageType imageType = VK_IMAGE_TYPE_2D;
	switch (type_) {
	case ImageType::IMAGE_1D:
		imageType = VK_IMAGE_TYPE_1D;
		break;
	case ImageType::IMAGE_2D:
	case ImageType::CUBE:
		imageType = VK_IMAGE_TYPE_2D;
		break;
	case ImageType::IMAGE_3D:
		imageType = VK_IMAGE_TYPE_3D;
		break;
	}

	VkImageCreateInfo imageInfo{};
	imageInfo.sType		   = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
	imageInfo.imageType	   = imageType;
	imageInfo.extent.width  = width_;
	imageInfo.extent.height = height_;
	imageInfo.extent.depth  = depth_;
	imageInfo.mipLevels	   = mipLevels_;
	imageInfo.arrayLayers   = arrayLayers_;
	imageInfo.format	   = format_;
	imageInfo.tiling	   = VK_IMAGE_TILING_OPTIMAL;
	imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	imageInfo.usage		   = getVkUsageFlags();
	imageInfo.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
	imageInfo.samples	   = info.samples;
	imageInfo.flags		   = (type_ == ImageType::CUBE) ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0;

	if (vkCreateImage(gpu_->device, &imageInfo, nullptr, &image_) != VK_SUCCESS) {
		std::cerr << "Failed to create image" << std::endl;
		return false;
	}

	VkMemoryRequirements memRequirements;
	vkGetImageMemoryRequirements(gpu_->device, image_, &memRequirements);

	VkMemoryAllocateInfo allocInfo{};
	allocInfo.sType			 = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
	allocInfo.allocationSize = memRequirements.size;
	allocInfo.memoryTypeIndex =
			device::findMemoryType(gpu_->physicalDevice, memRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

	if (vkAllocateMemory(gpu_->device, &allocInfo, nullptr, &memory_) != VK_SUCCESS) {
		std::cerr << "Failed to allocate image memory" << std::endl;
		vkDestroyImage(gpu_->device, image_, nullptr);
		image_ = VK_NULL_HANDLE;
		return false;
	}

	vkBindImageMemory(gpu_->device, image_, memory_, 0);

	VkImageViewType viewType = VK_IMAGE_VIEW_TYPE_2D;
	switch (type_) {
	case ImageType::IMAGE_1D:
		viewType = arrayLayers_ > 1 ? VK_IMAGE_VIEW_TYPE_1D_ARRAY : VK_IMAGE_VIEW_TYPE_1D;
		break;
	case ImageType::IMAGE_2D:
		viewType = arrayLayers_ > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
		break;
	case ImageType::IMAGE_3D:
		viewType = VK_IMAGE_VIEW_TYPE_3D;
		break;
	case ImageType::CUBE:
		viewType = arrayLayers_ > 6 ? VK_IMAGE_VIEW_TYPE_CUBE_ARRAY : VK_IMAGE_VIEW_TYPE_CUBE;
		break;
	}

	VkImageViewCreateInfo viewInfo{};
	viewInfo.sType							= VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
	viewInfo.image							= image_;
	viewInfo.viewType						= viewType;
	viewInfo.format							= format_;
	viewInfo.subresourceRange.aspectMask	= aspectMask_;
	viewInfo.subresourceRange.baseMipLevel	= 0;
	viewInfo.subresourceRange.levelCount	= mipLevels_;
	viewInfo.subresourceRange.baseArrayLayer = 0;
	viewInfo.subresourceRange.layerCount	= arrayLayers_;

	if (vkCreateImageView(gpu_->device, &viewInfo, nullptr, &imageView_) != VK_SUCCESS) {
		std::cerr << "Failed to create image view" << std::endl;
		destroy();
		return false;
	}

	currentLayout_ = ImageLayout::UNDEFINED;

	if (info.generateMipmaps && mipLevels_ > 1) {
		transitionLayout(ImageLayout::TRANSFER_DST);
	}

	return true;
}

void Image::destroy() {
	if (!gpu_ || !gpu_->device) return;

	if (imageView_ != VK_NULL_HANDLE) {
		vkDestroyImageView(gpu_->device, imageView_, nullptr);
		imageView_ = VK_NULL_HANDLE;
	}

	if (image_ != VK_NULL_HANDLE) {
		vkDestroyImage(gpu_->device, image_, nullptr);
		image_ = VK_NULL_HANDLE;
	}

	if (memory_ != VK_NULL_HANDLE) {
		vkFreeMemory(gpu_->device, memory_, nullptr);
		memory_ = VK_NULL_HANDLE;
	}
}

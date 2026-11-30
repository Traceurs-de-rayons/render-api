#include "image.hpp"

#include "buffer/buffer.hpp"
#include "renderDevice.hpp"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vulkan/vulkan_core.h>

using namespace renderApi;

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
		format_ == VK_FORMAT_X8_D24_UNORM_PACK32 || format_ == VK_FORMAT_D16_UNORM || format_ == VK_FORMAT_D16_UNORM_S8_UINT) {
		return VK_IMAGE_ASPECT_DEPTH_BIT;
	}
	return VK_IMAGE_ASPECT_COLOR_BIT;
}

VkImageAspectFlags Image::getBarrierAspect() const {
	if (format_ == VK_FORMAT_D32_SFLOAT_S8_UINT || format_ == VK_FORMAT_D24_UNORM_S8_UINT || format_ == VK_FORMAT_D16_UNORM_S8_UINT)
		return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
	return aspectMask_;
}

uint32_t renderApi::formatBytesPerPixel(VkFormat format) {
	switch (format) {
	case VK_FORMAT_R8_UNORM:
	case VK_FORMAT_R8_UINT:
	case VK_FORMAT_R8_SRGB:
		return 1;
	case VK_FORMAT_R8G8_UNORM:
	case VK_FORMAT_R16_SFLOAT:
	case VK_FORMAT_R16_UINT:
	case VK_FORMAT_R16_UNORM:
	case VK_FORMAT_D16_UNORM:
		return 2;
	case VK_FORMAT_R8G8B8A8_UNORM:
	case VK_FORMAT_R8G8B8A8_SRGB:
	case VK_FORMAT_B8G8R8A8_UNORM:
	case VK_FORMAT_B8G8R8A8_SRGB:
	case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
	case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
	case VK_FORMAT_R16G16_SFLOAT:
	case VK_FORMAT_R32_SFLOAT:
	case VK_FORMAT_R32_UINT:
	case VK_FORMAT_D32_SFLOAT:
		return 4;
	case VK_FORMAT_R16G16B16A16_SFLOAT:
	case VK_FORMAT_R16G16B16A16_UNORM:
	case VK_FORMAT_R32G32_SFLOAT:
		return 8;
	case VK_FORMAT_R32G32B32A32_SFLOAT:
	case VK_FORMAT_R32G32B32A32_UINT:
		return 16;
	default:
		return 0;
	}
}

size_t Image::levelZeroSize() const {
	return static_cast<size_t>(width_) * height_ * depth_ * arrayLayers_ * formatBytesPerPixel(format_);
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

Image::Image(device::GPU* gpu, const ImageCreateInfo& info) {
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

	if (!gpu_ || !gpu_->device)
		throw std::runtime_error("Image: GPU not initialized");
	if (type_ == ImageType::CUBE && (arrayLayers_ == 0 || arrayLayers_ % 6 != 0))
		throw std::runtime_error("Image: a cube image has 6 layers per cube");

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

	if (vkCreateImage(gpu_->device, &imageInfo, nullptr, image_.replace(gpu_->device)) != VK_SUCCESS)
		throw std::runtime_error("Image: failed to create the image");

	VkMemoryRequirements memRequirements;
	vkGetImageMemoryRequirements(gpu_->device, image_, &memRequirements);

	VkMemoryAllocateInfo allocInfo{};
	allocInfo.sType			 = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
	allocInfo.allocationSize = memRequirements.size;
	allocInfo.memoryTypeIndex = gpu_->findMemoryTypeIndex(memRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
	if (allocInfo.memoryTypeIndex == UINT32_MAX)
		throw std::runtime_error("Image: no device-local memory type for it");

	if (vkAllocateMemory(gpu_->device, &allocInfo, nullptr, memory_.replace(gpu_->device)) != VK_SUCCESS)
		throw std::runtime_error("Image: failed to allocate its memory");
	if (vkBindImageMemory(gpu_->device, image_, memory_, 0) != VK_SUCCESS)
		throw std::runtime_error("Image: failed to bind its memory");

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

	if (vkCreateImageView(gpu_->device, &viewInfo, nullptr, imageView_.replace(gpu_->device)) != VK_SUCCESS)
		throw std::runtime_error("Image: failed to create the view");
	// The mip levels are made by uploadDataStaged(), which also takes the image out of UNDEFINED.
}

Image renderApi::createImage2D(device::GPU* gpu, uint32_t width, uint32_t height, VkFormat format, ImageUsage usage) {
	ImageCreateInfo info{};
	info.width	= width;
	info.height = height;
	info.format = format;
	info.usage	= usage;
	info.type	= ImageType::IMAGE_2D;
	try {
		return Image(gpu, info);
	} catch (const std::exception& e) {
		std::cerr << e.what() << std::endl;
		return Image();
	}
}

void Image::destroy() {
	imageView_.reset();
	image_.reset();
	memory_.reset();
}

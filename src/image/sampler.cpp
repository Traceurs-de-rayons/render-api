#include "image.hpp"

#include "buffer/buffer.hpp"
#include "renderDevice.hpp"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vulkan/vulkan_core.h>

using namespace renderApi;

// ============================================================================
// Sampler Implementation
// ============================================================================

Sampler::Sampler(device::GPU* gpu, const SamplerCreateInfo& info) : gpu_(gpu) {
	if (!gpu_ || !gpu_->device)
		throw std::runtime_error("Sampler: GPU not initialized");

	VkFilter magFilter = (info.magFilter == FilterMode::LINEAR) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
	VkFilter minFilter = (info.minFilter == FilterMode::LINEAR) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;

	auto convertAddressMode = [](AddressMode mode) -> VkSamplerAddressMode {
		switch (mode) {
		case AddressMode::REPEAT:
			return VK_SAMPLER_ADDRESS_MODE_REPEAT;
		case AddressMode::MIRRORED_REPEAT:
			return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
		case AddressMode::CLAMP_TO_EDGE:
			return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
		case AddressMode::CLAMP_TO_BORDER:
			return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
		}
		return VK_SAMPLER_ADDRESS_MODE_REPEAT;
	};

	VkSamplerCreateInfo samplerInfo{};
	samplerInfo.sType					= VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
	samplerInfo.magFilter				= magFilter;
	samplerInfo.minFilter				= minFilter;
	samplerInfo.addressModeU			= convertAddressMode(info.addressModeU);
	samplerInfo.addressModeV			= convertAddressMode(info.addressModeV);
	samplerInfo.addressModeW			= convertAddressMode(info.addressModeW);
	// Anisotropy is a feature of the device (enabled at its creation when the card has it), up
	// to a limit of the card.
	VkPhysicalDeviceProperties properties{};
	vkGetPhysicalDeviceProperties(gpu_->physicalDevice, &properties);
	const bool anisotropy				= info.enableAnisotropy && gpu_->features.samplerAnisotropy;
	samplerInfo.anisotropyEnable		= anisotropy ? VK_TRUE : VK_FALSE;
	samplerInfo.maxAnisotropy			= anisotropy ? std::min(info.maxAnisotropy, properties.limits.maxSamplerAnisotropy) : 1.0f;
	samplerInfo.borderColor				= info.borderColor;
	samplerInfo.unnormalizedCoordinates = VK_FALSE;
	samplerInfo.compareEnable			= info.compareEnable ? VK_TRUE : VK_FALSE;
	samplerInfo.compareOp				= info.compareOp;
	samplerInfo.mipmapMode = info.mipmapMode == FilterMode::LINEAR ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
	samplerInfo.mipLodBias				= info.mipLodBias;
	samplerInfo.minLod					= info.minLod;
	samplerInfo.maxLod					= info.maxLod;

	if (vkCreateSampler(gpu_->device, &samplerInfo, nullptr, sampler_.replace(gpu_->device)) != VK_SUCCESS)
		throw std::runtime_error("Sampler: failed to create the sampler");
}

Sampler renderApi::createSampler(device::GPU* gpu, const SamplerCreateInfo& info) {
	try {
		return Sampler(gpu, info);
	} catch (const std::exception& e) {
		std::cerr << e.what() << std::endl;
		return Sampler();
	}
}

void Sampler::destroy() { sampler_.reset(); }

// ============================================================================
// Texture Implementation
// ============================================================================

Texture::Texture(device::GPU* gpu, const ImageCreateInfo& imageInfo, const SamplerCreateInfo& samplerInfo)
	: image_(gpu, imageInfo), sampler_(gpu, samplerInfo) {}

Texture renderApi::createTexture2D(
		device::GPU* gpu, uint32_t width, uint32_t height, VkFormat format, const void* data, size_t dataSize, bool generateMipmaps) {
	ImageCreateInfo imageInfo{};
	imageInfo.width			  = width;
	imageInfo.height		  = height;
	imageInfo.format		  = format;
	imageInfo.usage			  = ImageUsage::TEXTURE;
	imageInfo.type			  = ImageType::IMAGE_2D;
	imageInfo.mipLevels		  = generateMipmaps ? static_cast<uint32_t>(std::floor(std::log2(std::max(width, height)))) + 1 : 1;

	SamplerCreateInfo samplerInfo{};
	samplerInfo.enableAnisotropy = true;
	samplerInfo.maxAnisotropy	 = 16.0f;

	try {
		Texture texture(gpu, imageInfo, samplerInfo);
		if (data && !texture.uploadData(data, dataSize)) {
			std::cerr << "Texture: failed to upload " << dataSize << " bytes" << std::endl;
			return Texture();
		}
		return texture;
	} catch (const std::exception& e) {
		std::cerr << e.what() << std::endl;
		return Texture();
	}
}

void Texture::destroy() {
	sampler_.destroy();
	image_.destroy();
}

bool Texture::uploadData(const void* data, size_t size) { return image_.uploadDataStaged(data, size); }

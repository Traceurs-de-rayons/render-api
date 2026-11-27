#include "image.hpp"

#include "buffer/buffer.hpp"
#include "renderDevice.hpp"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <vulkan/vulkan_core.h>

using namespace renderApi;

// ============================================================================
// Sampler Implementation
// ============================================================================

Sampler::Sampler() : gpu_(nullptr), sampler_(VK_NULL_HANDLE) {}

Sampler::~Sampler() { destroy(); }

Sampler::Sampler(Sampler&& other) noexcept : gpu_(other.gpu_), sampler_(other.sampler_) { other.sampler_ = VK_NULL_HANDLE; }

Sampler& Sampler::operator=(Sampler&& other) noexcept {
	if (this != &other) {
		destroy();
		gpu_			= other.gpu_;
		sampler_		= other.sampler_;
		other.sampler_	= VK_NULL_HANDLE;
	}
	return *this;
}

bool Sampler::create(device::GPU* gpu, const SamplerCreateInfo& info) {
	destroy();

	gpu_ = gpu;

	if (!gpu_ || !gpu_->device) {
		std::cerr << "GPU not initialized" << std::endl;
		return false;
	}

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
	VkPhysicalDeviceFeatures   features{};
	VkPhysicalDeviceProperties properties{};
	vkGetPhysicalDeviceFeatures(gpu_->physicalDevice, &features);
	vkGetPhysicalDeviceProperties(gpu_->physicalDevice, &properties);
	const bool anisotropy				= info.enableAnisotropy && features.samplerAnisotropy;
	samplerInfo.anisotropyEnable		= anisotropy ? VK_TRUE : VK_FALSE;
	samplerInfo.maxAnisotropy			= anisotropy ? std::min(info.maxAnisotropy, properties.limits.maxSamplerAnisotropy) : 1.0f;
	samplerInfo.borderColor				= VK_BORDER_COLOR_INT_OPAQUE_BLACK;
	samplerInfo.unnormalizedCoordinates = VK_FALSE;
	samplerInfo.compareEnable			= VK_FALSE;
	samplerInfo.compareOp				= VK_COMPARE_OP_ALWAYS;
	samplerInfo.mipmapMode				= VK_SAMPLER_MIPMAP_MODE_LINEAR;
	samplerInfo.mipLodBias				= info.mipLodBias;
	samplerInfo.minLod					= info.minLod;
	samplerInfo.maxLod					= info.maxLod;

	if (vkCreateSampler(gpu_->device, &samplerInfo, nullptr, &sampler_) != VK_SUCCESS) {
		std::cerr << "Failed to create sampler" << std::endl;
		return false;
	}

	return true;
}

void Sampler::destroy() {
	if (!gpu_ || !gpu_->device) return;

	if (sampler_ != VK_NULL_HANDLE) {
		vkDestroySampler(gpu_->device, sampler_, nullptr);
		sampler_ = VK_NULL_HANDLE;
	}
}

// ============================================================================
// Texture Implementation
// ============================================================================

Texture::Texture() {}

Texture::~Texture() { destroy(); }

Texture::Texture(Texture&& other) noexcept : image_(std::move(other.image_)), sampler_(std::move(other.sampler_)) {}

Texture& Texture::operator=(Texture&& other) noexcept {
	if (this != &other) {
		destroy();
		image_	 = std::move(other.image_);
		sampler_ = std::move(other.sampler_);
	}
	return *this;
}

bool Texture::create(device::GPU* gpu, const ImageCreateInfo& imageInfo, const SamplerCreateInfo& samplerInfo) {
	destroy();

	if (!image_.create(gpu, imageInfo)) {
		return false;
	}

	if (!sampler_.create(gpu, samplerInfo)) {
		image_.destroy();
		return false;
	}

	return true;
}

bool Texture::createFromFile(device::GPU* gpu, const char* filename, bool generateMipmaps) {
	// TODO: Implement image loading from file (stb_image, etc.)
	std::cerr << "Texture::createFromFile not yet implemented" << std::endl;
	(void)gpu;
	(void)filename;
	(void)generateMipmaps;
	return false;
}

void Texture::destroy() {
	sampler_.destroy();
	image_.destroy();
}

bool Texture::uploadData(const void* data, size_t size) { return image_.uploadData(data, size); }

#include "descriptorSetManager.hpp"

#include "buffer/buffer.hpp"
#include "image/image.hpp"
#include "renderDevice.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <map>
#include <utility>
#include <vulkan/vulkan_core.h>

using namespace renderApi::descriptor;

void DescriptorSet::addBinding(const DescriptorBinding& binding) {
	bindings_.push_back(binding);
}

void DescriptorSet::addBuffer(uint32_t binding, renderApi::Buffer* buffer, DescriptorType type, VkShaderStageFlags stages) {
	DescriptorBinding desc{};
	desc.binding = binding;
	desc.type = type;
	desc.count = 1;
	desc.stageFlags = stages;
	desc.buffer = buffer;
	bindings_.push_back(desc);
}

void DescriptorSet::addTexture(uint32_t binding, renderApi::Texture* texture, VkShaderStageFlags stages) {
	DescriptorBinding desc{};
	desc.binding = binding;
	desc.type = DescriptorType::COMBINED_IMAGE_SAMPLER;
	desc.count = 1;
	desc.stageFlags = stages;
	desc.texture = texture;
	bindings_.push_back(desc);
}

void DescriptorSet::addTextureArray(uint32_t binding, const std::vector<Texture*>& textures, VkShaderStageFlags stages) {
	if (textures.empty()) {
		return;
	}
	if (textures.size() > MAX_BINDLESS_TEXTURES)
		std::cerr << "DescriptorSet::addTextureArray: " << textures.size() << " textures, only the first " << MAX_BINDLESS_TEXTURES << " are kept" << std::endl;

	DescriptorBinding desc{};
	desc.binding = binding;
	desc.type = DescriptorType::COMBINED_IMAGE_SAMPLER;
	desc.stageFlags = stages;
	desc.textureArray.assign(textures.begin(), textures.begin() + std::min<size_t>(textures.size(), MAX_BINDLESS_TEXTURES));
	desc.count = static_cast<uint32_t>(desc.textureArray.size());
	bindings_.push_back(desc);
}

void DescriptorSet::addImage(uint32_t binding, renderApi::Image* image, DescriptorType type, VkShaderStageFlags stages) {
	DescriptorBinding desc{};
	desc.binding = binding;
	desc.type = type;
	desc.count = 1;
	desc.stageFlags = stages;
	desc.image = image;
	bindings_.push_back(desc);
}

void DescriptorSet::addSampler(uint32_t binding, renderApi::Sampler* sampler, VkShaderStageFlags stages) {
	DescriptorBinding desc{};
	desc.binding = binding;
	desc.type = DescriptorType::SAMPLER;
	desc.count = 1;
	desc.stageFlags = stages;
	desc.sampler = sampler;
	bindings_.push_back(desc);
}

void DescriptorSet::addImageView(uint32_t binding, VkImageView imageView, VkSampler sampler, VkShaderStageFlags stages, VkImageLayout layout) {
	DescriptorBinding desc{};
	desc.binding = binding;
	desc.type = DescriptorType::COMBINED_IMAGE_SAMPLER;
	desc.count = 1;
	desc.stageFlags = stages;
	desc.imageView = imageView;
	desc.imageSampler = sampler;
	desc.imageLayout = layout;
	bindings_.push_back(desc);
}

VkDescriptorType renderApi::descriptor::toVkDescriptorType(DescriptorType type) {
	switch (type) {
	case DescriptorType::UNIFORM_BUFFER:
		return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
	case DescriptorType::STORAGE_BUFFER:
		return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	case DescriptorType::COMBINED_IMAGE_SAMPLER:
		return VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	case DescriptorType::SAMPLED_IMAGE:
		return VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
	case DescriptorType::STORAGE_IMAGE:
		return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
	case DescriptorType::SAMPLER:
		return VK_DESCRIPTOR_TYPE_SAMPLER;
	}
	return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
}

bool DescriptorSet::build(renderApi::device::GPU* gpu, VkDescriptorPool pool) {
	if (bindings_.empty()) {
		std::cerr << "Cannot build descriptor set: no bindings" << std::endl;
		return false;
	}

	gpu_ = gpu;

	// Create layout
	std::vector<VkDescriptorSetLayoutBinding> layoutBindings;
	layoutBindings.reserve(bindings_.size());

	std::vector<VkDescriptorBindingFlags> bindingFlags;
	bindingFlags.reserve(bindings_.size());

	bool needsUpdateAfterBind = false;
	bool needsBindingFlags	  = false;

	for (const auto& binding : bindings_) {
		VkDescriptorSetLayoutBinding layoutBinding{};
		layoutBinding.binding = binding.binding;
		layoutBinding.descriptorType = toVkDescriptorType(binding.type);
		if (!binding.textureArray.empty()) {
			layoutBinding.descriptorCount = MAX_BINDLESS_TEXTURES;
		} else {
			layoutBinding.descriptorCount = binding.count;
		}
		layoutBinding.stageFlags = binding.stageFlags;
		layoutBinding.pImmutableSamplers = nullptr;
		layoutBindings.push_back(layoutBinding);

		// Enable partially bound / update-after-bind flags for bindless texture arrays
		VkDescriptorBindingFlags flags = 0;
		if (!binding.textureArray.empty()) {
			flags = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
			needsUpdateAfterBind = true;
		} else if (!binding.buffer && !binding.texture && !binding.image && !binding.sampler) {
			// An image view binding may stay empty until updateImageView(): valid while the shader
			// does not read it.
			flags = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
		}
		needsBindingFlags = needsBindingFlags || flags != 0;
		bindingFlags.push_back(flags);
	}

	VkDescriptorSetLayoutBindingFlagsCreateInfo bindingFlagsInfo{};
	bindingFlagsInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
	bindingFlagsInfo.bindingCount = static_cast<uint32_t>(bindingFlags.size());
	bindingFlagsInfo.pBindingFlags = bindingFlags.data();

	VkDescriptorSetLayoutCreateInfo layoutInfo{};
	layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
	if (needsBindingFlags)
		layoutInfo.pNext = &bindingFlagsInfo;
	if (needsUpdateAfterBind)
		layoutInfo.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
	layoutInfo.bindingCount = static_cast<uint32_t>(layoutBindings.size());
	layoutInfo.pBindings = layoutBindings.data();

	if (vkCreateDescriptorSetLayout(gpu_->device, &layoutInfo, nullptr, layout_.replace(gpu_->device)) != VK_SUCCESS) {
		std::cerr << "Failed to create descriptor set layout" << std::endl;
		return false;
	}

	// Allocate descriptor set
	VkDescriptorSetAllocateInfo allocInfo{};
	allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
	allocInfo.descriptorPool = pool;
	allocInfo.descriptorSetCount = 1;
	allocInfo.pSetLayouts = layout_.ptr();

	if (vkAllocateDescriptorSets(gpu_->device, &allocInfo, &descriptorSet_) != VK_SUCCESS) {
		std::cerr << "Failed to allocate descriptor set" << std::endl;
		layout_.reset();
		return false;
	}

	// Update descriptors
	update();

	return true;
}

void DescriptorSet::update() {
	if (!gpu_ || descriptorSet_ == VK_NULL_HANDLE) {
		return;
	}

	std::vector<VkWriteDescriptorSet> writes;
	std::vector<VkDescriptorBufferInfo> bufferInfos;
	std::vector<VkDescriptorImageInfo> imageInfos;

	// The writes point into these vectors: they are sized up front so that they never reallocate.
	size_t imageCount = 0;
	for (const auto& binding : bindings_)
		imageCount += binding.textureArray.empty() ? 1 : binding.textureArray.size();
	writes.reserve(bindings_.size());
	bufferInfos.reserve(bindings_.size());
	imageInfos.reserve(imageCount);

	for (const auto& binding : bindings_) {
		VkWriteDescriptorSet write{};
		write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		write.dstSet = descriptorSet_;
		write.dstBinding = binding.binding;
		write.dstArrayElement = 0;
		write.descriptorType = toVkDescriptorType(binding.type);
		write.descriptorCount = binding.count;

		bool hasResource = false;

		if (binding.buffer) {
			VkDescriptorBufferInfo bufferInfo{};
			bufferInfo.buffer = binding.buffer->getHandle();
			bufferInfo.offset = 0;
			bufferInfo.range = binding.buffer->getSize();
			bufferInfos.push_back(bufferInfo);
			write.pBufferInfo = &bufferInfos.back();
			hasResource = true;
		} else if (!binding.textureArray.empty()) {
			size_t startIdx = imageInfos.size();
			for (size_t i = 0; i < binding.textureArray.size(); ++i) {
				auto* tex = binding.textureArray[i];
				VkDescriptorImageInfo imageInfo{};
				imageInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
				imageInfo.imageView = tex->getImageView();
				imageInfo.sampler = tex->getSamplerHandle();
				imageInfos.push_back(imageInfo);
			}
			write.pImageInfo = &imageInfos[startIdx];
			hasResource = true;
		} else if (binding.texture) {
			VkDescriptorImageInfo imageInfo{};
			imageInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
			imageInfo.imageView = binding.texture->getImageView();
			imageInfo.sampler = binding.texture->getSamplerHandle();
			imageInfos.push_back(imageInfo);
			write.pImageInfo = &imageInfos.back();
			hasResource = true;
		} else if (binding.image) {
			VkDescriptorImageInfo imageInfo{};
			if (binding.type == DescriptorType::STORAGE_IMAGE) {
				imageInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
			} else {
				imageInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
			}
			imageInfo.imageView = binding.image->getView();
			imageInfo.sampler = VK_NULL_HANDLE;
			imageInfos.push_back(imageInfo);
			write.pImageInfo = &imageInfos.back();
			hasResource = true;
		} else if (binding.imageView != VK_NULL_HANDLE) {
			VkDescriptorImageInfo imageInfo{};
			imageInfo.imageLayout = binding.imageLayout;
			imageInfo.imageView = binding.imageView;
			imageInfo.sampler = binding.imageSampler;
			imageInfos.push_back(imageInfo);
			write.pImageInfo = &imageInfos.back();
			hasResource = true;
		} else if (binding.sampler) {
			VkDescriptorImageInfo imageInfo{};
			imageInfo.sampler = binding.sampler->getHandle();
			imageInfo.imageView = VK_NULL_HANDLE;
			imageInfo.imageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
			imageInfos.push_back(imageInfo);
			write.pImageInfo = &imageInfos.back();
			hasResource = true;
		}

		if (hasResource)
			writes.push_back(write);
	}

	vkUpdateDescriptorSets(gpu_->device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

void DescriptorSet::setTextureArray(uint32_t binding, const std::vector<Texture*>& textures) {
	if (textures.empty())
		return;
	for (auto& b : bindings_) {
		if (b.binding != binding || b.textureArray.empty())
			continue;
		b.textureArray.assign(textures.begin(), textures.begin() + std::min<size_t>(textures.size(), MAX_BINDLESS_TEXTURES));
		b.count		   = static_cast<uint32_t>(b.textureArray.size());
		return;
	}
}

void DescriptorSet::updateImageView(uint32_t binding, VkImageView imageView, VkSampler sampler) {
	bool found = false;
	for (auto& b : bindings_) {
		if (b.binding == binding && b.buffer == nullptr && b.texture == nullptr && b.image == nullptr && b.sampler == nullptr && b.textureArray.empty()) {
			b.imageView = imageView;
			b.imageSampler = sampler;
			found = true;
		}
	}
	if (!found) {
		std::cerr << "DescriptorSet::updateImageView: binding " << binding << " not found or not an image view binding" << std::endl;
		return;
	}
	update();
}

void DescriptorSet::destroy() {
	descriptorSet_ = VK_NULL_HANDLE; // freed with its pool
	layout_.reset();
}

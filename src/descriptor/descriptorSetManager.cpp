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

// ============================================================================
// DescriptorSetManager Implementation
// ============================================================================

DescriptorSetManager::DescriptorSetManager()
	: gpu_(nullptr), pool_(VK_NULL_HANDLE) {}

DescriptorSetManager::~DescriptorSetManager() {
	destroy();
}

DescriptorSet* DescriptorSetManager::createSet(uint32_t setIndex) {
	// Check if set already exists at this index
	for (size_t i = 0; i < setIndices_.size(); ++i) {
		if (setIndices_[i] == setIndex) {
			std::cerr << "Descriptor set at index " << setIndex << " already exists" << std::endl;
			return &sets_[i];
		}
	}

	// Insert at correct position to maintain sorted order
	auto it = std::lower_bound(setIndices_.begin(), setIndices_.end(), setIndex);
	size_t position = std::distance(setIndices_.begin(), it);

	setIndices_.insert(it, setIndex);
	sets_.insert(sets_.begin() + position, DescriptorSet());

	return &sets_[position];
}

DescriptorSet* DescriptorSetManager::getSet(uint32_t setIndex) {
	for (size_t i = 0; i < setIndices_.size(); ++i) {
		if (setIndices_[i] == setIndex) {
			return &sets_[i];
		}
	}
	return nullptr;
}

void DescriptorSetManager::removeSet(uint32_t setIndex) {
	for (size_t i = 0; i < setIndices_.size(); ++i) {
		if (setIndices_[i] == setIndex) {
			sets_[i].destroy();
			sets_.erase(sets_.begin() + i);
			setIndices_.erase(setIndices_.begin() + i);
			return;
		}
	}
}

void DescriptorSetManager::clearSets() {
	for (auto& set : sets_) {
		set.destroy();
	}
	sets_.clear();
	setIndices_.clear();
}

bool DescriptorSetManager::createPool() {
	if (!gpu_ || !gpu_->device) {
		std::cerr << "GPU not initialized" << std::endl;
		return false;
	}

	// Count descriptor types and detect update-after-bind usage
	std::map<VkDescriptorType, uint32_t> typeCounts;
	bool needsUpdateAfterBind = false;

	for (const auto& set : sets_) {
		for (const auto& binding : set.getBindings()) {
			if (!binding.textureArray.empty()) {
				needsUpdateAfterBind = true;
			}
			VkDescriptorType vkType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
			switch (binding.type) {
			case DescriptorType::UNIFORM_BUFFER:
				vkType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
				break;
			case DescriptorType::STORAGE_BUFFER:
				vkType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
				break;
			case DescriptorType::COMBINED_IMAGE_SAMPLER:
				vkType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
				break;
			case DescriptorType::SAMPLED_IMAGE:
				vkType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
				break;
			case DescriptorType::STORAGE_IMAGE:
				vkType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
				break;
			case DescriptorType::SAMPLER:
				vkType = VK_DESCRIPTOR_TYPE_SAMPLER;
				break;
			}
			if (!binding.textureArray.empty()) {
				typeCounts[vkType] += MAX_BINDLESS_TEXTURES;
			} else {
				typeCounts[vkType] += binding.count;
			}
		}
	}

	// Create pool sizes
	std::vector<VkDescriptorPoolSize> poolSizes;
	poolSizes.reserve(typeCounts.size());

	for (const auto& [type, count] : typeCounts) {
		VkDescriptorPoolSize poolSize{};
		poolSize.type = type;
		poolSize.descriptorCount = count;
		poolSizes.push_back(poolSize);
	}

	if (poolSizes.empty()) {
		std::cerr << "No descriptors to allocate" << std::endl;
		return false;
	}

	VkDescriptorPoolCreateInfo poolInfo{};
	poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
	poolInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
	poolInfo.pPoolSizes = poolSizes.data();
	poolInfo.maxSets = static_cast<uint32_t>(sets_.size());
	poolInfo.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
	if (needsUpdateAfterBind) {
		poolInfo.flags |= VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
	}

	if (vkCreateDescriptorPool(gpu_->device, &poolInfo, nullptr, &pool_) != VK_SUCCESS) {
		std::cerr << "Failed to create descriptor pool" << std::endl;
		return false;
	}

	return true;
}

bool DescriptorSetManager::build(renderApi::device::GPU* gpu) {
	if (sets_.empty()) {
		std::cerr << "No descriptor sets to build" << std::endl;
		return false;
	}

	gpu_ = gpu;

	// Create pool
	if (!createPool()) {
		return false;
	}

	// Build each set
	for (auto& set : sets_) {
		if (!set.build(gpu_, pool_)) {
			std::cerr << "Failed to build descriptor set" << std::endl;
			destroy();
			return false;
		}
	}

	return true;
}

void DescriptorSetManager::destroy() {
	if (!gpu_ || !gpu_->device) {
		return;
	}

	for (auto& set : sets_) {
		set.destroy();
	}

	if (pool_ != VK_NULL_HANDLE) {
		vkDestroyDescriptorPool(gpu_->device, pool_, nullptr);
		pool_ = VK_NULL_HANDLE;
	}
}

std::vector<VkDescriptorSetLayout> DescriptorSetManager::getLayouts() const {
	std::vector<VkDescriptorSetLayout> layouts;
	layouts.reserve(sets_.size());

	for (const auto& set : sets_) {
		layouts.push_back(set.getLayout());
	}

	return layouts;
}

std::vector<VkDescriptorSet> DescriptorSetManager::getDescriptorSets() const {
	std::vector<VkDescriptorSet> descriptorSets;
	descriptorSets.reserve(sets_.size());

	for (const auto& set : sets_) {
		descriptorSets.push_back(set.getHandle());
	}

	return descriptorSets;
}

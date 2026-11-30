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

DescriptorSet* DescriptorSetManager::createSet(uint32_t setIndex) {
	auto [it, created] = sets_.try_emplace(setIndex);
	if (!created)
		std::cerr << "Descriptor set at index " << setIndex << " already exists" << std::endl;
	return &it->second;
}

DescriptorSet* DescriptorSetManager::getSet(uint32_t setIndex) {
	auto it = sets_.find(setIndex);
	return it != sets_.end() ? &it->second : nullptr;
}

void DescriptorSetManager::removeSet(uint32_t setIndex) { sets_.erase(setIndex); }

void DescriptorSetManager::clearSets() { sets_.clear(); }

bool DescriptorSetManager::createPool() {
	if (!gpu_ || !gpu_->device) {
		std::cerr << "GPU not initialized" << std::endl;
		return false;
	}

	// Count descriptor types and detect update-after-bind usage
	std::map<VkDescriptorType, uint32_t> typeCounts;
	bool needsUpdateAfterBind = false;

	for (const auto& [index, set] : sets_) {
		for (const auto& binding : set.getBindings()) {
			if (!binding.textureArray.empty()) {
				needsUpdateAfterBind = true;
			}
			VkDescriptorType vkType = toVkDescriptorType(binding.type);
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
	if (needsUpdateAfterBind) {
		poolInfo.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
	}

	if (vkCreateDescriptorPool(gpu_->device, &poolInfo, nullptr, pool_.replace(gpu_->device)) != VK_SUCCESS) {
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
	for (auto& [index, set] : sets_) {
		if (!set.build(gpu_, pool_)) {
			std::cerr << "Failed to build descriptor set" << std::endl;
			destroy();
			return false;
		}
	}

	return true;
}

void DescriptorSetManager::destroy() {
	for (auto& [index, set] : sets_)
		set.destroy();
	pool_.reset();
}

std::vector<VkDescriptorSetLayout> DescriptorSetManager::getLayouts() const {
	std::vector<VkDescriptorSetLayout> layouts;
	layouts.reserve(sets_.size());

	for (const auto& [index, set] : sets_) {
		layouts.push_back(set.getLayout());
	}

	return layouts;
}

std::vector<VkDescriptorSet> DescriptorSetManager::getDescriptorSets() const {
	std::vector<VkDescriptorSet> descriptorSets;
	descriptorSets.reserve(sets_.size());

	for (const auto& [index, set] : sets_) {
		descriptorSets.push_back(set.getHandle());
	}

	return descriptorSets;
}

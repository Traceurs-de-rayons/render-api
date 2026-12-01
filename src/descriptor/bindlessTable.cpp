#include "descriptor/bindlessTable.hpp"

#include "device/renderDevice.hpp"

#include <algorithm>
#include <array>
#include <iostream>
#include <vulkan/vulkan_core.h>

using namespace renderApi::descriptor;

namespace {

	struct SamplerDesc {
		VkFilter			 filter		= VK_FILTER_NEAREST;
		bool				 compare	= false;
		VkSamplerAddressMode address	= VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
		float				 anisotropy = 0.0f; // 0: off
	};

	bool createSampler(VkDevice device, const SamplerDesc& desc, renderApi::vk::Sampler& out) {
		const VkFilter filter  = desc.filter;
		const bool	   compare = desc.compare;
		VkSamplerCreateInfo info{};
		info.sType		   = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
		info.magFilter	   = filter;
		info.minFilter	   = filter;
		info.mipmapMode	   = filter == VK_FILTER_LINEAR ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
		info.addressModeU  = desc.address;
		info.addressModeV  = desc.address;
		info.addressModeW  = desc.address;
		info.anisotropyEnable = desc.anisotropy > 0.0f ? VK_TRUE : VK_FALSE;
		info.maxAnisotropy	  = desc.anisotropy > 0.0f ? desc.anisotropy : 1.0f;
		info.maxLod		   = VK_LOD_CLAMP_NONE;
		info.compareEnable = compare ? VK_TRUE : VK_FALSE;
		info.compareOp	   = compare ? VK_COMPARE_OP_LESS_OR_EQUAL : VK_COMPARE_OP_ALWAYS;
		info.borderColor   = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
		return vkCreateSampler(device, &info, nullptr, out.replace(device)) == VK_SUCCESS;
	}

} // namespace

bool BindlessTable::create(renderApi::device::GPU* gpu, uint32_t capacity) {
	destroy();
	if (!gpu || !gpu->device)
		return false;
	gpu_				  = gpu;
	const VkDevice device = gpu_->device;

	VkPhysicalDeviceVulkan12Properties properties12{};
	properties12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES;
	VkPhysicalDeviceProperties2 properties{};
	properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
	properties.pNext = &properties12;
	vkGetPhysicalDeviceProperties2(gpu_->physicalDevice, &properties);
	// Half of the limits: the texture arrays of the tasks' own sets count against them too.
	const uint32_t limit = std::min(properties12.maxPerStageDescriptorUpdateAfterBindSampledImages,
									properties12.maxDescriptorSetUpdateAfterBindSampledImages);
	capacity_			 = std::min(capacity, limit / 2);
	if (capacity_ < capacity)
		std::cerr << "BindlessTable: " << capacity << " images asked for, the card takes " << capacity_ << std::endl;
	if (capacity_ == 0) {
		std::cerr << "BindlessTable: the device takes no update-after-bind sampled images" << std::endl;
		return false;
	}

	// Anisotropy is a device feature, enabled at its creation when the card has it.
	const float anisotropy = gpu_->features.samplerAnisotropy ? std::min(16.0f, properties.properties.limits.maxSamplerAnisotropy) : 0.0f;
	if (!createSampler(device, {VK_FILTER_NEAREST}, nearest_) || !createSampler(device, {VK_FILTER_LINEAR}, linear_) ||
		!createSampler(device, {VK_FILTER_LINEAR, true}, compare_) ||
		!createSampler(device, {VK_FILTER_LINEAR, false, VK_SAMPLER_ADDRESS_MODE_REPEAT, anisotropy}, material_)) {
		std::cerr << "BindlessTable: failed to create the samplers" << std::endl;
		destroy();
		return false;
	}

	std::array<VkDescriptorSetLayoutBinding, 5> bindings{};
	bindings[IMAGES]			   = {IMAGES, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, capacity_, VK_SHADER_STAGE_ALL, nullptr};
	bindings[NEAREST_SAMPLER]	   = {NEAREST_SAMPLER, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_ALL, nearest_.ptr()};
	bindings[LINEAR_SAMPLER]	   = {LINEAR_SAMPLER, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_ALL, linear_.ptr()};
	bindings[COMPARE_SAMPLER]	   = {COMPARE_SAMPLER, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_ALL, compare_.ptr()};
	bindings[MATERIAL_SAMPLER]	   = {MATERIAL_SAMPLER, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_ALL, material_.ptr()};
	std::array<VkDescriptorBindingFlags, 5> flags{};
	flags[IMAGES] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
					VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;

	VkDescriptorSetLayoutBindingFlagsCreateInfo flagsInfo{};
	flagsInfo.sType			= VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
	flagsInfo.bindingCount	= static_cast<uint32_t>(flags.size());
	flagsInfo.pBindingFlags = flags.data();

	VkDescriptorSetLayoutCreateInfo layoutInfo{};
	layoutInfo.sType		= VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
	layoutInfo.pNext		= &flagsInfo;
	layoutInfo.flags		= VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
	layoutInfo.bindingCount = static_cast<uint32_t>(bindings.size());
	layoutInfo.pBindings	= bindings.data();
	if (vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, layout_.replace(device)) != VK_SUCCESS) {
		std::cerr << "BindlessTable: failed to create the set layout" << std::endl;
		destroy();
		return false;
	}

	VkDescriptorSetLayoutCreateInfo emptyInfo{};
	emptyInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
	if (vkCreateDescriptorSetLayout(device, &emptyInfo, nullptr, emptyLayout_.replace(device)) != VK_SUCCESS) {
		std::cerr << "BindlessTable: failed to create the empty set layout" << std::endl;
		destroy();
		return false;
	}

	const std::array<VkDescriptorPoolSize, 2> poolSizes = {{
			{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, capacity_},
			{VK_DESCRIPTOR_TYPE_SAMPLER, 4},
	}};
	VkDescriptorPoolCreateInfo poolInfo{};
	poolInfo.sType		   = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
	poolInfo.flags		   = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
	poolInfo.maxSets	   = 1;
	poolInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
	poolInfo.pPoolSizes	   = poolSizes.data();
	if (vkCreateDescriptorPool(device, &poolInfo, nullptr, pool_.replace(device)) != VK_SUCCESS) {
		std::cerr << "BindlessTable: failed to create the descriptor pool" << std::endl;
		destroy();
		return false;
	}

	VkDescriptorSetAllocateInfo allocInfo{};
	allocInfo.sType				 = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
	allocInfo.descriptorPool	 = pool_;
	allocInfo.descriptorSetCount = 1;
	allocInfo.pSetLayouts		 = layout_.ptr();
	if (vkAllocateDescriptorSets(device, &allocInfo, &set_) != VK_SUCCESS) {
		std::cerr << "BindlessTable: failed to allocate the descriptor set" << std::endl;
		set_ = VK_NULL_HANDLE;
		destroy();
		return false;
	}
	return true;
}

void BindlessTable::destroy() {
	std::lock_guard<std::mutex> lock(mutex_);
	set_ = VK_NULL_HANDLE;
	pool_.reset();
	emptyLayout_.reset();
	layout_.reset();
	material_.reset();
	compare_.reset();
	linear_.reset();
	nearest_.reset();
	capacity_ = 0;
	nextSlot_ = 0;
	freeSlots_.clear();
}

void BindlessTable::write(uint32_t index, VkImageView view, VkImageLayout layout) {
	VkDescriptorImageInfo imageInfo{};
	imageInfo.imageView	  = view;
	imageInfo.imageLayout = layout;

	VkWriteDescriptorSet write{};
	write.sType			  = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
	write.dstSet		  = set_;
	write.dstBinding	  = IMAGES;
	write.dstArrayElement = index;
	write.descriptorCount = 1;
	write.descriptorType  = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
	write.pImageInfo	  = &imageInfo;
	vkUpdateDescriptorSets(gpu_->device, 1, &write, 0, nullptr);
}

uint32_t BindlessTable::add(VkImageView view, VkImageLayout layout) {
	std::lock_guard<std::mutex> lock(mutex_);
	if (set_ == VK_NULL_HANDLE || view == VK_NULL_HANDLE)
		return BINDLESS_INVALID_INDEX;

	uint32_t index = BINDLESS_INVALID_INDEX;
	if (!freeSlots_.empty()) {
		index = freeSlots_.back();
		freeSlots_.pop_back();
	} else if (nextSlot_ < capacity_) {
		index = nextSlot_++;
	} else {
		std::cerr << "BindlessTable: full (" << capacity_ << " images)" << std::endl;
		return BINDLESS_INVALID_INDEX;
	}
	write(index, view, layout);
	return index;
}

void BindlessTable::update(uint32_t index, VkImageView view, VkImageLayout layout) {
	std::lock_guard<std::mutex> lock(mutex_);
	if (set_ == VK_NULL_HANDLE || view == VK_NULL_HANDLE || index >= nextSlot_)
		return;
	write(index, view, layout);
}

void BindlessTable::remove(uint32_t index) {
	std::lock_guard<std::mutex> lock(mutex_);
	if (set_ == VK_NULL_HANDLE || index >= nextSlot_ || std::find(freeSlots_.begin(), freeSlots_.end(), index) != freeSlots_.end())
		return;
	freeSlots_.push_back(index); // the descriptor stays as it is: partially bound, it is never read
}

void BindlessTable::bind(VkCommandBuffer cmd, VkPipelineBindPoint bindPoint, VkPipelineLayout layout) const {
	if (set_ != VK_NULL_HANDLE)
		vkCmdBindDescriptorSets(cmd, bindPoint, layout, BINDLESS_SET, 1, &set_, 0, nullptr);
}

std::vector<VkDescriptorSetLayout> BindlessTable::pipelineSetLayouts(VkDescriptorSetLayout ownSet) const {
	if (layout_ == VK_NULL_HANDLE)
		return ownSet != VK_NULL_HANDLE ? std::vector<VkDescriptorSetLayout>{ownSet} : std::vector<VkDescriptorSetLayout>{};
	return {ownSet != VK_NULL_HANDLE ? ownSet : emptyLayout_.get(), layout_.get()};
}

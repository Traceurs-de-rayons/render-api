#include "buffer.hpp"

#include "renderDevice.hpp"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <utility>
#include <vulkan/vulkan_core.h>

using namespace renderApi;

namespace {
	VkBufferUsageFlags usageFlags(BufferType type) {
		VkBufferUsageFlags flags = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
		switch (type) {
		case BufferType::VERTEX:
			flags |= VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
			break;
		case BufferType::INDEX:
			flags |= VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
			break;
		case BufferType::UNIFORM:
			flags |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
			break;
		case BufferType::STORAGE:
			flags |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
			break;
		case BufferType::INDIRECT:
			flags |= VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
			break;
		case BufferType::STAGING:
		case BufferType::GEOMETRY:
			break;
		}
		if (type != BufferType::STAGING)
			flags |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
		return flags;
	}

	constexpr VkMemoryPropertyFlags kHostVisible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
}

Buffer::~Buffer() { destroy(); }

Buffer::Buffer(Buffer&& other) noexcept
	: gpu_(other.gpu_), buffer_(std::exchange(other.buffer_, VK_NULL_HANDLE)), memory_(std::exchange(other.memory_, VK_NULL_HANDLE)),
	  deviceAddress_(std::exchange(other.deviceAddress_, 0)), mapped_(std::exchange(other.mapped_, nullptr)), size_(std::exchange(other.size_, 0)),
	  type_(other.type_), usage_(other.usage_) {}

Buffer& Buffer::operator=(Buffer&& other) noexcept {
	if (this != &other) {
		destroy();
		gpu_		   = other.gpu_;
		buffer_		   = std::exchange(other.buffer_, VK_NULL_HANDLE);
		memory_		   = std::exchange(other.memory_, VK_NULL_HANDLE);
		deviceAddress_ = std::exchange(other.deviceAddress_, 0);
		mapped_		   = std::exchange(other.mapped_, nullptr);
		size_		   = std::exchange(other.size_, 0);
		type_		   = other.type_;
		usage_		   = other.usage_;
	}
	return *this;
}

bool Buffer::create(device::GPU* gpu, size_t size, BufferType type, BufferUsage usage) {
	destroy();
	if (!gpu || !gpu->device || size == 0) {
		std::cerr << "Buffer: " << (size == 0 ? "size is 0" : "GPU not initialized") << std::endl;
		return false;
	}
	gpu_   = gpu;
	size_  = size;
	type_  = type;
	usage_ = usage;

	const VkBufferUsageFlags flags = usageFlags(type);
	VkBufferCreateInfo		 bufferInfo{};
	bufferInfo.sType	   = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
	bufferInfo.size		   = size;
	bufferInfo.usage	   = flags;
	bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	if (vkCreateBuffer(gpu_->device, &bufferInfo, nullptr, &buffer_) != VK_SUCCESS) {
		std::cerr << "Buffer: failed to create the buffer" << std::endl;
		buffer_ = VK_NULL_HANDLE;
		destroy();
		return false;
	}

	const bool deviceAddress = flags & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
	bool	   allocated	 = false;
	if (type == BufferType::STAGING || usage == BufferUsage::STREAM)
		allocated = allocate(kHostVisible, deviceAddress);
	else if (usage == BufferUsage::DYNAMIC)
		allocated = allocate(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | kHostVisible, deviceAddress) || allocate(kHostVisible, deviceAddress);
	else
		allocated = allocate(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, deviceAddress);

	if (!allocated) {
		std::cerr << "Buffer: no memory for " << size << " bytes" << std::endl;
		destroy();
		return false;
	}

	if (deviceAddress) {
		VkBufferDeviceAddressInfo addressInfo{};
		addressInfo.sType  = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
		addressInfo.buffer = buffer_;
		deviceAddress_	   = vkGetBufferDeviceAddress(gpu_->device, &addressInfo);
	}
	return true;
}

bool Buffer::allocate(VkMemoryPropertyFlags properties, bool deviceAddress) {
	VkMemoryRequirements requirements;
	vkGetBufferMemoryRequirements(gpu_->device, buffer_, &requirements);

	VkMemoryAllocateInfo allocInfo{};
	allocInfo.sType			  = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
	allocInfo.allocationSize  = requirements.size;
	allocInfo.memoryTypeIndex = gpu_->findMemoryTypeIndex(requirements.memoryTypeBits, properties);
	if (allocInfo.memoryTypeIndex == UINT32_MAX)
		return false;

	VkMemoryAllocateFlagsInfo flagsInfo{};
	if (deviceAddress) {
		flagsInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
		flagsInfo.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
		allocInfo.pNext = &flagsInfo;
	}

	if (vkAllocateMemory(gpu_->device, &allocInfo, nullptr, &memory_) != VK_SUCCESS) {
		memory_ = VK_NULL_HANDLE;
		return false;
	}
	const bool bound  = vkBindBufferMemory(gpu_->device, buffer_, memory_, 0) == VK_SUCCESS;
	const bool mapped = !(properties & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) ||
						vkMapMemory(gpu_->device, memory_, 0, VK_WHOLE_SIZE, 0, &mapped_) == VK_SUCCESS;
	if (!bound || !mapped) {
		vkFreeMemory(gpu_->device, memory_, nullptr);
		memory_ = VK_NULL_HANDLE;
		mapped_ = nullptr;
		return false;
	}
	return true;
}

void Buffer::destroy() {
	if (gpu_ && gpu_->device) {
		if (memory_ != VK_NULL_HANDLE)
			vkFreeMemory(gpu_->device, memory_, nullptr); // unmaps it
		if (buffer_ != VK_NULL_HANDLE)
			vkDestroyBuffer(gpu_->device, buffer_, nullptr);
	}
	buffer_		   = VK_NULL_HANDLE;
	memory_		   = VK_NULL_HANDLE;
	deviceAddress_ = 0;
	mapped_		   = nullptr;
	size_		   = 0;
}

bool Buffer::resize(size_t newSize) {
	if (!isValid())
		return false;
	if (newSize == size_)
		return true;

	Buffer resized;
	if (!resized.create(gpu_, newSize, type_, usage_))
		return false;

	const size_t kept = std::min(size_, newSize);
	if (mapped_ && resized.mapped_)
		std::memcpy(resized.mapped_, mapped_, kept);
	else if (!gpu_->copyBuffer(buffer_, resized.buffer_, kept))
		return false;

	*this = std::move(resized);
	return true;
}

bool Buffer::upload(const void* data, size_t size, size_t offset) {
	if (!isValid() || !data || offset + size > size_) {
		std::cerr << "Buffer: upload of " << size << " bytes at " << offset << " does not fit in " << size_ << std::endl;
		return false;
	}
	if (mapped_) {
		std::memcpy(static_cast<char*>(mapped_) + offset, data, size);
		return true;
	}
	return gpu_->uploadToBuffer(buffer_, offset, data, size);
}

bool Buffer::download(void* data, size_t size, size_t offset) {
	if (!isValid() || !data || offset + size > size_) {
		std::cerr << "Buffer: download of " << size << " bytes at " << offset << " does not fit in " << size_ << std::endl;
		return false;
	}
	if (mapped_) {
		std::memcpy(data, static_cast<const char*>(mapped_) + offset, size);
		return true;
	}
	return gpu_->downloadFromBuffer(buffer_, offset, data, size);
}

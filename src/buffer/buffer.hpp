#ifndef BUFFER_HPP
#define BUFFER_HPP

#include "renderDevice.hpp"
#include "utils/vkHandle.hpp"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>
#include <vulkan/vulkan_core.h>

namespace renderApi {

	enum class BufferType { VERTEX, INDEX, UNIFORM, STORAGE, STAGING, INDIRECT, GEOMETRY };
	enum class BufferUsage { STATIC, DYNAMIC, STREAM };

	class Buffer {
	  public:
		// Empty: holds nothing until a buffer is moved into it.
		Buffer() = default;
		// Makes the buffer and its memory; throws std::runtime_error when the GPU cannot.
		Buffer(device::GPU* gpu, size_t size, BufferType type, BufferUsage usage = BufferUsage::STATIC);

		// The buffer moved from is left empty (not mapped, size 0).
		Buffer(Buffer&& other) noexcept { *this = std::move(other); }
		Buffer& operator=(Buffer&& other) noexcept {
			if (this != &other) {
				buffer_		   = std::move(other.buffer_); // before the memory it is bound to goes
				memory_		   = std::move(other.memory_);
				gpu_		   = std::exchange(other.gpu_, nullptr);
				deviceAddress_ = std::exchange(other.deviceAddress_, 0);
				mapped_		   = std::exchange(other.mapped_, nullptr);
				size_		   = std::exchange(other.size_, 0);
				type_		   = other.type_;
				usage_		   = other.usage_;
			}
			return *this;
		}

		bool resize(size_t newSize);
		// Releases it now instead of when it goes; it is then empty.
		void destroy();

		bool upload(const void* data, size_t size, size_t offset = 0);
		bool download(void* data, size_t size, size_t offset = 0);
		template <typename T> bool update(const std::vector<T>& data) { return upload(data.data(), data.size() * sizeof(T)); }

		bool			isValid() const { return buffer_ != VK_NULL_HANDLE; }
		bool			isMapped() const { return mapped_ != nullptr; }
		void*			map() const { return mapped_; }
		VkBuffer		getHandle() const { return buffer_; }
		VkDeviceMemory	getMemory() const { return memory_; }
		VkDeviceAddress getDeviceAddress() const { return deviceAddress_; }
		size_t			getSize() const { return size_; }
		BufferType		getType() const { return type_; }
		BufferUsage		getUsage() const { return usage_; }

	  private:
		bool allocate(VkMemoryPropertyFlags properties, bool deviceAddress);

		device::GPU*	 gpu_ = nullptr;
		vk::DeviceMemory memory_; // declared first: destroyed after the buffer bound to it
		vk::Buffer		 buffer_;
		VkDeviceAddress deviceAddress_ = 0;
		void*			mapped_		   = nullptr;
		size_t			size_		   = 0;
		BufferType		type_		   = BufferType::STORAGE;
		BufferUsage		usage_		   = BufferUsage::STATIC;
	};

	// The helpers below do not throw: on failure they log why and return an empty buffer
	// (isValid() is false), for the code that reports errors by value.
	Buffer createBuffer(device::GPU* gpu, size_t size, BufferType type, BufferUsage usage = BufferUsage::STATIC);

	template <typename T>
	Buffer createBuffer(device::GPU* gpu, const std::vector<T>& data, BufferType type, BufferUsage usage = BufferUsage::STATIC) {
		Buffer buffer = createBuffer(gpu, data.size() * sizeof(T), type, usage);
		if (buffer.isValid() && !buffer.upload(data.data(), data.size() * sizeof(T)))
			buffer.destroy();
		return buffer;
	}

	template <typename T>
	Buffer createVertexBuffer(device::GPU* gpu, size_t count, BufferUsage usage = BufferUsage::STATIC) {
		return createBuffer(gpu, count * sizeof(T), BufferType::VERTEX, usage);
	}

	template <typename T>
	Buffer createVertexBuffer(device::GPU* gpu, const std::vector<T>& data, BufferUsage usage = BufferUsage::STATIC) {
		return createBuffer(gpu, data, BufferType::VERTEX, usage);
	}

	template <typename T>
	Buffer createIndexBuffer(device::GPU* gpu, size_t count, BufferUsage usage = BufferUsage::STATIC) {
		return createBuffer(gpu, count * sizeof(T), BufferType::INDEX, usage);
	}

	template <typename T>
	Buffer createIndexBuffer(device::GPU* gpu, const std::vector<T>& data, BufferUsage usage = BufferUsage::STATIC) {
		return createBuffer(gpu, data, BufferType::INDEX, usage);
	}

	inline Buffer createStorageBuffer(device::GPU* gpu, size_t size, BufferUsage usage = BufferUsage::STATIC) {
		return createBuffer(gpu, size, BufferType::STORAGE, usage);
	}

	template <typename T>
	Buffer createStorageBuffer(device::GPU* gpu, const std::vector<T>& data, BufferUsage usage = BufferUsage::STATIC) {
		return createBuffer(gpu, data, BufferType::STORAGE, usage);
	}

	inline Buffer createUniformBuffer(device::GPU* gpu, size_t size) {
		return createBuffer(gpu, size, BufferType::UNIFORM, BufferUsage::DYNAMIC);
	}

	inline Buffer createIndirectBuffer(device::GPU* gpu, size_t size, BufferUsage usage = BufferUsage::STATIC) {
		return createBuffer(gpu, size, BufferType::INDIRECT, usage);
	}

	inline Buffer createStagingBuffer(device::GPU* gpu, size_t size) {
		return createBuffer(gpu, size, BufferType::STAGING, BufferUsage::STREAM);
	}

}

#endif

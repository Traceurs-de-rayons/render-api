#ifndef BUFFER_HPP
#define BUFFER_HPP

#include "renderDevice.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>
#include <vulkan/vulkan_core.h>

namespace renderApi {

	enum class BufferType { VERTEX, INDEX, UNIFORM, STORAGE, STAGING, INDIRECT, GEOMETRY };
	enum class BufferUsage { STATIC, DYNAMIC, STREAM };

	class Buffer {
	  public:
		Buffer() = default;
		~Buffer();
		Buffer(const Buffer&)			 = delete;
		Buffer& operator=(const Buffer&) = delete;
		Buffer(Buffer&& other) noexcept;
		Buffer& operator=(Buffer&& other) noexcept;

		bool create(device::GPU* gpu, size_t size, BufferType type, BufferUsage usage = BufferUsage::STATIC);
		bool resize(size_t newSize);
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

		device::GPU*	gpu_		   = nullptr;
		VkBuffer		buffer_		   = VK_NULL_HANDLE;
		VkDeviceMemory	memory_		   = VK_NULL_HANDLE;
		VkDeviceAddress deviceAddress_ = 0;
		void*			mapped_		   = nullptr;
		size_t			size_		   = 0;
		BufferType		type_		   = BufferType::STORAGE;
		BufferUsage		usage_		   = BufferUsage::STATIC;
	};

	inline Buffer createBuffer(device::GPU* gpu, size_t size, BufferType type, BufferUsage usage = BufferUsage::STATIC) {
		Buffer buffer;
		buffer.create(gpu, size, type, usage);
		return buffer;
	}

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

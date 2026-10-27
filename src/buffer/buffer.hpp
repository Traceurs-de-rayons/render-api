#ifndef BUFFER_HPP
#define BUFFER_HPP

#include "renderDevice.hpp"

#include <cstdint>
#include <cstring>
#include <vector>
#include <vulkan/vulkan_core.h>

namespace renderApi {

	// GEOMETRY: vertices and indices read by address in the shaders (getDeviceAddress()), never bound.
	enum class BufferType { VERTEX, INDEX, UNIFORM, STORAGE, STAGING, TRANSFER_SRC, TRANSFER_DST, INDIRECT, GEOMETRY };

	enum class BufferUsage { STATIC, DYNAMIC, STREAM };

	enum class BufferMemory { DEVICE_LOCAL, HOST_VISIBLE };

	class Buffer {
	  public:
		Buffer();
		~Buffer();

		Buffer(const Buffer&)			 = delete;
		Buffer& operator=(const Buffer&) = delete;
		Buffer(Buffer&& other) noexcept;
		Buffer& operator=(Buffer&& other) noexcept;
		bool	create(device::GPU* context,
					   size_t		size,
					   BufferType	type,
					   BufferUsage	usage  = BufferUsage::STATIC,
					   BufferMemory memory = BufferMemory::DEVICE_LOCAL);
		void	destroy();
		bool	resize(size_t newSize);
		bool	upload(const void* data, size_t size, size_t offset = 0);
		bool	download(void* data, size_t size, size_t offset = 0);
		void*	map();
		void	unmap();

		template <typename T> bool update(const std::vector<T>& data) { return upload(data.data(), data.size() * sizeof(T)); }

		VkBuffer		getHandle() const { return buffer_; }
		VkDeviceMemory	getMemory() const { return memory_; }
		VkDeviceAddress getDeviceAddress() const;
		size_t			getSize() const { return size_; }
		BufferType		getType() const { return type_; }
		bool			isValid() const { return buffer_ != VK_NULL_HANDLE; }
		bool			isMapped() const { return mappedPtr_ != nullptr; }

	  private:
		device::GPU*	gpu_;
		VkBuffer		buffer_;
		VkDeviceMemory	memory_;
		VkDeviceAddress deviceAddress_;
		size_t			size_;
		BufferType		type_;
		BufferUsage		usage_;
		BufferMemory	memoryType_;
		void*			mappedPtr_;
		bool			persistentlyMapped_;
		VkFence			transferFence_;

		VkBufferUsageFlags	  getVkUsageFlags() const;
		VkMemoryPropertyFlags getMemoryFlags() const;
	};

	template <typename VertexType> Buffer createVertexBuffer(device::GPU* gpu, uint32_t	size) {
		Buffer buffer;
		if (!buffer.create(gpu, size * sizeof(VertexType), BufferType::VERTEX, BufferUsage::STATIC)) {
			return Buffer();
		}
		return buffer;
	}

	template <typename IndexType> Buffer createIndexBuffer(device::GPU* gpu, uint32_t	size) {
		Buffer buffer;
		if (!buffer.create(gpu, size * sizeof(IndexType), BufferType::INDEX, BufferUsage::STATIC)) {
			return Buffer();
		}

		return buffer;
	}

	inline Buffer createUniformBuffer(device::GPU* gpu, size_t size) {
		Buffer buffer;
		buffer.create(gpu, size, BufferType::UNIFORM, BufferUsage::DYNAMIC);
		return buffer;
	}

	template <typename DataType> Buffer createStorageBuffer(device::GPU* gpu, const std::vector<DataType>& data, BufferUsage usage = BufferUsage::STATIC) {
		Buffer buffer;
		if (!buffer.create(gpu, data.size() * sizeof(DataType), BufferType::STORAGE, usage)) {
			return Buffer();
		}
		buffer.upload(data.data(), data.size() * sizeof(DataType));
		return buffer;
	}

	inline Buffer createStorageBuffer(device::GPU* gpu, size_t size, BufferUsage usage = BufferUsage::STATIC) {
		Buffer buffer;
		buffer.create(gpu, size, BufferType::STORAGE, usage);
		return buffer;
	}

	inline Buffer createStagingBuffer(device::GPU* gpu, size_t size) {
		Buffer buffer;
		buffer.create(gpu, size, BufferType::STAGING, BufferUsage::STREAM);
		return buffer;
	}

	inline Buffer createIndirectBuffer(device::GPU* gpu, size_t size) {
		Buffer buffer;
		buffer.create(gpu, size, BufferType::INDIRECT, BufferUsage::STATIC);
		return buffer;
	}

}

#endif

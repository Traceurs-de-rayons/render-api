#ifndef BUFFER_HPP
#define BUFFER_HPP

#include "renderDevice.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>
#include <vulkan/vulkan_core.h>

namespace renderApi {

	// What the buffer is read as. Every buffer but STAGING has a device address (getDeviceAddress()).
	// VERTEX, INDEX and INDIRECT can also be bound as storage buffers.
	// GEOMETRY: vertices and indices read by address in the shaders, never bound.
	enum class BufferType { VERTEX, INDEX, UNIFORM, STORAGE, STAGING, INDIRECT, GEOMETRY };

	// Who writes it, which decides where it lives:
	// STATIC  - written rarely: GPU memory, upload() copies through the GPU's staging buffer.
	// DYNAMIC - written by the CPU often (every frame): mapped, in GPU memory the CPU can reach when
	//           the card has some (resizable BAR), else in system memory.
	// STREAM  - written or read once by the CPU: mapped, in system memory.
	// A STAGING buffer is always mapped, whatever its usage.
	enum class BufferUsage { STATIC, DYNAMIC, STREAM };

	class Buffer {
	  public:
		Buffer() = default;
		~Buffer();

		Buffer(const Buffer&)			 = delete;
		Buffer& operator=(const Buffer&) = delete;
		Buffer(Buffer&& other) noexcept;
		Buffer& operator=(Buffer&& other) noexcept;

		// False (and the buffer left empty) when size is 0 or Vulkan fails.
		bool create(device::GPU* gpu, size_t size, BufferType type, BufferUsage usage = BufferUsage::STATIC);
		void destroy();
		// New size, same type and usage; the content that fits is kept. Descriptors that pointed to the
		// old buffer must be written again.
		bool resize(size_t newSize);

		// A mapped buffer is written or read directly: the caller makes sure the GPU is not using it.
		// Otherwise the copy waits for the work already submitted to finish with the buffer.
		bool upload(const void* data, size_t size, size_t offset = 0);
		bool download(void* data, size_t size, size_t offset = 0);
		template <typename T> bool update(const std::vector<T>& data) { return upload(data.data(), data.size() * sizeof(T)); }

		// Mapped for its whole life; nullptr for a STATIC buffer, which the CPU cannot see.
		void* map() const { return mapped_; }

		VkBuffer		getHandle() const { return buffer_; }
		VkDeviceMemory	getMemory() const { return memory_; }
		VkDeviceAddress getDeviceAddress() const { return deviceAddress_; }
		size_t			getSize() const { return size_; }
		BufferType		getType() const { return type_; }
		BufferUsage		getUsage() const { return usage_; }
		bool			isValid() const { return buffer_ != VK_NULL_HANDLE; }
		bool			isMapped() const { return mapped_ != nullptr; }

	  private:
		device::GPU*	gpu_		   = nullptr;
		VkBuffer		buffer_		   = VK_NULL_HANDLE;
		VkDeviceMemory	memory_		   = VK_NULL_HANDLE;
		VkDeviceAddress deviceAddress_ = 0;
		void*			mapped_		   = nullptr;
		size_t			size_		   = 0;
		BufferType		type_		   = BufferType::STORAGE;
		BufferUsage		usage_		   = BufferUsage::STATIC;

		bool allocate(VkMemoryPropertyFlags properties, bool deviceAddress);
	};

	// Helpers: an empty buffer (isValid() false) when the creation or the upload failed.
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

	// Room for `count` vertices or indices of type T.
	template <typename VertexType> Buffer createVertexBuffer(device::GPU* gpu, size_t count, BufferUsage usage = BufferUsage::STATIC) {
		return createBuffer(gpu, count * sizeof(VertexType), BufferType::VERTEX, usage);
	}
	template <typename VertexType>
	Buffer createVertexBuffer(device::GPU* gpu, const std::vector<VertexType>& vertices, BufferUsage usage = BufferUsage::STATIC) {
		return createBuffer(gpu, vertices, BufferType::VERTEX, usage);
	}

	template <typename IndexType> Buffer createIndexBuffer(device::GPU* gpu, size_t count, BufferUsage usage = BufferUsage::STATIC) {
		return createBuffer(gpu, count * sizeof(IndexType), BufferType::INDEX, usage);
	}
	template <typename IndexType>
	Buffer createIndexBuffer(device::GPU* gpu, const std::vector<IndexType>& indices, BufferUsage usage = BufferUsage::STATIC) {
		return createBuffer(gpu, indices, BufferType::INDEX, usage);
	}

	// Sizes below are in bytes.
	inline Buffer createUniformBuffer(device::GPU* gpu, size_t size) { return createBuffer(gpu, size, BufferType::UNIFORM, BufferUsage::DYNAMIC); }

	inline Buffer createStorageBuffer(device::GPU* gpu, size_t size, BufferUsage usage = BufferUsage::STATIC) {
		return createBuffer(gpu, size, BufferType::STORAGE, usage);
	}
	template <typename DataType>
	Buffer createStorageBuffer(device::GPU* gpu, const std::vector<DataType>& data, BufferUsage usage = BufferUsage::STATIC) {
		return createBuffer(gpu, data, BufferType::STORAGE, usage);
	}

	inline Buffer createStagingBuffer(device::GPU* gpu, size_t size) { return createBuffer(gpu, size, BufferType::STAGING, BufferUsage::STREAM); }

	inline Buffer createIndirectBuffer(device::GPU* gpu, size_t size, BufferUsage usage = BufferUsage::STATIC) {
		return createBuffer(gpu, size, BufferType::INDIRECT, usage);
	}

}

#endif

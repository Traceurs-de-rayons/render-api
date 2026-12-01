#ifndef BINDLESS_TABLE_HPP
#define BINDLESS_TABLE_HPP

#include <cstdint>
#include <mutex>
#include <vector>
#include <vulkan/vulkan_core.h>

#include "utils/vkHandle.hpp"

namespace renderApi::device {
	struct GPU;
}

namespace renderApi::descriptor {

	// Every pipeline layout has the table at this set index; set 0 stays the pipeline's own set.
	inline constexpr uint32_t BINDLESS_SET			 = 1;
	inline constexpr uint32_t BINDLESS_INVALID_INDEX = UINT32_MAX;
	inline constexpr uint32_t BINDLESS_DEFAULT_CAPACITY = 65536;

	// One descriptor set per GPU with every image registered in it, read by index in the shaders
	// (Slang):
	//   [[vk::binding(0, 1)]] Texture2D              bindlessImages[];
	//   [[vk::binding(1, 1)]] SamplerState           bindlessNearest; // clamp to edge
	//   [[vk::binding(2, 1)]] SamplerState           bindlessLinear;  // clamp to edge
	//   [[vk::binding(3, 1)]] SamplerComparisonState bindlessCompare; // LESS_OR_EQUAL, linear (PCF)
	//   [[vk::binding(4, 1)]] SamplerState           bindlessMaterial; // repeat, trilinear, anisotropic
	//   float d = bindlessImages[NonUniformResourceIndex(i)].SampleLevel(bindlessNearest, uv, 0).r;
	// The image must be in the layout given with its slot when a shader reads it.
	// Slots are written while frames are in flight (update-after-bind): a slot is not read by a frame
	// after its image is gone, and is given back with remove() once no frame still to run reads it.
	class BindlessTable {
	  public:
		enum Binding : uint32_t { IMAGES = 0, NEAREST_SAMPLER = 1, LINEAR_SAMPLER = 2, COMPARE_SAMPLER = 3, MATERIAL_SAMPLER = 4 };

		BindlessTable() = default;
		BindlessTable(const BindlessTable&)			   = delete;
		BindlessTable& operator=(const BindlessTable&) = delete;

		// Room for `capacity` images, less when the card takes fewer (getCapacity() says how many).
		bool create(device::GPU* gpu, uint32_t capacity = BINDLESS_DEFAULT_CAPACITY);
		void destroy();

		// The slot of the view, or BINDLESS_INVALID_INDEX when the table is full.
		uint32_t add(VkImageView view, VkImageLayout layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
		// Same slot, another view (an image made again at a new size).
		void	 update(uint32_t index, VkImageView view, VkImageLayout layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
		void	 remove(uint32_t index);

		// Binds the table as set BINDLESS_SET of a layout made with pipelineSetLayouts().
		void bind(VkCommandBuffer cmd, VkPipelineBindPoint bindPoint, VkPipelineLayout layout) const;

		// The set layouts of a pipeline: its own set (an empty one when it has none) then the table.
		std::vector<VkDescriptorSetLayout> pipelineSetLayouts(VkDescriptorSetLayout ownSet) const;

		VkDescriptorSetLayout getLayout() const { return layout_; }
		VkDescriptorSet		  getSet() const { return set_; }
		uint32_t			  getCapacity() const { return capacity_; }
		bool				  isValid() const { return set_ != VK_NULL_HANDLE; }

	  private:
		void write(uint32_t index, VkImageView view, VkImageLayout layout);

		device::GPU* gpu_ = nullptr;
		// Declared in the order they are made, so they are destroyed in the reverse one.
		vk::Sampler				nearest_;
		vk::Sampler				linear_;
		vk::Sampler				compare_;
		vk::Sampler				material_;
		vk::DescriptorSetLayout layout_;
		vk::DescriptorSetLayout emptyLayout_;
		vk::DescriptorPool		pool_;
		VkDescriptorSet			set_	  = VK_NULL_HANDLE; // freed with its pool
		uint32_t				capacity_ = 0;

		std::mutex			  mutex_; // slots and descriptor writes
		uint32_t			  nextSlot_ = 0;
		std::vector<uint32_t> freeSlots_;
	};

} // namespace renderApi::descriptor

#endif

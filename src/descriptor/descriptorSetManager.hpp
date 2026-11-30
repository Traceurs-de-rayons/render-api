#ifndef DESCRIPTOR_SET_MANAGER_HPP
#define DESCRIPTOR_SET_MANAGER_HPP

#include <cstdint>
#include <map>
#include <vector>
#include <vulkan/vulkan_core.h>

#include "utils/vkHandle.hpp"

namespace renderApi {
	class Buffer;
	class Texture;
	class Image;
	class Sampler;
}

namespace renderApi::device {
	struct GPU;
}

namespace renderApi::descriptor {

	inline constexpr uint32_t MAX_BINDLESS_TEXTURES = 128;

	enum class DescriptorType {
		UNIFORM_BUFFER,
		STORAGE_BUFFER,
		COMBINED_IMAGE_SAMPLER,
		SAMPLED_IMAGE,
		STORAGE_IMAGE,
		SAMPLER
	};

	VkDescriptorType toVkDescriptorType(DescriptorType type);

	struct DescriptorBinding {
		uint32_t		 binding;
		DescriptorType	 type;
		uint32_t		 count;
		VkShaderStageFlags stageFlags;

		Buffer*  buffer	 = nullptr;
		Texture* texture = nullptr;
		Image*	 image	 = nullptr;
		Sampler* sampler = nullptr;
		std::vector<Texture*> textureArray;
		VkImageView imageView	 = VK_NULL_HANDLE;
		VkSampler	 imageSampler = VK_NULL_HANDLE;
		VkImageLayout imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	};

	// Its VkDescriptorSet belongs to the pool it was allocated from, which frees it.
	class DescriptorSet {
	  public:
		DescriptorSet()									 = default;
		DescriptorSet(DescriptorSet&&) noexcept			 = default;
		DescriptorSet& operator=(DescriptorSet&&) noexcept = default;

		void addBinding(const DescriptorBinding& binding);
		void addBuffer(uint32_t binding, Buffer* buffer, DescriptorType type, VkShaderStageFlags stages);
		void addTexture(uint32_t binding, Texture* texture, VkShaderStageFlags stages);
		void addTextureArray(uint32_t binding, const std::vector<Texture*>& textures, VkShaderStageFlags stages);
		void addImage(uint32_t binding, Image* image, DescriptorType type, VkShaderStageFlags stages);
		void addSampler(uint32_t binding, Sampler* sampler, VkShaderStageFlags stages);
		void addImageView(uint32_t binding, VkImageView imageView, VkSampler sampler, VkShaderStageFlags stages,
						  VkImageLayout layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

		bool build(device::GPU* gpu, VkDescriptorPool pool);
		// Writes the descriptors. A set a frame in flight still uses may only be written for its texture
		// arrays (update-after-bind): for the other bindings, wait for the frames first.
		void update();
		void updateImageView(uint32_t binding, VkImageView imageView, VkSampler sampler);
		// Takes effect at the next update().
		void setTextureArray(uint32_t binding, const std::vector<Texture*>& textures);
		// Releases the layout and forgets the set; the bindings are kept for the next build().
		void destroy();

		VkDescriptorSet		  getHandle() const { return descriptorSet_; }
		VkDescriptorSetLayout getLayout() const { return layout_; }
		bool				  isBuilt() const { return descriptorSet_ != VK_NULL_HANDLE; }

		const std::vector<DescriptorBinding>& getBindings() const { return bindings_; }

	  private:
		device::GPU*				   gpu_			  = nullptr;
		VkDescriptorSet				   descriptorSet_ = VK_NULL_HANDLE;
		vk::DescriptorSetLayout		   layout_;
		std::vector<DescriptorBinding> bindings_;

	};

	// Sets by index. A set keeps its address until it is removed: createSet() never moves the others.
	class DescriptorSetManager {
	  public:
		DescriptorSetManager()							   = default;
		DescriptorSetManager(DescriptorSetManager&&) noexcept = default;
		DescriptorSetManager& operator=(DescriptorSetManager&&) noexcept = default;

		DescriptorSet* createSet(uint32_t setIndex = 0);
		DescriptorSet* getSet(uint32_t setIndex);
		void		   removeSet(uint32_t setIndex);
		void		   clearSets();

		bool build(device::GPU* gpu);
		// Releases the pool and the layouts; the sets and their bindings stay for the next build().
		void destroy();

		// In set index order. A pipeline uses one of these sets, bound as its set 0 (see
		// GraphicsPipeline::setDescriptorSetIndex): they are not bound side by side.
		std::vector<VkDescriptorSetLayout> getLayouts() const;
		std::vector<VkDescriptorSet>	   getDescriptorSets() const;

		uint32_t getSetCount() const { return static_cast<uint32_t>(sets_.size()); }
		bool	 isBuilt() const { return pool_ != VK_NULL_HANDLE; }

	  private:
		device::GPU*					  gpu_ = nullptr;
		vk::DescriptorPool				  pool_; // declared first: outlives the sets allocated from it
		std::map<uint32_t, DescriptorSet> sets_;

		bool createPool();
	};

}

#endif

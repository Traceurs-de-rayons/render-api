#ifndef IMAGE_HPP
#define IMAGE_HPP

#include "renderDevice.hpp"
#include "utils/vkHandle.hpp"

#include <cmath>
#include <cstdint>
#include <vulkan/vulkan_core.h>

namespace renderApi {

	class Buffer;

	enum class ImageType { IMAGE_1D, IMAGE_2D, IMAGE_3D, CUBE };

	enum class ImageUsage {
		TEXTURE,		  // Sampled in shaders
		RENDER_TARGET,	  // Color attachment
		DEPTH_STENCIL,	  // Depth/stencil attachment
		STORAGE,		  // Storage image (compute)
		TRANSFER_SRC,	  // Copy source
		TRANSFER_DST,	  // Copy destination
		COMBINED		  // Multiple usages
	};

	enum class ImageLayout {
		UNDEFINED,
		GENERAL,
		COLOR_ATTACHMENT,
		DEPTH_STENCIL_ATTACHMENT,
		SHADER_READ_ONLY,
		TRANSFER_SRC,
		TRANSFER_DST,
		PRESENT_SRC
	};

	struct ImageCreateInfo {
		uint32_t	width			= 1;
		uint32_t	height			= 1;
		uint32_t	depth			= 1;
		uint32_t	mipLevels		= 1;
		uint32_t	arrayLayers		= 1;
		VkFormat	format			= VK_FORMAT_R8G8B8A8_UNORM;
		ImageType	type			= ImageType::IMAGE_2D;
		ImageUsage	usage			= ImageUsage::TEXTURE;
		VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
	};

	class Image {
	  public:
		// Empty: holds nothing until an image is moved into it.
		Image() = default;
		// Makes the image, its memory and its view; throws std::runtime_error when the GPU cannot.
		Image(device::GPU* gpu, const ImageCreateInfo& info);

		Image(Image&&) noexcept			   = default;
		Image& operator=(Image&&) noexcept = default;

		// Releases it now instead of when it goes; it is then empty.
		void destroy();

		// Fills level 0 of every layer (size must be at least width*height*depth*layers*bytes per pixel),
		// makes the other levels from it when the format can be filtered, and leaves the image ready to
		// be sampled.
		bool uploadDataStaged(const void* data, size_t size);

		// The layout is tracked on the CPU, from the transitions made here: after a render pass or
		// commands that change it elsewhere, setCurrentLayout() says where it is.
		void transitionLayout(VkCommandBuffer cmd, ImageLayout newLayout);
		bool transitionLayout(ImageLayout newLayout);
		void setCurrentLayout(ImageLayout layout) { currentLayout_ = layout; }

		// Every level from level 0, which must be in TRANSFER_DST. False when the format cannot be
		// blitted with linear filtering.
		bool generateMipmaps();

		// Level 0 of every layer; the image goes back to the layout it had.
		bool copyToBuffer(Buffer& buffer);
		// Level 0 of every layer; the image is then ready to be sampled.
		bool copyFromBuffer(const Buffer& buffer);

		VkImage		  getHandle() const { return image_; }
		VkImageView	  getView() const { return imageView_; }
		VkDeviceMemory getMemory() const { return memory_; }
		VkFormat	  getFormat() const { return format_; }
		uint32_t	  getWidth() const { return width_; }
		uint32_t	  getHeight() const { return height_; }
		uint32_t	  getDepth() const { return depth_; }
		uint32_t	  getMipLevels() const { return mipLevels_; }
		uint32_t	  getArrayLayers() const { return arrayLayers_; }
		ImageLayout	  getCurrentLayout() const { return currentLayout_; }
		bool		  isValid() const { return image_ != VK_NULL_HANDLE; }

	  private:
		device::GPU* gpu_ = nullptr;
		// Declared in the order they are made, so they are destroyed in the reverse one.
		vk::DeviceMemory   memory_;
		vk::Image		   image_;
		vk::ImageView	   imageView_;
		VkFormat		   format_		  = VK_FORMAT_UNDEFINED;
		uint32_t		   width_		  = 0;
		uint32_t		   height_		  = 0;
		uint32_t		   depth_		  = 0;
		uint32_t		   mipLevels_	  = 1;
		uint32_t		   arrayLayers_	  = 1;
		ImageType		   type_		  = ImageType::IMAGE_2D;
		ImageUsage		   usage_		  = ImageUsage::TEXTURE;
		ImageLayout		   currentLayout_ = ImageLayout::UNDEFINED;
		VkImageAspectFlags aspectMask_	  = VK_IMAGE_ASPECT_COLOR_BIT;

		VkImageUsageFlags getVkUsageFlags() const;
		VkImageAspectFlags getAspectMask() const;	 // the view: depth alone for depth/stencil formats
		VkImageAspectFlags getBarrierAspect() const; // barriers: depth and stencil together
		size_t			   levelZeroSize() const;	 // bytes, 0 when the format size is not known
		bool			   recordMipmaps(VkCommandBuffer cmd);
		VkImageLayout	  convertLayout(ImageLayout layout) const;
	};

	// Bytes per pixel of the uncompressed formats in use, 0 for the others.
	uint32_t formatBytesPerPixel(VkFormat format);

	enum class FilterMode { NEAREST, LINEAR };

	enum class AddressMode { REPEAT, MIRRORED_REPEAT, CLAMP_TO_EDGE, CLAMP_TO_BORDER };

	struct SamplerCreateInfo {
		FilterMode	magFilter		= FilterMode::LINEAR;
		FilterMode	minFilter		= FilterMode::LINEAR;
		AddressMode addressModeU	= AddressMode::REPEAT;
		AddressMode addressModeV	= AddressMode::REPEAT;
		AddressMode addressModeW	= AddressMode::REPEAT;
		float		maxAnisotropy	= 1.0f;
		bool		enableAnisotropy = false;
		float		minLod			= 0.0f;
		float		maxLod			= VK_LOD_CLAMP_NONE;
		float		mipLodBias		= 0.0f;
		FilterMode	mipmapMode		= FilterMode::LINEAR;
		// Depth comparison (shadow maps): the fetch returns the filtered result of the test.
		bool		  compareEnable = false;
		VkCompareOp	  compareOp		= VK_COMPARE_OP_ALWAYS;
		VkBorderColor borderColor	= VK_BORDER_COLOR_INT_OPAQUE_BLACK;
	};

	class Sampler {
	  public:
		Sampler() = default;
		// Throws std::runtime_error when the GPU cannot make it.
		Sampler(device::GPU* gpu, const SamplerCreateInfo& info);

		Sampler(Sampler&&) noexcept			   = default;
		Sampler& operator=(Sampler&&) noexcept = default;

		void destroy();

		VkSampler getHandle() const { return sampler_; }
		bool	  isValid() const { return sampler_ != VK_NULL_HANDLE; }

	  private:
		device::GPU* gpu_ = nullptr;
		vk::Sampler	 sampler_;
	};

	class Texture {
	  public:
		Texture() = default;
		// Throws std::runtime_error when the GPU cannot make the image or the sampler.
		Texture(device::GPU* gpu, const ImageCreateInfo& imageInfo, const SamplerCreateInfo& samplerInfo);

		Texture(Texture&&) noexcept			   = default;
		Texture& operator=(Texture&&) noexcept = default;

		void destroy();

		bool uploadData(const void* data, size_t size);

		Image&	  getImage() { return image_; }
		Sampler&  getSampler() { return sampler_; }
		VkImageView getImageView() const { return image_.getView(); }
		VkSampler getSamplerHandle() const { return sampler_.getHandle(); }
		bool	  isValid() const { return image_.isValid() && sampler_.isValid(); }

	  private:
		Image	image_;
		Sampler sampler_;
	};

	// The helpers below do not throw: on failure they log why and return an empty object
	// (isValid() is false), for the code that reports errors by value.
	Image	createImage2D(device::GPU* gpu, uint32_t width, uint32_t height, VkFormat format, ImageUsage usage);
	Sampler createSampler(device::GPU* gpu, const SamplerCreateInfo& info);
	// The texture is uploaded when data is given; a failed upload gives an empty texture too.
	Texture createTexture2D(device::GPU* gpu, uint32_t width, uint32_t height, VkFormat format, const void* data, size_t dataSize,
							bool generateMipmaps = false);

}

#endif

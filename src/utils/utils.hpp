#ifndef UTILS_HPP
# define UTILS_HPP

# include <cstddef>
# include <string>
# include <vulkan/vulkan_core.h>

namespace renderApi {
	class Buffer;

	std::string generateRandomString(size_t length = 8);

	// RGBA8 pixels (4 bytes each, alpha dropped) to a binary PPM.
	bool saveBufferAsPPM(const std::string& filename, Buffer& buffer, uint32_t width, uint32_t height);
}

#endif

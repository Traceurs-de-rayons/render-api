#include "utils.hpp"

#include "buffer/buffer.hpp"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>

// The buffer is read with download(), mapped or not.
bool renderApi::saveBufferAsPPM(const std::string& filename, renderApi::Buffer& buffer, uint32_t width, uint32_t height) {
	if (!buffer.isValid()) {
		std::cerr << "Cannot save PPM: invalid buffer" << std::endl;
		return false;
	}

	const size_t pixelCount	  = static_cast<size_t>(width) * height;
	const size_t expectedSize = pixelCount * 4;
	if (buffer.getSize() < expectedSize) {
		std::cerr << "Cannot save PPM: buffer size mismatch (expected " << expectedSize << ", got " << buffer.getSize() << ")" << std::endl;
		return false;
	}

	std::vector<uint8_t> rgba(expectedSize);
	if (!buffer.download(rgba.data(), expectedSize)) {
		std::cerr << "Cannot save PPM: failed to read the buffer" << std::endl;
		return false;
	}

	std::vector<uint8_t> rgb(pixelCount * 3);
	for (size_t i = 0; i < pixelCount; ++i) {
		rgb[i * 3 + 0] = rgba[i * 4 + 0];
		rgb[i * 3 + 1] = rgba[i * 4 + 1];
		rgb[i * 3 + 2] = rgba[i * 4 + 2];
	}

	std::ofstream file(filename, std::ios::binary);
	if (!file.is_open()) {
		std::cerr << "Cannot save PPM: failed to open file " << filename << std::endl;
		return false;
	}
	file << "P6\n" << width << " " << height << "\n255\n";
	file.write(reinterpret_cast<const char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
	return static_cast<bool>(file);
}

#ifndef RENDER_API_HPP
#define RENDER_API_HPP

#include "renderDevice.hpp"
#include "renderInstance.hpp"
#include "image/image.hpp"
#include "query/queryPool.hpp"
#include "descriptor/descriptorSetManager.hpp"

#include <deque>
#include <string>
#include <vulkan/vulkan_core.h>

#define INIT_RENDER_API renderApi::Api _renderApiInstance

namespace renderApi {

	class Api {
		private:
			void	cleanup();
		public:
			Api() = default;
			~Api() { cleanup(); }

			Api(const Api&)			   = delete;
			Api& operator=(const Api&) = delete;
			Api(Api&&)				   = delete;
			Api& operator=(Api&&)	   = delete;
	};

	// A deque: adding an instance never moves the others, so the pointers handed out stay valid.
	instance::InitInstanceResult		  initNewInstance(const instance::Config& config);
	std::deque<instance::RenderInstance>& getInstances();
	instance::RenderInstance*			  getInstance(int index); // nullptr when out of range
	instance::RenderInstance*			  getInstance(const std::string& name);
	// Pauses or resumes every task on every GPU.
	void								  toggleRender();

}

#endif

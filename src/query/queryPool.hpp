#ifndef QUERY_POOL_HPP
#define QUERY_POOL_HPP

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <vulkan/vulkan_core.h>

#include "utils/vkHandle.hpp"

namespace renderApi::device {
	struct GPU;
}

namespace renderApi::query {

	enum class QueryType {
		TIMESTAMP,
		OCCLUSION,
		PIPELINE_STATISTICS
	};

	struct TimestampResult {
		std::string name;
		uint64_t	startTime;
		uint64_t	endTime;
		double		durationMs;
	};

	// Queries for one or several frames in flight: each frame has its own range of queryCount queries,
	// so a frame being recorded never resets those of a frame still running. Results are read from
	// the last frame submitted (markSubmitted); without markSubmitted, from the frame being recorded.
	class QueryPool {
	  public:
		QueryPool() = default;
		// Throws std::runtime_error when the GPU cannot make it.
		QueryPool(device::GPU* gpu, QueryType type, uint32_t queryCount, uint32_t frameCount = 1);

		QueryPool(QueryPool&&) noexcept			   = default;
		QueryPool& operator=(QueryPool&&) noexcept = default;

		void destroy();

		// Timestamp queries. queryIndex is within the frame (0 to getQueryCount() - 1).
		void writeTimestamp(VkCommandBuffer cmd, uint32_t queryIndex, VkPipelineStageFlagBits pipelineStage);
		// Scopes may nest: endTimestamp() closes the last one still open.
		void beginTimestamp(VkCommandBuffer cmd, const std::string& name);
		void endTimestamp(VkCommandBuffer cmd);

		// Starts recording frame `frame` (modulo the frame count): its queries are reset.
		void beginFrame(VkCommandBuffer cmd, uint32_t frame);
		// The frame being recorded was submitted: its results can be read (waiting is then safe).
		void markSubmitted();
		// beginFrame(cmd, 0).
		void reset(VkCommandBuffer cmd);
		void resetRange(VkCommandBuffer cmd, uint32_t firstQuery, uint32_t queryCount);

		// The queries written in the frame read (see above), from index 0 (any thread).
		bool getResults(std::vector<uint64_t>& results, bool wait = true);
		// The closed scopes of that frame, in the order they were begun (any thread).
		bool getTimestampResults(std::vector<TimestampResult>& results);

		// Milliseconds between two query indices of that frame.
		double getTimingMs(uint32_t startIndex, uint32_t endIndex);

		VkQueryPool getHandle() const { return queryPool_; }
		uint32_t	getQueryCount() const { return queryCount_; }
		uint32_t	getFrameCount() const { return static_cast<uint32_t>(frames_.size()); }
		QueryType	getType() const { return type_; }
		bool		isValid() const { return queryPool_ != VK_NULL_HANDLE; }

		// Get timestamp period (nanoseconds per tick)
		float getTimestampPeriod() const { return timestampPeriod_; }

	  private:
		device::GPU*  gpu_ = nullptr;
		vk::QueryPool queryPool_;
		uint32_t	  queryCount_	   = 0; // per frame
		QueryType	  type_			   = QueryType::TIMESTAMP;
		float		  timestampPeriod_ = 1.0f;

		// Written by the thread that records and read by others: guarded by mutex_.
		struct Scope {
			std::string name;
			uint32_t	start = 0;
			uint32_t	end	  = UINT32_MAX; // still open
		};
		struct Frame {
			uint32_t			used = 0; // queries written since beginFrame
			std::vector<Scope>	scopes;
			std::vector<size_t> openScopes; // indices in scopes
			bool				submitted = false;
		};
		std::unique_ptr<std::mutex> mutex_ = std::make_unique<std::mutex>();
		std::vector<Frame>			frames_;
		uint32_t					current_	   = 0;
		int							lastSubmitted_ = -1;
		bool						tracked_	   = false; // markSubmitted was called at least once

		uint32_t	 base(uint32_t frame) const { return frame * queryCount_; }
		const Frame* readableFrame(uint32_t& frameIndex) const; // under mutex_
		bool		 readResults(uint32_t frame, uint32_t count, std::vector<uint64_t>& results, bool wait);

		VkQueryType convertQueryType(QueryType type) const;
	};

	// Does not throw: on failure it logs why and returns an empty pool (isValid() is false).
	QueryPool createTimestampPool(device::GPU* gpu, uint32_t maxTimestamps = 64, uint32_t frameCount = 1);

} // namespace renderApi::query

#endif

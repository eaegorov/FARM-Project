// Color-VJP contributor sums on the packed gsplat tile ordering.
// Matches gsplat's 3DGS raster convention: pixel centres, alpha cutoff 1/255,
// alpha cap .999, exclusive transmittance cutoff 1e-4. Source data is read-only.
#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

__global__ void sum_contributors(
    const float* means, const float* conics, const float* opacity,
    const int64_t* original_ids, const int32_t* offsets, const int32_t* intersections,
    const float* weights, const float* depths, const float* tolerance,
    const float* observed, const float* alpha_image, const int32_t* last_ids, float* sums,
    int width, int height, int channels, int tile_width, int tile_height,
    int intersection_count, bool depth_gate, bool gate_positive,
    float absolute_tolerance, float relative_tolerance) {
    const int tile = blockIdx.x;
    const int x = (tile % tile_width) * 16 + threadIdx.x;
    const int y = (tile / tile_width) * 16 + threadIdx.y;
    const bool inside = x < width && y < height;
    const int pixel = y * width + x;
    const int begin = offsets[tile];
    const int end = tile + 1 == tile_width * tile_height ? intersection_count : offsets[tile + 1];
    float transmittance = inside ? 1.f - alpha_image[pixel] : 0.f;
    const int last = inside ? min(last_ids[pixel], end - 1) : begin - 1;
    const int lane = (threadIdx.y * 16 + threadIdx.x) % 32;
    int warp_last = last;
    for (int offset = 16; offset > 0; offset /= 2)
        warp_last = max(warp_last, __shfl_xor_sync(0xffffffff, warp_last, offset));
    for (int i = warp_last; i >= begin; --i) {
        const int packed = intersections[i];
        float contribution = 0.f;
        if (inside && i <= last) {
            const float dx = means[2 * packed] - (x + .5f);
            const float dy = means[2 * packed + 1] - (y + .5f);
            const float sigma = .5f * (conics[3 * packed] * dx * dx
                + conics[3 * packed + 2] * dy * dy) + conics[3 * packed + 1] * dx * dy;
            const float alpha = fminf(.999f, opacity[packed] * __expf(-sigma));
            if (sigma >= 0.f && alpha >= 1.f / 255.f) {
                // Match gsplat backward, including reconstruction from the
                // rounded final alpha and fast reciprocal. Forward T sums
                // differ measurably for nearly opaque pixels.
                transmittance *= __fdividef(1.f, 1.f - alpha);
                contribution = alpha * transmittance;
            }
        }
        if (__ballot_sync(0xffffffff, contribution != 0.f) == 0) continue;
        const int64_t original = original_ids[packed];
        const float z = depth_gate ? depths[packed] : 0.f;
        const float d = depth_gate && inside ? observed[pixel] : 0.f;
        const float tau = depth_gate ? fmaxf(tolerance[packed],
            absolute_tolerance + relative_tolerance * d) : 0.f;
        const bool known = !depth_gate || (isfinite(d) && d > 0.f);
        for (int channel = 0; channel < channels; ++channel) {
            float value = 0.f;
            if (contribution != 0.f) {
                float weight = weights[pixel * channels + channel];
                if (depth_gate && channel != channels - 1) {
                    const bool positive = channel % 2 == 0;
                    if (!known || (positive ? gate_positive && z > d + tau : d > z + tau)) weight = 0.f;
                }
                value = contribution * weight;
            }
            // One atomic per warp, as in native gsplat color backward. No
            // geometry or opacity derivatives are computed by this operator.
            for (int offset = 16; offset > 0; offset /= 2)
                value += __shfl_down_sync(0xffffffff, value, offset);
            if (lane == 0 && value != 0.f)
                atomicAdd(sums + original * channels + channel, value);
        }
    }
}

std::vector<at::Tensor> contributor_sums(
    at::Tensor means, at::Tensor conics, at::Tensor opacity,
    at::Tensor original_ids, at::Tensor offsets, at::Tensor intersections,
    at::Tensor weights, at::Tensor depths, at::Tensor tolerance,
    at::Tensor observed, at::Tensor alpha_image, at::Tensor last_ids,
    int64_t gaussian_count, bool depth_gate, bool gate_positive,
    double absolute_tolerance, double relative_tolerance) {
    const c10::cuda::CUDAGuard guard(means.device());
    for (auto value : {means, conics, opacity, weights, depths, tolerance, observed, alpha_image}) {
        TORCH_CHECK(value.is_cuda() && value.device() == means.device()
            && value.scalar_type() == at::kFloat && value.is_contiguous(),
            "contiguous float32 CUDA tensors on one device required");
    }
    for (auto value : {original_ids, offsets, intersections, last_ids})
        TORCH_CHECK(value.is_cuda() && value.device() == means.device() && value.is_contiguous(),
            "contiguous CUDA indices on the projection device required");
    TORCH_CHECK(original_ids.scalar_type() == at::kLong
        && offsets.scalar_type() == at::kInt && intersections.scalar_type() == at::kInt
        && last_ids.scalar_type() == at::kInt,
        "gsplat packed index dtypes required");
    const int h = weights.size(0), w = weights.size(1), c = weights.size(2);
    const int packed = means.size(0);
    TORCH_CHECK(means.dim() == 2 && means.size(1) == 2 && conics.numel() == packed * 3
        && opacity.numel() == packed && original_ids.numel() == packed
        && depths.numel() == packed && tolerance.numel() == packed && observed.numel() == h * w
        && alpha_image.numel() == h * w && last_ids.numel() == h * w
        && offsets.numel() == ((w + 15) / 16) * ((h + 15) / 16)
        && gaussian_count >= 0 && c >= 1 && c <= 32, "aligned packed single-camera contract required");
    auto sums = at::zeros({gaussian_count, c}, means.options());
    sum_contributors<<<offsets.numel(), dim3(16, 16), 0, c10::cuda::getCurrentCUDAStream()>>>(
        means.data_ptr<float>(), conics.data_ptr<float>(), opacity.data_ptr<float>(),
        original_ids.data_ptr<int64_t>(), offsets.data_ptr<int32_t>(), intersections.data_ptr<int32_t>(),
        weights.data_ptr<float>(), depths.data_ptr<float>(), tolerance.data_ptr<float>(), observed.data_ptr<float>(),
        alpha_image.data_ptr<float>(), last_ids.data_ptr<int32_t>(), sums.data_ptr<float>(),
        w, h, c, (w + 15) / 16, (h + 15) / 16,
        intersections.numel(), depth_gate, gate_positive, absolute_tolerance, relative_tolerance);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {sums};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("contributor_sums", &contributor_sums);
}

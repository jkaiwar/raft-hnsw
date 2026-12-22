#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Dist(f32);

impl Dist {
    pub fn new(d: f32) -> Self {
        if d.is_nan() {
            panic!("tried to build a NaN distance")
        } else {
            Self(d)
        }
    }
}

impl Eq for Dist {}

impl Ord for Dist {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.partial_cmp(other).unwrap()
    }
}

pub trait Metric {
    fn dist(&self, a: &[f32], b: &[f32]) -> Dist;
}

pub mod l2 {
    use super::*;

    #[derive(Debug, Clone, Copy, Default)]
    pub struct Scalar;

    impl Metric for Scalar {
        fn dist(&self, a: &[f32], b: &[f32]) -> Dist {
            assert_eq!(a.len(), b.len(), "vectors must have equal dimensions");

            Dist::new(squared_differences(a, b).sqrt())
        }
    }

    fn squared_differences(a: &[f32], b: &[f32]) -> f32 {
        let mut sum = 0.0;
        for (&a, &b) in a.iter().zip(b) {
            let difference = a - b;
            sum += difference * difference;
        }
        sum
    }

    #[derive(Debug, Clone, Copy)]
    pub struct Simd;

    impl Metric for Simd {
        fn dist(&self, a: &[f32], b: &[f32]) -> Dist {
            assert_eq!(a.len(), b.len(), "vectors must have equal dimensions");

            #[cfg(all(target_arch = "x86_64", target_feature = "avx"))]
            {
                let sum = unsafe { avx::squared_differences(a, b) };
                return Dist::new(sum.sqrt());
            }

            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            {
                let sum = unsafe { neon::squared_differences(a, b) };
                return Dist::new(sum.sqrt());
            }

            #[cfg(not(any(
                all(target_arch = "x86_64", target_feature = "avx"),
                all(target_arch = "aarch64", target_feature = "neon"),
            )))]
            {
                Scalar.dist(a, b)
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    mod avx {
        use std::arch::x86_64::{
            _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_setzero_ps, _mm256_storeu_ps,
            _mm256_sub_ps,
        };

        #[target_feature(enable = "avx")]
        pub(super) fn squared_differences(a: &[f32], b: &[f32]) -> f32 {
            const LANES: usize = 8;
            let (a_chunks, a_tail) = a.as_chunks::<LANES>();
            let (b_chunks, b_tail) = b.as_chunks::<LANES>();
            let mut sums = _mm256_setzero_ps();

            for (a_chunk, b_chunk) in a_chunks.iter().zip(b_chunks) {
                let (a_lanes, b_lanes) = unsafe {
                    (
                        _mm256_loadu_ps(a_chunk.as_ptr()),
                        _mm256_loadu_ps(b_chunk.as_ptr()),
                    )
                };
                let differences = _mm256_sub_ps(a_lanes, b_lanes);
                let squares = _mm256_mul_ps(differences, differences);
                sums = _mm256_add_ps(sums, squares);
            }

            let mut lane_sums = [0.0; LANES];

            unsafe { _mm256_storeu_ps(lane_sums.as_mut_ptr(), sums) };
            lane_sums.into_iter().sum::<f32>() + super::squared_differences(a_tail, b_tail)
        }
    }

    #[cfg(target_arch = "aarch64")]
    mod neon {
        use std::arch::aarch64::{
            vaddq_f32, vaddvq_f32, vdupq_n_f32, vld1q_f32, vmulq_f32, vsubq_f32,
        };

        #[target_feature(enable = "neon")]
        pub(super) fn squared_differences(a: &[f32], b: &[f32]) -> f32 {
            const LANES: usize = 4;
            let (a_chunks, a_tail) = a.as_chunks::<LANES>();
            let (b_chunks, b_tail) = b.as_chunks::<LANES>();
            let mut sums = vdupq_n_f32(0.0);

            for (a_chunk, b_chunk) in a_chunks.iter().zip(b_chunks) {
                let (a_lanes, b_lanes) =
                    unsafe { (vld1q_f32(a_chunk.as_ptr()), vld1q_f32(b_chunk.as_ptr())) };
                let differences = vsubq_f32(a_lanes, b_lanes);
                let squares = vmulq_f32(differences, differences);
                sums = vaddq_f32(sums, squares);
            }

            vaddvq_f32(sums) + super::squared_differences(a_tail, b_tail)
        }
    }
}

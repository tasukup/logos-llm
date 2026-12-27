//! Minimal dense tensor and low-precision conversion primitives.
//!
//! Designed as the mathematically verified reference implementation before
//! adding SIMD / Accelerate / Metal backends.

/// Converts an IEEE-754 `bf16` (stored as `u16`) to `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Converts an IEEE-754 `f16` (stored as `u16`) to `f32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x03ff) as u32;

    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal f16 -> normalized f32
            let mut f = frac;
            let mut e: i32 = -14;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03ff;
            sign | (((e + 127) as u32) << 23) | (f << 13)
        }
    } else if exp == 0x1f {
        // Inf or NaN
        sign | (0xff << 23) | (frac << 13)
    } else {
        // Normal f16
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };

    f32::from_bits(f32_bits)
}

/// Row-major dense `f32` tensor.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl Tensor {
    /// Creates a new tensor after validating that `data.len()` matches `shape`.
    pub fn new(shape: Vec<usize>, data: Vec<f32>) -> Result<Self, String> {
        let expected: usize = shape.iter().product();
        if expected != data.len() {
            return Err(format!(
                "shape {:?} expects {} elements, got {}",
                shape,
                expected,
                data.len()
            ));
        }
        Ok(Self { shape, data })
    }

    /// Creates a zero-initialized tensor with the given shape.
    pub fn zeros(shape: Vec<usize>) -> Self {
        let len: usize = shape.iter().product();
        Self {
            shape,
            data: vec![0.0; len],
        }
    }

    /// Reference 2D matrix multiplication: `(M, K) x (K, N) -> (M, N)`.
    pub fn matmul(&self, rhs: &Self) -> Result<Self, String> {
        if self.shape.len() != 2 || rhs.shape.len() != 2 {
            return Err(format!(
                "matmul currently requires 2D tensors, got {:?} and {:?}",
                self.shape, rhs.shape
            ));
        }
        let (m, k1) = (self.shape[0], self.shape[1]);
        let (k2, n) = (rhs.shape[0], rhs.shape[1]);
        if k1 != k2 {
            return Err(format!(
                "matmul inner dimension mismatch: ({m}, {k1}) x ({k2}, {n})"
            ));
        }

        let mut out = vec![0.0f32; m * n];
        for i in 0..m {
            for k in 0..k1 {
                let a = self.data[i * k1 + k];
                let rhs_row = &rhs.data[k * n..(k + 1) * n];
                let out_row = &mut out[i * n..(i + 1) * n];
                for j in 0..n {
                    out_row[j] += a * rhs_row[j];
                }
            }
        }
        Ok(Self {
            shape: vec![m, n],
            data: out,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_conversion_basics() {
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert_eq!(bf16_to_f32(0xbf80), -1.0);
        assert_eq!(bf16_to_f32(0x4000), 2.0);
        assert_eq!(bf16_to_f32(0x0000), 0.0);
    }

    #[test]
    fn f16_conversion_basics() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xbc00), -1.0);
        assert_eq!(f16_to_f32(0x4000), 2.0);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!(f16_to_f32(0x7c00).is_infinite());
    }

    #[test]
    fn matmul_2x3_by_3x2() {
        let a = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let b = Tensor::new(vec![3, 2], vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]).unwrap();
        let c = a.matmul(&b).unwrap();
        assert_eq!(c.shape, vec![2, 2]);
        assert_eq!(c.data, vec![58.0, 64.0, 139.0, 154.0]);
    }
}

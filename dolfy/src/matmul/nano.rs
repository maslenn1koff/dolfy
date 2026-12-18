macro_rules! define_nano_matmul {
    ($ty:ident) => {
        paste::paste! {
            /// # Safety
            /// `a.len() == m * k`, `b.len() == k * n`, `c.len() == m * n`
            #[inline(always)]
            pub(crate) unsafe fn [<nano_matmul_compute_$ty>](a: &[$ty], b: &[$ty], c: &mut [$ty], m: usize, n: usize, k: usize, alpha: $ty, beta: $ty) {
                for i in 0..m {
                    let c_row = unsafe { c.get_unchecked_mut(i*n..(i+1)*n) };
                    if beta == 0.0 {
                        c_row.fill(0.0);
                    } else {
                        for el in c_row.iter_mut() {
                            *el *= beta
                        }
                    }

                    for p in 0..k {
                        let a_value = *unsafe { a.get_unchecked(i * k + p) } * alpha;
                        let b_row = unsafe { b.get_unchecked(p*n..(p+1)*n) };

                        for j in 0..n {
                            unsafe {
                                *c_row.get_unchecked_mut(j) += a_value * b_row.get_unchecked(j);
                            }
                        }
                    }
                }
            }

            /// Computes `C = alpha * A * B + beta * C` (row-major, naive ikj order).
            /// Panics if `a.len() != m * k`, `b.len() != k * n`, or `c.len() != m * n`.
            #[inline]
            pub fn [<nano_matmul_$ty>](a: &[$ty], b: &[$ty], c: &mut [$ty], m: usize, n: usize, k: usize, alpha: $ty, beta: $ty) {
                assert_eq!(a.len(), m.checked_mul(k).expect("m*k overflow"));
                assert_eq!(b.len(), k.checked_mul(n).expect("k*n overflow"));
                assert_eq!(c.len(), m.checked_mul(n).expect("m*n overflow"));

                if m == 0 || n == 0 {
                    return
                }
                if k == 0 || alpha == 0.0 {
                    if beta == 0.0 {
                        c.fill(0.0);
                    } else {
                        for el in c.iter_mut() {
                            *el *= beta
                        }
                    };
                    return
                }

                unsafe { [<nano_matmul_compute_$ty>](a, b, c, m, n, k, alpha, beta) };
            }
        }
    };
}

define_nano_matmul!(f32);
define_nano_matmul!(f64);

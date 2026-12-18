#[cfg(test)]
mod tests {
    macro_rules! test_matmul {
        ($ty:ident, $name:ident, $matmul:expr) => {
            paste::paste! {
                #[test]
                fn [<$name _basic_ $ty>]() {
                    let a = [1.0, 2.0, 3.0, 4.0];
                    let b = [5.0, 6.0, 7.0, 8.0];
                    let mut c = [0.0; 4];

                    $matmul(&a, &b, &mut c, 2, 2, 2, 1.0, 0.0);

                    assert_eq!(c, [19.0, 22.0, 43.0, 50.0]);
                }

                #[test]
                fn [<$name _alpha_beta_ $ty>]() {
                    let a = [1.0, 2.0, 3.0, 4.0];
                    let b = [5.0, 6.0, 7.0, 8.0];
                    let mut c = [10.0, 20.0, 30.0, 40.0];

                    $matmul(&a, &b, &mut c, 2, 2, 2, 2.0, 3.0);

                    assert_eq!(c, [68.0, 104.0, 176.0, 220.0]);
                }

                #[test]
                fn [<$name _alpha_zero_ $ty>]() {
                    let a = [1.0];
                    let b = [3.0, 4.0];
                    let mut c = [5.0, 6.0];

                    $matmul(&a, &b, &mut c, 1, 2, 1, 0.0, 2.0);

                    assert_eq!(c, [10.0, 12.0]);
                }

                #[test]
                fn [<$name _beta_zero_ $ty>]() {
                    let a = [1.0];
                    let b = [3.0, 4.0];
                    let mut c = [<$ty>::NAN; 2];

                    $matmul(&a, &b, &mut c, 1, 2, 1, 1.0, 0.0);

                    assert_eq!(c, [3.0, 4.0]);
                }

                #[test]
                fn [<$name _k_zero_ $ty>]() {
                    let a: [$ty; 0] = [];
                    let b: [$ty; 0] = [];
                    let mut c = [2.0, 4.0];

                    $matmul(&a, &b, &mut c, 1, 2, 0, 1.0, 3.0);

                    assert_eq!(c, [6.0, 12.0]);
                }

                #[test]
                fn [<$name _empty_dimensions_ $ty>]() {
                    let a: [$ty; 0] = [];
                    let b: [$ty; 0] = [];
                    let mut c: [$ty; 0] = [];

                    $matmul(&a, &b, &mut c, 0, 0, 0, 1.0, 0.0);
                }

                #[test]
                fn [<$name _rect_ $ty>]() {
                    let a: [$ty; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
                    let b: [$ty; 12] = [1.0, 2.0, 3.0, 4.0,
                                        5.0, 6.0, 7.0, 8.0,
                                        9.0, 10.0, 11.0, 12.0];
                    let mut c: [$ty; 8] = [0.0; 8];

                    $matmul(&a, &b, &mut c, 2, 4, 3, 1.0, 0.0);

                    assert_eq!(c, [38.0, 44.0, 50.0, 56.0, 83.0, 98.0, 113.0, 128.0]);
                }

                #[test]
                fn [<$name _beta_one_ $ty>]() {
                    let a: [$ty; 4] = [1.0, 2.0, 3.0, 4.0];
                    let b: [$ty; 4] = [5.0, 6.0, 7.0, 8.0];
                    let mut c: [$ty; 4] = [100.0, 200.0, 300.0, 400.0];

                    $matmul(&a, &b, &mut c, 2, 2, 2, 1.0, 1.0);

                    assert_eq!(c, [119.0, 222.0, 343.0, 450.0]);
                }

                #[test]
                fn [<$name _beta_one_zero_contribution_ $ty>]() {
                    let a: [$ty; 4] = [0.0; 4];
                    let b: [$ty; 4] = [1.0, 2.0, 3.0, 4.0];
                    let mut c: [$ty; 4] = [5.0, 6.0, 7.0, 8.0];

                    $matmul(&a, &b, &mut c, 2, 2, 2, 1.0, 1.0);

                    assert_eq!(c, [5.0, 6.0, 7.0, 8.0]);
                }

                #[test]
                fn [<$name _alpha_zero_beta_one_ $ty>]() {
                    let a: [$ty; 4] = [1.0; 4];
                    let b: [$ty; 4] = [1.0; 4];
                    let mut c: [$ty; 4] = [5.0, 6.0, 7.0, 8.0];

                    $matmul(&a, &b, &mut c, 2, 2, 2, 0.0, 1.0);

                    assert_eq!(c, [5.0, 6.0, 7.0, 8.0]);
                }

                #[test]
                fn [<$name _alpha_zero_beta_zero_ $ty>]() {
                    let a: [$ty; 1] = [1.0];
                    let b: [$ty; 2] = [3.0, 4.0];
                    let mut c: [$ty; 2] = [<$ty>::NAN; 2];

                    $matmul(&a, &b, &mut c, 1, 2, 1, 0.0, 0.0);

                    assert_eq!(c, [0.0, 0.0]);
                }

                #[test]
                fn [<$name _k_zero_beta_zero_ $ty>]() {
                    let a: [$ty; 0] = [];
                    let b: [$ty; 0] = [];
                    let mut c: [$ty; 6] = [<$ty>::NAN; 6];

                    $matmul(&a, &b, &mut c, 2, 3, 0, 1.0, 0.0);

                    assert_eq!(c, [0.0; 6]);
                }

                #[test]
                fn [<$name _k_zero_beta_one_ $ty>]() {
                    let a: [$ty; 0] = [];
                    let b: [$ty; 0] = [];
                    let mut c: [$ty; 4] = [1.0, 2.0, 3.0, 4.0];

                    $matmul(&a, &b, &mut c, 2, 2, 0, 1.0, 1.0);

                    assert_eq!(c, [1.0, 2.0, 3.0, 4.0]);
                }

                #[test]
                fn [<$name _m_zero_ $ty>]() {
                    let a: [$ty; 0] = [];
                    let b: [$ty; 2] = [1.0, 2.0];
                    let mut c: [$ty; 0] = [];

                    $matmul(&a, &b, &mut c, 0, 2, 1, 1.0, 0.0);
                    assert!(c.is_empty());
                }

                #[test]
                fn [<$name _n_zero_ $ty>]() {
                    let a: [$ty; 6] = [1.0; 6];
                    let b: [$ty; 0] = [];
                    let mut c: [$ty; 0] = [];

                    $matmul(&a, &b, &mut c, 2, 0, 3, 1.0, 0.0);
                    assert!(c.is_empty());
                }

                #[test]
                #[should_panic]
                fn [<$name _panic_a_len_ $ty>]() {
                    let a: [$ty; 3] = [1.0, 2.0, 3.0];
                    let b: [$ty; 4] = [1.0; 4];
                    let mut c: [$ty; 4] = [0.0; 4];
                    $matmul(&a, &b, &mut c, 2, 2, 2, 1.0, 0.0);
                }

                #[test]
                #[should_panic]
                fn [<$name _panic_b_len_ $ty>]() {
                    let a: [$ty; 4] = [1.0; 4];
                    let b: [$ty; 3] = [1.0; 3];
                    let mut c: [$ty; 4] = [0.0; 4];
                    $matmul(&a, &b, &mut c, 2, 2, 2, 1.0, 0.0);
                }

                #[test]
                #[should_panic]
                fn [<$name _panic_c_len_ $ty>]() {
                    let a: [$ty; 4] = [1.0; 4];
                    let b: [$ty; 4] = [1.0; 4];
                    let mut c: [$ty; 3] = [0.0; 3];
                    $matmul(&a, &b, &mut c, 2, 2, 2, 1.0, 0.0);
                }
            }
        };
    }

    test_matmul!(f32, nano, crate::matmul::nano::nano_matmul_f32);
    test_matmul!(f64, nano, crate::matmul::nano::nano_matmul_f64);
}

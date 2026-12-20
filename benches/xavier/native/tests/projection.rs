use tegra_dla::{Error, Int8Projection};

#[test]
fn one_hot_and_gain() {
    let mut w = vec![0.0; 32 * 64];
    for r in 0..32 {
        w[r * 64 + r] = if r % 2 == 0 { 2.0 } else { -4.0 };
    }
    let im = Int8Projection::pack(&w, 64, 1.0).unwrap();
    assert_eq!(im.shift, 21);
    assert_eq!(im.multipliers, vec![16513; 32]);
    for r in 0..32 {
        let sign = if r % 2 == 0 { 1 } else { -1 };
        assert_eq!(im.gains[r], w[r * 64 + r].abs() / 127.);
        for c in 0..64 {
            assert_eq!(im.filters[r * 64 + c], if c == r { sign * 127 } else { 0 });
        }
    }
}

#[test]
fn multi_group_order_and_signed_dots() {
    let (n, k) = (96, 192);
    let w: Vec<f32> = (0..n * k)
        .map(|i| (((i * 103 + i / k * 7) % 255) as f32 - 127.) * (i / k + 1) as f32)
        .collect();
    let im = Int8Projection::pack(&w, k, 1.5).unwrap();
    let mut cursor = 0;
    for row in (0..n).step_by(32) {
        for ch in (0..k).step_by(64) {
            for r in row..row + 32 {
                let peak = w[r * k..r * k + k]
                    .iter()
                    .fold(0.0f32, |a, v| a.max(v.abs()));
                for x in &w[r * k + ch..r * k + ch + 64] {
                    let ideal = 127. * x / peak;
                    assert!((f32::from(im.filters[cursor]) - ideal).abs() <= 0.5001);
                    cursor += 1;
                }
            }
        }
    }
    assert_eq!(cursor, w.len());
    // Independent input at a single channel, including both ends of
    // each tile. Restore the 127-based input and output scales.
    for r in 0..n {
        for c in [0, 63, 64, 127, 128, k - 1] {
            let off = r / 32 * 32 * k + c / 64 * 2048 + r % 32 * 64 + c % 64;
            let dot = -127i64 * i64::from(im.filters[off]);
            let code = (dot * i64::from(im.multipliers[r])) as f64 / (1u64 << im.shift) as f64;
            let value = code * f64::from(im.gains[r]);
            let peak = w[r * k..r * k + k]
                .iter()
                .fold(0.0f32, |a, v| a.max(v.abs()));
            assert!((value + f64::from(w[r * k + c])).abs() < f64::from(peak) * 0.005);
        }
    }
}

#[test]
fn invalid_shapes_and_ranges() {
    let mut w = vec![1.0; 2048];
    for k in [0, 1, 32, 63, 65, 128, 8192, usize::MAX] {
        assert_eq!(
            Int8Projection::pack(&w, k, 1.).unwrap_err(),
            Error::InvalidValue
        );
    }
    for n in [0, 2047, 2049] {
        assert!(Int8Projection::pack(&vec![1.; n], 64, 1.).is_err());
    }
    for clip in [
        0.,
        -1.,
        f32::NAN,
        f32::INFINITY,
        f32::MIN_POSITIVE,
        f32::MAX,
    ] {
        assert!(Int8Projection::pack(&w, 64, clip).is_err());
    }
    for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        w[2047] = v;
        assert_eq!(
            Int8Projection::pack(&w, 64, 1.).unwrap_err(),
            Error::InvalidValue
        );
    }
    w[31 * 64..].fill(0.);
    assert_eq!(
        Int8Projection::pack(&w, 64, 1.).unwrap_err(),
        Error::InvalidValue
    );
}

#[test]
fn preserve_reciprocal_rounding() {
    let mut row = [0.0; 64];
    row[..4].copy_from_slice(&[127.0, 50.5, 2.0, -50.5]);
    let im = Int8Projection::pack(&row.repeat(32), 64, 1.25).unwrap();
    // Dividing 127 directly by the normalized peak gives +/-50 here.
    for block in im.filters.chunks_exact(64) {
        assert_eq!(&block[..4], &[127, 51, 2, -51]);
        assert!(block[4..].iter().all(|&x| x == 0));
    }
}

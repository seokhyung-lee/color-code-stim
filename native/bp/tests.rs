use super::Bp;

fn decoder(method: &str, schedule: &str, iterations: usize) -> Bp {
    Bp::new(
        3,
        &[0, 3, 6, 9],
        &[0, 1, 2, 1, 2, 3, 2, 3, 4],
        &[0.1; 5],
        iterations,
        method,
        schedule,
        0.0,
    )
    .unwrap()
}

fn run(bp: &mut Bp, syndrome: &[u8]) -> (bool, [u8; 5], [f64; 5]) {
    let mut pred = [255; 5];
    let mut llrs = [f64::NAN; 5];
    let converged = bp.decode(syndrome, &mut pred, &mut llrs).unwrap();
    (converged, pred, llrs)
}

#[test]
fn python_reference_for_parallel_product_and_adaptive_min_sum() {
    // Fresh ldpc 2.4.1 BpDecoder, two iterations, ms_scaling_factor=0.
    let (converged, pred, llrs) = run(&mut decoder("prod sum", "0", 2), &[1, 0, 0]);
    assert!(converged);
    assert_eq!(pred, [1, 0, 0, 0, 0]);
    assert!((llrs[0] + 1.3180271264110255).abs() < 1e-12);
    let (converged, pred, llrs) = run(&mut decoder("MS", "P", 2), &[1, 0, 1]);
    assert!(!converged);
    assert_eq!(pred, [0, 0, 1, 0, 0]);
    assert!((llrs[2] + 0.2746530721670273).abs() < 1e-12);
}

#[test]
fn shots_reset_outputs_and_relative_schedule_ties() {
    for method in ["product_sum", "minimum_sum"] {
        for schedule in ["parallel", "serial", "serial_relative"] {
            let mut reused = decoder(method, schedule, 2);
            for shot in [[1, 0, 0], [1, 0, 1], [0, 0, 0], [1, 1, 0], [0, 1, 1]] {
                let expected = run(&mut decoder(method, schedule, 2), &shot);
                assert_eq!(run(&mut reused, &shot), expected);
                if shot == [0; 3] {
                    assert_eq!(expected, (true, [0; 5], [0.0; 5]));
                }
            }
        }
    }
}

#[test]
fn zero_iteration_option_uses_bit_count() {
    let mut automatic = decoder("1", "2", 0);
    let mut explicit = decoder("min sum", "sr", 5);
    assert_eq!(
        run(&mut automatic, &[1, 0, 1]),
        run(&mut explicit, &[1, 0, 1])
    );
}

#[test]
fn rejects_bad_coordinates_options_and_buffers() {
    let create = |ptr: &[usize], idx: &[usize]| Bp::new(2, ptr, idx, &[0.1; 3], 10, "ps", "s", 1.0);
    assert!(create(&[], &[]).is_err());
    assert!(create(&[0, 2, 1], &[0]).is_err());
    assert!(create(&[0, 0, 1], &[3]).is_err());
    assert!(create(&[0, 0, 2], &[0]).is_err());
    assert!(Bp::new(1, &[0, 0], &[], &[0.1; 2], 10, "bad", "s", 1.0).is_err());
    assert!(Bp::new(1, &[0, 0], &[], &[0.1; 2], 10, "ps", "bad", 1.0).is_err());
    assert!(Bp::new(1, &[0, 1], &[0], &[0.1], 10, "ps", "s", 1.0).is_err());
    let mut bp = create(&[0, 1, 2], &[0, 2]).unwrap();
    assert!(bp.decode(&[1], &mut [0; 3], &mut [0.0; 3]).is_err());
    assert!(bp.decode(&[2, 0], &mut [0; 3], &mut [0.0; 3]).is_err());
    assert!(bp.decode(&[0, 0], &mut [0; 2], &mut [0.0; 3]).is_err());
    assert!(bp.decode(&[0, 0], &mut [0; 3], &mut [0.0; 2]).is_err());
}

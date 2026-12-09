// SPDX-License-Identifier: MIT
//! Pure command-byte tests. No RM/device/container calls.
//! Golden vectors generated against public OGKM 615.71.09 class headers
//! cla06f/cla16f/clb06f/clc06f/clc36f/clc46f.
//! Fixture SHA256: 0ae5e540d6ac4e3a4a592374167d08a7543fdaa0bad458350c48183f826a6a0b.
//! The later channel classes use the audited Turing-compatible host methods;
//! the oracle directly verifies the six headers above, not later GPU hardware.
use super::{
    SemaphoreOp, host_l2_sysmem_invalidate, host_semaphore, host_visibility, prefix_methods,
};

type SemGolden = (u32, bool, u64, u64, bool, bool, &'static [u32]);
#[rustfmt::skip]
const SEM_GOLDENS: &[SemGolden] = &[
(0xa06f,false,0x0,0x0,false,false,&[0x20040004,0x00000000,0x00000000,0x00000000,0x01000002,]),
(0xa06f,false,0x0,0x0,false,true,&[0x20040004,0x00000000,0x00000000,0x00000000,0x01000002,]),
(0xa06f,false,0x0,0x0,true,false,&[0x20040004,0x00000000,0x00000000,0x00000000,0x00001004,]),
(0xa06f,false,0x0,0x0,true,true,&[0x20040004,0x00000000,0x00000000,0x00000000,0x00001004,]),
(0xa06f,false,0x1234567890,0x12345678abcdef01,false,false,&[0x20040004,0x00000012,0x34567890,0xabcdef01,0x01000002,]),
(0xa06f,false,0x1234567890,0x12345678abcdef01,false,true,&[0x20040004,0x00000012,0x34567890,0xabcdef01,0x01000002,]),
(0xa06f,false,0x1234567890,0x12345678abcdef01,true,false,&[0x20040004,0x00000012,0x34567890,0xabcdef01,0x00001004,]),
(0xa06f,false,0x1234567890,0x12345678abcdef01,true,true,&[0x20040004,0x00000012,0x34567890,0xabcdef01,0x00001004,]),
(0xa06f,false,0xfffffffff0,0xffffffffffffffff,false,false,&[0x20040004,0x000000ff,0xfffffff0,0xffffffff,0x01000002,]),
(0xa06f,false,0xfffffffff0,0xffffffffffffffff,false,true,&[0x20040004,0x000000ff,0xfffffff0,0xffffffff,0x01000002,]),
(0xa06f,false,0xfffffffff0,0xffffffffffffffff,true,false,&[0x20040004,0x000000ff,0xfffffff0,0xffffffff,0x00001004,]),
(0xa06f,false,0xfffffffff0,0xffffffffffffffff,true,true,&[0x20040004,0x000000ff,0xfffffff0,0xffffffff,0x00001004,]),
(0xa16f,false,0x0,0x0,false,false,&[0x20040004,0x00000000,0x00000000,0x00000000,0x01000002,]),
(0xa16f,false,0x0,0x0,false,true,&[0x20040004,0x00000000,0x00000000,0x00000000,0x01000002,]),
(0xa16f,false,0x0,0x0,true,false,&[0x20040004,0x00000000,0x00000000,0x00000000,0x00001004,]),
(0xa16f,false,0x0,0x0,true,true,&[0x20040004,0x00000000,0x00000000,0x00000000,0x00001004,]),
(0xa16f,false,0x1234567890,0x12345678abcdef01,false,false,&[0x20040004,0x00000012,0x34567890,0xabcdef01,0x01000002,]),
(0xa16f,false,0x1234567890,0x12345678abcdef01,false,true,&[0x20040004,0x00000012,0x34567890,0xabcdef01,0x01000002,]),
(0xa16f,false,0x1234567890,0x12345678abcdef01,true,false,&[0x20040004,0x00000012,0x34567890,0xabcdef01,0x00001004,]),
(0xa16f,false,0x1234567890,0x12345678abcdef01,true,true,&[0x20040004,0x00000012,0x34567890,0xabcdef01,0x00001004,]),
(0xa16f,false,0xfffffffff0,0xffffffffffffffff,false,false,&[0x20040004,0x000000ff,0xfffffff0,0xffffffff,0x01000002,]),
(0xa16f,false,0xfffffffff0,0xffffffffffffffff,false,true,&[0x20040004,0x000000ff,0xfffffff0,0xffffffff,0x01000002,]),
(0xa16f,false,0xfffffffff0,0xffffffffffffffff,true,false,&[0x20040004,0x000000ff,0xfffffff0,0xffffffff,0x00001004,]),
(0xa16f,false,0xfffffffff0,0xffffffffffffffff,true,true,&[0x20040004,0x000000ff,0xfffffff0,0xffffffff,0x00001004,]),
(0xb06f,false,0x0,0x0,false,false,&[0x20040004,0x00000000,0x00000000,0x00000000,0x01000002,]),
(0xb06f,false,0x0,0x0,false,true,&[0x20040004,0x00000000,0x00000000,0x00000000,0x01000002,]),
(0xb06f,false,0x0,0x0,true,false,&[0x20040004,0x00000000,0x00000000,0x00000000,0x00001004,]),
(0xb06f,false,0x0,0x0,true,true,&[0x20040004,0x00000000,0x00000000,0x00000000,0x00001004,]),
(0xb06f,false,0x1234567890,0x12345678abcdef01,false,false,&[0x20040004,0x00000012,0x34567890,0xabcdef01,0x01000002,]),
(0xb06f,false,0x1234567890,0x12345678abcdef01,false,true,&[0x20040004,0x00000012,0x34567890,0xabcdef01,0x01000002,]),
(0xb06f,false,0x1234567890,0x12345678abcdef01,true,false,&[0x20040004,0x00000012,0x34567890,0xabcdef01,0x00001004,]),
(0xb06f,false,0x1234567890,0x12345678abcdef01,true,true,&[0x20040004,0x00000012,0x34567890,0xabcdef01,0x00001004,]),
(0xb06f,false,0xfffffffff0,0xffffffffffffffff,false,false,&[0x20040004,0x000000ff,0xfffffff0,0xffffffff,0x01000002,]),
(0xb06f,false,0xfffffffff0,0xffffffffffffffff,false,true,&[0x20040004,0x000000ff,0xfffffff0,0xffffffff,0x01000002,]),
(0xb06f,false,0xfffffffff0,0xffffffffffffffff,true,false,&[0x20040004,0x000000ff,0xfffffff0,0xffffffff,0x00001004,]),
(0xb06f,false,0xfffffffff0,0xffffffffffffffff,true,true,&[0x20040004,0x000000ff,0xfffffff0,0xffffffff,0x00001004,]),
(0xc06f,false,0x0,0x0,false,false,&[0x20040004,0x00000000,0x00000000,0x00000000,0x01000002,]),
(0xc06f,false,0x0,0x0,false,true,&[0x20040004,0x00000000,0x00000000,0x00000000,0x01000002,]),
(0xc06f,false,0x0,0x0,true,false,&[0x20040004,0x00000000,0x00000000,0x00000000,0x00001004,]),
(0xc06f,false,0x0,0x0,true,true,&[0x20040004,0x00000000,0x00000000,0x00000000,0x00001004,]),
(0xc06f,false,0x1234567890,0x12345678abcdef01,false,false,&[0x20040004,0x00000012,0x34567890,0xabcdef01,0x01000002,]),
(0xc06f,false,0x1234567890,0x12345678abcdef01,false,true,&[0x20040004,0x00000012,0x34567890,0xabcdef01,0x01000002,]),
(0xc06f,false,0x1234567890,0x12345678abcdef01,true,false,&[0x20040004,0x00000012,0x34567890,0xabcdef01,0x00001004,]),
(0xc06f,false,0x1234567890,0x12345678abcdef01,true,true,&[0x20040004,0x00000012,0x34567890,0xabcdef01,0x00001004,]),
(0xc06f,false,0xfffffffff0,0xffffffffffffffff,false,false,&[0x20040004,0x000000ff,0xfffffff0,0xffffffff,0x01000002,]),
(0xc06f,false,0xfffffffff0,0xffffffffffffffff,false,true,&[0x20040004,0x000000ff,0xfffffff0,0xffffffff,0x01000002,]),
(0xc06f,false,0xfffffffff0,0xffffffffffffffff,true,false,&[0x20040004,0x000000ff,0xfffffff0,0xffffffff,0x00001004,]),
(0xc06f,false,0xfffffffff0,0xffffffffffffffff,true,true,&[0x20040004,0x000000ff,0xfffffff0,0xffffffff,0x00001004,]),
(0xc36f,false,0x0,0x0,false,false,&[0x20050017,0x00000000,0x00000000,0x00000000,0x00000000,0x00100001,]),
(0xc36f,false,0x0,0x0,false,true,&[0x20050017,0x00000000,0x00000000,0x00000000,0x00000000,0x02100001,]),
(0xc36f,false,0x0,0x0,true,false,&[0x20050017,0x00000000,0x00000000,0x00000000,0x00000000,0x00001003,]),
(0xc36f,false,0x0,0x0,true,true,&[0x20050017,0x00000000,0x00000000,0x00000000,0x00000000,0x00001003,]),
(0xc36f,true,0x0,0x0,false,false,&[0x20050017,0x00000000,0x00000000,0x00000000,0x00000000,0x01100001,]),
(0xc36f,true,0x0,0x0,false,true,&[0x20050017,0x00000000,0x00000000,0x00000000,0x00000000,0x03100001,]),
(0xc36f,true,0x0,0x0,true,false,&[0x20050017,0x00000000,0x00000000,0x00000000,0x00000000,0x01001002,]),
(0xc36f,true,0x0,0x0,true,true,&[0x20050017,0x00000000,0x00000000,0x00000000,0x00000000,0x01001002,]),
(0xc36f,false,0x1234567890,0x12345678abcdef01,false,false,&[0x20050017,0x34567890,0x00000012,0xabcdef01,0x00000000,0x00100001,]),
(0xc36f,false,0x1234567890,0x12345678abcdef01,false,true,&[0x20050017,0x34567890,0x00000012,0xabcdef01,0x00000000,0x02100001,]),
(0xc36f,false,0x1234567890,0x12345678abcdef01,true,false,&[0x20050017,0x34567890,0x00000012,0xabcdef01,0x00000000,0x00001003,]),
(0xc36f,false,0x1234567890,0x12345678abcdef01,true,true,&[0x20050017,0x34567890,0x00000012,0xabcdef01,0x00000000,0x00001003,]),
(0xc36f,true,0x1234567890,0x12345678abcdef01,false,false,&[0x20050017,0x34567890,0x00000012,0xabcdef01,0x12345678,0x01100001,]),
(0xc36f,true,0x1234567890,0x12345678abcdef01,false,true,&[0x20050017,0x34567890,0x00000012,0xabcdef01,0x12345678,0x03100001,]),
(0xc36f,true,0x1234567890,0x12345678abcdef01,true,false,&[0x20050017,0x34567890,0x00000012,0xabcdef01,0x12345678,0x01001002,]),
(0xc36f,true,0x1234567890,0x12345678abcdef01,true,true,&[0x20050017,0x34567890,0x00000012,0xabcdef01,0x12345678,0x01001002,]),
(0xc36f,false,0xfffffffff0,0xffffffffffffffff,false,false,&[0x20050017,0xfffffff0,0x000000ff,0xffffffff,0x00000000,0x00100001,]),
(0xc36f,false,0xfffffffff0,0xffffffffffffffff,false,true,&[0x20050017,0xfffffff0,0x000000ff,0xffffffff,0x00000000,0x02100001,]),
(0xc36f,false,0xfffffffff0,0xffffffffffffffff,true,false,&[0x20050017,0xfffffff0,0x000000ff,0xffffffff,0x00000000,0x00001003,]),
(0xc36f,false,0xfffffffff0,0xffffffffffffffff,true,true,&[0x20050017,0xfffffff0,0x000000ff,0xffffffff,0x00000000,0x00001003,]),
(0xc36f,true,0xfffffffff0,0xffffffffffffffff,false,false,&[0x20050017,0xfffffff0,0x000000ff,0xffffffff,0xffffffff,0x01100001,]),
(0xc36f,true,0xfffffffff0,0xffffffffffffffff,false,true,&[0x20050017,0xfffffff0,0x000000ff,0xffffffff,0xffffffff,0x03100001,]),
(0xc36f,true,0xfffffffff0,0xffffffffffffffff,true,false,&[0x20050017,0xfffffff0,0x000000ff,0xffffffff,0xffffffff,0x01001002,]),
(0xc36f,true,0xfffffffff0,0xffffffffffffffff,true,true,&[0x20050017,0xfffffff0,0x000000ff,0xffffffff,0xffffffff,0x01001002,]),
(0xc46f,false,0x0,0x0,false,false,&[0x20050017,0x00000000,0x00000000,0x00000000,0x00000000,0x00100001,]),
(0xc46f,false,0x0,0x0,false,true,&[0x20050017,0x00000000,0x00000000,0x00000000,0x00000000,0x02100001,]),
(0xc46f,false,0x0,0x0,true,false,&[0x20050017,0x00000000,0x00000000,0x00000000,0x00000000,0x00001003,]),
(0xc46f,false,0x0,0x0,true,true,&[0x20050017,0x00000000,0x00000000,0x00000000,0x00000000,0x00001003,]),
(0xc46f,true,0x0,0x0,false,false,&[0x20050017,0x00000000,0x00000000,0x00000000,0x00000000,0x01100001,]),
(0xc46f,true,0x0,0x0,false,true,&[0x20050017,0x00000000,0x00000000,0x00000000,0x00000000,0x03100001,]),
(0xc46f,true,0x0,0x0,true,false,&[0x20050017,0x00000000,0x00000000,0x00000000,0x00000000,0x01001002,]),
(0xc46f,true,0x0,0x0,true,true,&[0x20050017,0x00000000,0x00000000,0x00000000,0x00000000,0x01001002,]),
(0xc46f,false,0x1234567890,0x12345678abcdef01,false,false,&[0x20050017,0x34567890,0x00000012,0xabcdef01,0x00000000,0x00100001,]),
(0xc46f,false,0x1234567890,0x12345678abcdef01,false,true,&[0x20050017,0x34567890,0x00000012,0xabcdef01,0x00000000,0x02100001,]),
(0xc46f,false,0x1234567890,0x12345678abcdef01,true,false,&[0x20050017,0x34567890,0x00000012,0xabcdef01,0x00000000,0x00001003,]),
(0xc46f,false,0x1234567890,0x12345678abcdef01,true,true,&[0x20050017,0x34567890,0x00000012,0xabcdef01,0x00000000,0x00001003,]),
(0xc46f,true,0x1234567890,0x12345678abcdef01,false,false,&[0x20050017,0x34567890,0x00000012,0xabcdef01,0x12345678,0x01100001,]),
(0xc46f,true,0x1234567890,0x12345678abcdef01,false,true,&[0x20050017,0x34567890,0x00000012,0xabcdef01,0x12345678,0x03100001,]),
(0xc46f,true,0x1234567890,0x12345678abcdef01,true,false,&[0x20050017,0x34567890,0x00000012,0xabcdef01,0x12345678,0x01001002,]),
(0xc46f,true,0x1234567890,0x12345678abcdef01,true,true,&[0x20050017,0x34567890,0x00000012,0xabcdef01,0x12345678,0x01001002,]),
(0xc46f,false,0xfffffffff0,0xffffffffffffffff,false,false,&[0x20050017,0xfffffff0,0x000000ff,0xffffffff,0x00000000,0x00100001,]),
(0xc46f,false,0xfffffffff0,0xffffffffffffffff,false,true,&[0x20050017,0xfffffff0,0x000000ff,0xffffffff,0x00000000,0x02100001,]),
(0xc46f,false,0xfffffffff0,0xffffffffffffffff,true,false,&[0x20050017,0xfffffff0,0x000000ff,0xffffffff,0x00000000,0x00001003,]),
(0xc46f,false,0xfffffffff0,0xffffffffffffffff,true,true,&[0x20050017,0xfffffff0,0x000000ff,0xffffffff,0x00000000,0x00001003,]),
(0xc46f,true,0xfffffffff0,0xffffffffffffffff,false,false,&[0x20050017,0xfffffff0,0x000000ff,0xffffffff,0xffffffff,0x01100001,]),
(0xc46f,true,0xfffffffff0,0xffffffffffffffff,false,true,&[0x20050017,0xfffffff0,0x000000ff,0xffffffff,0xffffffff,0x03100001,]),
(0xc46f,true,0xfffffffff0,0xffffffffffffffff,true,false,&[0x20050017,0xfffffff0,0x000000ff,0xffffffff,0xffffffff,0x01001002,]),
(0xc46f,true,0xfffffffff0,0xffffffffffffffff,true,true,&[0x20050017,0xfffffff0,0x000000ff,0xffffffff,0xffffffff,0x01001002,]),
];
#[rustfmt::skip]
const VIS_GOLDENS: &[(u32,&[u32])] = &[
(0xa06f,&[0x20010014,0x00000000,0x2002000a,0x00000000,0x28000000,]),
(0xa16f,&[0x2001001e,0x00000000,0x2002000a,0x00000000,0x28000000,]),
(0xb06f,&[0x2001001e,0x00000000,0x2002000c,0x00000000,0x28000000,]),
(0xc06f,&[0x2001001e,0x00000000,0x2004000a,0x00000000,0x00000000,0x00000000,0x28000000,]),
(0xc36f,&[0x2001001e,0x00000000,0x2004000a,0x00000000,0x00000000,0x00000000,0x28000000,]),
(0xc46f,&[0x2001001e,0x00000000,0x2004000a,0x00000000,0x00000000,0x00000000,0x28000000,]),
];

fn channels(base: u32) -> &'static [u32] {
    match base {
        0xa06f => &[0xa06f],
        0xa16f => &[0xa16f],
        0xb06f => &[0xb06f],
        0xc06f => &[0xc06f],
        0xc36f => &[0xc36f],
        0xc46f => &[0xc46f, 0xc56f, 0xc86f, 0xc96f, 0xca6f],
        _ => unreachable!(),
    }
}
#[test]
fn public_header_semaphore_goldens() {
    for &(base, wide, address, value, acquire, timestamp, expected) in SEM_GOLDENS {
        for &class in channels(base) {
            let mut words = vec![0xfeedface];
            host_semaphore(&mut words, class, wide, address, value, acquire, timestamp).unwrap();
            assert_eq!(words[0], 0xfeedface);
            assert_eq!(
                &words[1..],
                expected,
                "class={class:x} wide={wide} address={address:x} value={value:x} acquire={acquire} timestamp={timestamp}"
            );
        }
    }
}
#[test]
fn public_header_visibility_goldens() {
    for &(base, expected) in VIS_GOLDENS {
        for &class in channels(base) {
            let mut words = Vec::new();
            host_visibility(&mut words, class).unwrap();
            assert_eq!(words, expected, "class={class:x}");
        }
    }
}
#[test]
fn public_header_l2_sysmem_invalidate_goldens() {
    const KEPLER: &[u32] = &[0x2002_000a, 0, 0x7000_0000, 0x2002_000a, 0, 0x6800_0000];
    const MAXWELL: &[u32] = &[0x2002_000c, 0, 0x7000_0000, 0x2002_000c, 0, 0x6800_0000];
    const PASCAL_PLUS: &[u32] = &[
        0x2004_000a,
        0,
        0,
        0,
        0x7000_0000,
        0x2004_000a,
        0,
        0,
        0,
        0x6800_0000,
    ];
    let cases: &[(u32, &[u32])] = &[
        (0xa06f, KEPLER),
        (0xa16f, KEPLER),
        (0xb06f, MAXWELL),
        (0xc06f, PASCAL_PLUS),
        (0xc36f, PASCAL_PLUS),
        (0xc46f, PASCAL_PLUS),
        (0xc56f, PASCAL_PLUS),
        (0xc76f, PASCAL_PLUS),
        (0xc86f, PASCAL_PLUS),
        (0xc96f, PASCAL_PLUS),
        (0xca6f, PASCAL_PLUS),
    ];
    for &(class, expected) in cases {
        let mut words = vec![0xfeedface];
        host_l2_sysmem_invalidate(&mut words, class).unwrap();
        assert_eq!(words[0], 0xfeedface);
        assert_eq!(&words[1..], expected, "class={class:x}");
    }
}
#[test]
fn prefix_places_l2_invalidate_after_waits_and_omits_when_disabled() {
    let waits = [SemaphoreOp::AcquireTimeline(0x1000, 7)];
    let mut empty = Vec::new();
    prefix_methods(&mut empty, 0xc96f, true, &[], false).unwrap();
    assert!(empty.is_empty());

    let mut inv_only = Vec::new();
    prefix_methods(&mut inv_only, 0xc96f, true, &[], true).unwrap();
    let mut expected_inv = Vec::new();
    host_l2_sysmem_invalidate(&mut expected_inv, 0xc96f).unwrap();
    assert_eq!(inv_only, expected_inv);

    let mut waits_only = Vec::new();
    prefix_methods(&mut waits_only, 0xc96f, true, &waits, false).unwrap();
    let mut expected_wait = Vec::new();
    host_semaphore(&mut expected_wait, 0xc96f, true, 0x1000, 7, true, false).unwrap();
    assert_eq!(waits_only, expected_wait);

    let mut combined = Vec::new();
    prefix_methods(&mut combined, 0xc96f, true, &waits, true).unwrap();
    expected_wait.extend_from_slice(&expected_inv);
    assert_eq!(combined, expected_wait);
}
#[test]
fn invalid_host_contracts_leave_packets_unchanged() {
    for class in [
        0xa06f, 0xa16f, 0xb06f, 0xc06f, 0xc36f, 0xc46f, 0xc56f, 0xc86f, 0xc96f, 0xca6f,
    ] {
        for address in [1, 8, 15, 0xffffffffff, 1 << 40, u64::MAX] {
            let mut words = vec![0xfeedface];
            assert!(host_semaphore(&mut words, class, false, address, 0, false, false).is_err());
            assert_eq!(words, [0xfeedface]);
        }
    }
    for class in [0xa06f, 0xa16f, 0xb06f, 0xc06f] {
        let mut words = vec![0xfeedface];
        assert!(host_semaphore(&mut words, class, true, 0, 0, false, false).is_err());
        assert_eq!(words, [0xfeedface]);
    }
    for class in [0, 0x906f, 0xffff] {
        let mut words = vec![0xfeedface];
        assert!(host_semaphore(&mut words, class, false, 0, 0, false, false).is_err());
        assert!(host_visibility(&mut words, class).is_err());
        assert!(host_l2_sysmem_invalidate(&mut words, class).is_err());
        assert_eq!(words, [0xfeedface]);
    }
}

// NVOS32/NVOS46 constants from public OGKM 615 headers (`nvos.h`, `cl50a0.h`).
const C_VIRTUAL_ALLOC: u32 = 0x80100;
const C_FIXED_ALLOC: u32 = 0x10;
const C_PAGE_ATTR: u32 = 0x800000;
const C_NO_ZBC: u32 = 0x1;
const C_VIRTUAL_CLASS: u32 = 0x50a0;
const C_BASE_MAP: u32 = 0x110;
const C_VIRTUAL_MAP: u32 = 0x8;
const C_FIXED_MAP: u32 = 0x8000;
const C_KIND_OVERRIDE: u32 = 0x80000;

#[test]
fn public_header_typed_va_and_direct_kind_contracts() {
    for (version, typed_kind) in [
        ("535.309.01", true),
        ("545.29.06", true),
        ("550.54.14", true),
        ("580.65.06", false),
        ("615.71.09", false),
    ] {
        let compat = crate::compat::Compat::for_version(version).unwrap();
        for kind in [None, Some(0), Some(1), Some(0x7b), Some(255)] {
            for address in [None, Some(0), Some(0x12345000), Some((1u64 << 40) - 8192)] {
                let plan = super::mapping_plan(&compat, 4096, 8192, 16384, address, kind).unwrap();
                let fixed = address.is_some();
                let typed = typed_kind && kind.is_some();
                assert_eq!(
                    plan.flags,
                    C_BASE_MAP
                        | if fixed { C_FIXED_MAP } else { 0 }
                        | if typed {
                            C_VIRTUAL_MAP
                        } else if kind.is_some() {
                            C_KIND_OVERRIDE
                        } else {
                            0
                        },
                    "{version}"
                );
                assert_eq!(plan.wire_kind, if typed { 0 } else { kind.unwrap_or(0) });
                assert_eq!(plan.typed.is_some(), typed);
                if let Some(params) = plan.typed {
                    assert_eq!(
                        params.flags,
                        C_VIRTUAL_ALLOC | if fixed { C_FIXED_ALLOC } else { 0 }
                    );
                    assert_eq!(params.attr, C_PAGE_ATTR);
                    assert_eq!(params.attr2, C_NO_ZBC);
                    assert_eq!(params.format, kind.unwrap());
                    assert_eq!(params.size, 8192);
                    assert_eq!(params.alignment, 4096);
                    assert_eq!(params.offset, address.unwrap_or(0));
                    assert_eq!(params.limit, 8191);
                }
            }
        }
    }
    assert_eq!(super::TYPED_VA_CLASS, C_VIRTUAL_CLASS);
}

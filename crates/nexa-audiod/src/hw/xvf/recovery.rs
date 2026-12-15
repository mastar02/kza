//! XVF3800 physical mute interlock for firmware and USB resets.
//! These are read-only pin snapshots, never GPIO writes.

use std::time::{Duration, Instant};

use super::ControlSetup;
use crate::traits::AudioError;

const DEBOUNCE: Duration = Duration::from_millis(25);
const MAX_AGE: Duration = Duration::from_millis(125);

pub(super) fn unmuted(mut read: impl FnMut(ControlSetup, &mut [u8]) -> Option<usize>) -> bool {
    // One status byte precedes each binary array. X1D09 (GPI[0]) is
    // active low while pressed. X0D30 (GPO[1]) is high when muted.
    let mut gpi = [0xff; 4];
    let mut gpo = [0xff; 6];
    read(ControlSetup::read(36, 0), &mut gpi) == Some(gpi.len())
        && gpi[0] == 0
        && gpi[1..].iter().all(|&pin| pin <= 1)
        && gpi[1] == 1
        && read(ControlSetup::read(20, 0), &mut gpo) == Some(gpo.len())
        && gpo[0] == 0
        && gpo[1..].iter().all(|&pin| pin <= 1)
        && gpo[2] == 0
}

/// Call synchronously on the same open device as the action. Do not
/// cache a successful observation, retry a bad one or yield to another
/// worker between the final pin/epoch check and the device operation.
pub(super) fn guarded(
    mut read: impl FnMut(ControlSetup, &mut [u8]) -> Option<usize>,
    permit: impl Fn() -> bool,
    action: impl FnOnce() -> Result<(), AudioError>,
) -> Result<bool, AudioError> {
    let started = Instant::now();
    if !permit() || !unmuted(&mut read) {
        return Ok(false);
    }
    std::thread::sleep(DEBOUNCE);
    if !permit() || !unmuted(read) || !permit() || started.elapsed() > MAX_AGE {
        return Ok(false);
    }
    action()?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn valid(setup: ControlSetup, data: &mut [u8]) -> Option<usize> {
        assert_eq!(
            (setup.request_type, setup.request, setup.value),
            (0xc0, 0, 0x80)
        );
        match setup.index {
            36 => data.copy_from_slice(&[0, 1, 0, 1]),
            20 => data.copy_from_slice(&[0, 1, 0, 1, 1, 0]),
            _ => panic!("unexpected GPIO request"),
        }
        Some(data.len())
    }

    #[test]
    fn require_complete_binary_pin_arrays_with_success_status() {
        assert!(unmuted(valid));
        for resource in [20, 36] {
            for invalid in 0..6 {
                assert!(!unmuted(|setup, data| {
                    let size = valid(setup, data);
                    if setup.index == resource {
                        match invalid {
                            0 => return None,
                            1 => return Some(data.len() - 1),
                            2 => data[0] = 68,
                            3 => data[0] = 64,
                            4 => data[data.len() - 1] = 2,
                            _ if resource == 20 => data[2] = 1,
                            _ => data[1] = 0,
                        }
                    }
                    size
                }));
            }
        }
    }

    #[test]
    fn do_not_act_on_a_new_press_mute_lost_connection_or_seal_during_confirmation() {
        for fault in 0..=6 {
            let calls = Cell::new(0);
            let actions = Cell::new(0);
            let result = guarded(
                |setup, data| {
                    calls.set(calls.get() + 1);
                    let size = valid(setup, data);
                    match (fault, calls.get()) {
                        (0, 3) => data[1] = 0,
                        (1, 4) => data[2] = 1,
                        (2, 4) => return None,
                        (3, 4) => std::thread::sleep(MAX_AGE),
                        _ => (),
                    }
                    size
                },
                || fault != 4 && !(fault == 5 && calls.get() == 4),
                || {
                    assert_eq!(calls.get(), 4);
                    actions.set(actions.get() + 1);
                    Ok(())
                },
            );
            assert!(matches!(result, Ok(done) if done == (fault == 6)));
            assert_eq!(actions.get(), usize::from(fault == 6));
        }
    }
}

//! ReSpeaker XVF3800 host-control frames and Linux USB transport.

use nexa_config::XvfTuning;

#[cfg(any(test, all(target_os = "linux", feature = "hardware")))]
mod recovery;

/// Keep preflight failures separate from ambiguous results once an
/// operation has started. Only use with an identity lookup or open.
#[cfg(any(test, all(target_os = "linux", feature = "hardware")))]
pub(crate) fn with_recovery_target<T>(
    target: Result<T, crate::traits::AudioError>,
    operation: impl FnOnce(T) -> Result<bool, crate::traits::AudioError>,
) -> Result<bool, crate::traits::AudioError> {
    let Ok(target) = target else {
        // No firmware command or USB reset could have been sent. Retrying
        // with backoff must not consume an hourly slot or start a fallback.
        return Ok(false);
    };
    operation(target)
}

pub const INTERFACE: u8 = 3;
const REQUEST: u8 = 0;
const WRITE_VENDOR: u8 = 0x40;
const READ_VENDOR: u8 = 0xc0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ControlSetup {
    pub request_type: u8,
    pub request: u8,
    pub value: u16,
    pub index: u16,
}

impl ControlSetup {
    #[must_use]
    pub fn write(resource: u8, command: u8) -> Self {
        Self {
            request_type: WRITE_VENDOR,
            request: REQUEST,
            value: u16::from(command),
            index: u16::from(resource),
        }
    }

    #[must_use]
    pub fn read(resource: u8, command: u8) -> Self {
        Self {
            request_type: READ_VENDOR,
            request: REQUEST,
            value: 0x80 | u16::from(command),
            index: u16::from(resource),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ControlWrite<const N: usize> {
    pub setup: ControlSetup,
    pub payload: [u8; N],
}

pub fn tuning_frames(tuning: &XvfTuning) -> [ControlWrite<4>; 4] {
    [
        (11, tuning.pp_agc_max_gain.to_le_bytes()),
        (32, i32::from(tuning.pp_attns_mode).to_le_bytes()),
        (34, tuning.pp_attns_slope.to_le_bytes()),
        (22, tuning.pp_min_nn.to_le_bytes()),
    ]
    .map(|(command, payload)| ControlWrite {
        setup: ControlSetup::write(17, command),
        payload,
    })
}

pub fn reboot_frame() -> ControlWrite<1> {
    ControlWrite {
        setup: ControlSetup::write(48, 7),
        payload: [1],
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DspTelemetry {
    pub spenergy: [f32; 4],
    pub azimuth_rad: [f32; 4],
    pub auto_beam_rad: Option<f32>,
}

#[must_use]
pub fn spenergy_read_setup() -> ControlSetup {
    ControlSetup::read(33, 80)
}

#[must_use]
pub fn azimuth_read_setup() -> ControlSetup {
    ControlSetup::read(33, 75)
}

/// Parse 4 little-endian IEEE-754 floats from a 16-byte XVF3800 control response.
#[must_use]
pub fn parse_f32x4(raw: &[u8]) -> Option<[f32; 4]> {
    if raw.len() < 16 {
        return None;
    }
    let mut out = [0.0_f32; 4];
    for (idx, slot) in out.iter_mut().enumerate() {
        let bytes: [u8; 4] = raw[idx * 4..(idx + 1) * 4].try_into().ok()?;
        let value = f32::from_le_bytes(bytes);
        if !value.is_finite() {
            return None;
        }
        *slot = value;
    }
    Some(out)
}

/// Extract auto-select beam azimuth (index 3, radians) from `AEC_AZIMUTH_VALUES`.
#[must_use]
pub fn parse_auto_beam_f32(raw: &[u8]) -> Option<f32> {
    parse_f32x4(raw).map(|beams| beams[3])
}

#[cfg(all(target_os = "linux", feature = "hardware"))]
mod native {
    use std::time::Duration;

    use rusb::DeviceHandle;

    use super::{
        ControlSetup, INTERFACE, azimuth_read_setup, parse_auto_beam_f32, reboot_frame, recovery,
        tuning_frames,
    };
    use crate::hw::sysfs::parse_usb_port;
    use crate::traits::{AudioError, DspProbe, RecoveryPermit, XvfTransport};

    const XVF_VID: u16 = 0x2886;
    const XVF_PID: u16 = 0x001a;
    const TIMEOUT: Duration = Duration::from_millis(250);
    const SERVICER_COMMAND_RETRY: u8 = 64;
    const SERVICER_COMMAND_BUSY: u8 = 68;
    const WRITE_SETTLE_DELAY: Duration = Duration::from_millis(5);
    const INIT_READ_RETRIES: usize = 25;
    const INIT_READ_RETRY_DELAY: Duration = Duration::from_millis(10);
    const TELEMETRY_READ_RETRIES: usize = 6;
    const TELEMETRY_READ_RETRY_DELAY: Duration = Duration::from_millis(5);

    #[derive(Debug, Clone)]
    pub struct XvfUsb {
        port: String,
    }

    impl XvfUsb {
        pub fn new(port: String) -> Self {
            Self { port }
        }

        fn open(&self) -> Result<DeviceHandle<rusb::GlobalContext>, AudioError> {
            let (bus, ports) = parse_usb_port(&self.port).ok_or(AudioError::Rejected)?;
            for device in rusb::devices().map_err(usb_error)?.iter() {
                if device.bus_number() != bus
                    || !device.port_numbers().is_ok_and(|chain| chain == ports)
                {
                    continue;
                }
                let descriptor = device.device_descriptor().map_err(usb_error)?;
                if descriptor.vendor_id() == XVF_VID && descriptor.product_id() == XVF_PID {
                    let handle = device.open().map_err(usb_error)?;
                    handle.claim_interface(INTERFACE).map_err(usb_error)?;
                    return Ok(handle);
                }
            }
            Err(AudioError::Unavailable)
        }

        fn read_for_recovery(
            handle: &DeviceHandle<rusb::GlobalContext>,
            setup: ControlSetup,
            data: &mut [u8],
        ) -> Result<usize, recovery::ReadFailure> {
            handle
                .read_control(
                    setup.request_type,
                    setup.request,
                    setup.value,
                    setup.index,
                    data,
                    TIMEOUT,
                )
                .map_err(|error| match error {
                    rusb::Error::Io => recovery::ReadFailure::Io,
                    _ => recovery::ReadFailure::Other,
                })
        }

        /// Called only after the capture worker joined. The same verified USB handle
        /// serves the final probe and the device reset. Never reset the parent hub.
        pub(crate) fn reset_if_stalled(&self, permit: RecoveryPermit) -> Result<bool, AudioError> {
            super::with_recovery_target(self.open(), |handle| {
                recovery::reset_if_stalled(
                    |setup, data| Self::read_for_recovery(&handle, setup, data),
                    permit,
                    || handle.reset().map_err(usb_error),
                )
            })
        }

        pub(crate) fn apply(&self, tuning: &nexa_config::XvfTuning) -> Result<(), AudioError> {
            if !(1.0..=1000.0).contains(&tuning.pp_agc_max_gain)
                || tuning.pp_attns_mode > 1
                || !(0.0..=5.0).contains(&tuning.pp_attns_slope)
                || !(0.0..=1.0).contains(&tuning.pp_min_nn)
            {
                return Err(AudioError::Rejected);
            }
            let handle = self.open()?;
            for frame in tuning_frames(tuning) {
                write(&handle, frame.setup, &frame.payload)?;
                std::thread::sleep(WRITE_SETTLE_DELAY);
            }
            let readback = read_with_retry(
                &handle,
                ControlSetup::read(17, 11),
                4,
                INIT_READ_RETRIES,
                INIT_READ_RETRY_DELAY,
                true,
            )?;
            let actual = f32::from_le_bytes(
                readback
                    .as_slice()
                    .try_into()
                    .map_err(|_| AudioError::Rejected)?,
            );
            if !actual.is_finite() || (actual - tuning.pp_agc_max_gain).abs() > 0.05 {
                return Err(AudioError::Adapter(format!(
                    "XVF3800 PP_AGCMAXGAIN readback mismatch: expected {}, got {actual}",
                    tuning.pp_agc_max_gain
                )));
            }
            Ok(())
        }

        pub(crate) fn read_azimuth_blocking(&self) -> Option<f32> {
            let handle = self.open().ok()?;
            let az_raw = read_with_retry(
                &handle,
                azimuth_read_setup(),
                16,
                TELEMETRY_READ_RETRIES,
                TELEMETRY_READ_RETRY_DELAY,
                false,
            )
            .ok()?;
            parse_auto_beam_f32(&az_raw)
        }

        /// Deliberately reboot only the device at this port. The next capture start
        /// resolves the re-enumerated device and reapplies room tuning.
        pub(crate) fn reboot(&self, permit: RecoveryPermit) -> Result<bool, AudioError> {
            super::with_recovery_target(self.open(), |handle| {
                let frame = reboot_frame();
                recovery::guarded(
                    |setup, data| Self::read_for_recovery(&handle, setup, data).ok(),
                    permit,
                    || write(&handle, frame.setup, &frame.payload),
                )
            })
        }
    }

    #[tonic::async_trait]
    impl DspProbe for XvfUsb {
        async fn unmuted_for_recovery(&self) -> bool {
            let device = self.clone();
            tokio::task::spawn_blocking(move || {
                device.open().is_ok_and(|handle| {
                    recovery::unmuted(|setup, data| {
                        Self::read_for_recovery(&handle, setup, data).ok()
                    })
                })
            })
            .await
            .unwrap_or(false)
        }

        async fn control_stalled(&self) -> bool {
            let device = self.clone();
            tokio::task::spawn_blocking(move || {
                device.open().map(|handle| {
                    recovery::stalled(|setup, data| Self::read_for_recovery(&handle, setup, data))
                })
            })
            .await
            .map_err(|error| AudioError::Adapter(error.to_string()))
            .and_then(std::convert::identity)
            .unwrap_or_else(|error| {
                tracing::warn!(%error, "could not verify XVF control failure; skipping reset");
                false
            })
        }

        async fn read_azimuth(&self) -> Option<f32> {
            let device = self.clone();
            tokio::task::spawn_blocking(move || device.read_azimuth_blocking())
                .await
                .ok()
                .flatten()
        }
    }

    impl XvfTransport for XvfUsb {
        async fn exchange(
            &mut self,
            resource: u8,
            command: u8,
            request: &[u8],
            response: &mut [u8],
        ) -> Result<usize, AudioError> {
            // The generic exchange must never send a reboot or a flash command.
            if !request.is_empty() && (resource != 17 || ![11, 22, 32, 34].contains(&command)) {
                return Err(AudioError::Rejected);
            }
            if command >= 0x80 {
                return Err(AudioError::Rejected);
            }
            let device = self.clone();
            let request = request.to_vec();
            let size = response.len();
            let data = tokio::task::spawn_blocking(move || {
                let handle = device.open()?;
                if !request.is_empty() {
                    write(&handle, ControlSetup::write(resource, command), &request)?;
                }
                if size == 0 {
                    return Ok(Vec::new());
                }
                read_with_retry(
                    &handle,
                    ControlSetup::read(resource, command),
                    size,
                    INIT_READ_RETRIES,
                    INIT_READ_RETRY_DELAY,
                    true,
                )
            })
            .await
            .map_err(|_| AudioError::Unavailable)??;
            response.copy_from_slice(&data);
            Ok(data.len())
        }
    }

    fn read_with_retry(
        handle: &DeviceHandle<rusb::GlobalContext>,
        setup: ControlSetup,
        size: usize,
        max_retries: usize,
        retry_delay: Duration,
        warn_on_retry_exhausted: bool,
    ) -> Result<Vec<u8>, AudioError> {
        let mut data = vec![0; size + 1];
        for attempt in 0..max_retries {
            let length = handle
                .read_control(
                    setup.request_type,
                    setup.request,
                    setup.value,
                    setup.index,
                    &mut data,
                    TIMEOUT,
                )
                .map_err(usb_error)?;
            if length == data.len() && data[0] == 0 {
                return Ok(data.split_off(1));
            }
            if length >= 1 && matches!(data[0], SERVICER_COMMAND_RETRY | SERVICER_COMMAND_BUSY) {
                if attempt + 1 < max_retries {
                    std::thread::sleep(retry_delay);
                    continue;
                }
                if warn_on_retry_exhausted {
                    tracing::warn!(
                        resource = setup.index,
                        command = setup.value & 0x7f,
                        attempts = max_retries,
                        status = data[0],
                        "XVF3800 control read exhausted SERVICER_COMMAND_RETRY"
                    );
                } else {
                    tracing::debug!(
                        resource = setup.index,
                        command = setup.value & 0x7f,
                        attempts = max_retries,
                        status = data[0],
                        "XVF3800 control read exhausted SERVICER_COMMAND_RETRY"
                    );
                }
                return Err(AudioError::Unavailable);
            }
            tracing::warn!(
                resource = setup.index,
                command = setup.value & 0x7f,
                length,
                expected = data.len(),
                status = data.first().copied().unwrap_or(0xff),
                "XVF3800 control read rejected"
            );
            return Err(AudioError::Rejected);
        }
        Err(AudioError::Unavailable)
    }

    fn write(
        handle: &DeviceHandle<rusb::GlobalContext>,
        setup: ControlSetup,
        data: &[u8],
    ) -> Result<(), AudioError> {
        let count = handle
            .write_control(
                setup.request_type,
                setup.request,
                setup.value,
                setup.index,
                data,
                TIMEOUT,
            )
            .map_err(usb_error)?;
        if count != data.len() {
            return Err(AudioError::Rejected);
        }
        Ok(())
    }

    fn usb_error(error: rusb::Error) -> AudioError {
        AudioError::Adapter(error.to_string())
    }
}

#[cfg(all(target_os = "linux", feature = "hardware"))]
pub use native::XvfUsb;

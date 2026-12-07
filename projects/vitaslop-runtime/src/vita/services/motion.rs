//! SceMotion: fused pose and raw sensor state.

use super::*;

/// Size of SceMotionState (vitasdk asserts 0xF8).
const MOTION_STATE_SIZE: usize = 0xF8;

/// int sceMotionGetState(SceMotionState *motionState)
/// A device at rest, flat: zero acceleration/velocity, identity orientation
/// (quaternion and both matrices), timestamps from the virtual clock. The whole
/// struct is written so a title reading any field sees a defined, neutral pose
/// rather than stack garbage steering its camera.
#[hostcall]
pub(in crate::vita) fn motion_get_state(ctx: &mut GuestCtx, st: &mut VitaState, state: Ptr) -> i32 {
    if !state.is_null() {
        let now = st.guest_mono_us();
        let mut buf = [0u8; MOTION_STATE_SIZE];
        buf[0..4].copy_from_slice(&(now as u32).to_le_bytes()); // timestamp
        let one = 1.0f32.to_le_bytes();
        buf[52..56].copy_from_slice(&one); // deviceQuat.w (x,y,z stay 0)
        for d in 0..4 {
            // rotationMatrix @56 and nedMatrix @120: identity diagonals.
            let i = 56 + d * 20;
            buf[i..i + 4].copy_from_slice(&one);
            let j = 120 + d * 20;
            buf[j..j + 4].copy_from_slice(&one);
        }
        buf[200..208].copy_from_slice(&now.to_le_bytes()); // hostTimestamp
        ctx.write_bytes(state.addr(), &buf);
    }
    0
}

/// Size of `SceMotionSensorState` (vitasdk asserts 0x40).
const MOTION_SENSOR_STATE_SIZE: usize = 0x40;

/// int sceMotionGetSensorState(SceMotionSensorState *sensorState, int numRecords)
///
/// The RAW sensors, as opposed to the fused pose [`motion_get_state`] reports. A title
/// asks for `numRecords` of history at once and walks the array, so every record is
/// written - a short fill would leave the tail as whatever the buffer held.
///
/// **The accelerometer reads 1 g, not zero.** A device at rest still measures the
/// reaction to gravity; zero is FREE FALL, which is not a resting state and which a title
/// that normalizes the vector divides by. The magnitude is therefore established. The AXIS
/// is taken from the one statement in `psp2/motion.h` that fixes the frame - `SceMotionDeviceLocation`
/// says +z is perpendicular through the screen "as if the device were laying on a flat
/// surface, oled/lcd side facing upwards" - so a device lying face-up reads +1 on z. The
/// gyro reads zero, which needs no convention: nothing is rotating.
#[hostcall]
pub(in crate::vita) fn motion_get_sensor_state(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    state: Ptr,
    num_records: i32,
) -> i32 {
    if state.is_null() || num_records <= 0 {
        // Nothing asked for is nothing to write, and that is a success on hardware too.
        0
    } else {
        write_sensor_records(ctx, st, state.addr(), num_records as usize)
    }
}

/// The body of [`motion_get_sensor_state`], split out so it can use early returns.
fn write_sensor_records(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    state: u32,
    num_records: usize,
) -> i32 {
    let now = st.guest_mono_us();
    let mut buf = vec![0u8; MOTION_SENSOR_STATE_SIZE * num_records];
    for i in 0..num_records {
        let b = i * MOTION_SENSOR_STATE_SIZE;
        // accelerometer.z = 1.0 g (x, y and the whole gyro stay 0).
        buf[b + 8..b + 12].copy_from_slice(&1.0f32.to_le_bytes());
        buf[b + 36..b + 40].copy_from_slice(&(now as u32).to_le_bytes()); // timestamp
        buf[b + 40..b + 44].copy_from_slice(&(i as u32).to_le_bytes()); // counter
        buf[b + 48..b + 56].copy_from_slice(&now.to_le_bytes()); // hostTimestamp
    }
    ctx.write_bytes(state, &buf);
    0
}

/// What SceMotion keeps between calls - the guest's own settings, each held so its getter
/// answers with what the setter was given. Owned here; `VitaState` holds one.
pub(crate) struct MotionState {
    /// Whether `sceMotionMagnetometerOn` has been called and not turned off again. The
    /// guest's own state, read back by `sceMotionGetMagnetometerState`.
    magnetometer: bool,
    /// `sceMotionSetDeadband` / `sceMotionSetTiltCorrection`: the two tuning bits, held
    /// for the same reason the magnetometer bit is - each has a getter, and a title told
    /// its setting did not take has been told two different things. Both change nothing
    /// about what `sceMotionGetState` reports, since the modelled device is at rest.
    /// The device powers up with both enabled.
    deadband: bool,
    tilt_correction: bool,
    /// `sceMotionSetAngleThreshold`'s float, as bits; held for its getter.
    angle_threshold: u32,
}

impl Default for MotionState {
    fn default() -> Self {
        MotionState {
            magnetometer: false,
            deadband: true,
            tilt_correction: true,
            angle_threshold: 0,
        }
    }
}

/// int sceMotionMagnetometerOn(void) / int sceMotionMagnetometerOff(void)
///
/// Really flips the sampling bit, because [`motion_get_magnetometer_state`] reads it back
/// and a title that turns the magnetometer on and then finds it off has been told two
/// different things. `on` selects which way.
pub(in crate::vita) fn motion_magnetometer_set(ctx: &mut GuestCtx, st: &mut VitaState, on: bool) {
    st.motion.magnetometer = on;
    ctx.ret(0);
}

/// int sceMotionSetAngleThreshold(float angle) / float sceMotionGetAngleThreshold(void)
/// Held as bits; the modelled device never moves, so the threshold changes nothing
/// it reports, but the getter answers with what was set.
pub(in crate::vita) fn motion_set_angle_threshold(ctx: &mut GuestCtx, st: &mut VitaState) {
    st.motion.angle_threshold = ctx.arg(0);
    ctx.ret(0);
}

pub(in crate::vita) fn motion_get_angle_threshold(ctx: &mut GuestCtx, st: &mut VitaState) {
    // A float return travels in r0 on this ABI (softfp), which `ret` writes.
    ctx.ret(st.motion.angle_threshold);
}

/// int sceMotionGetMagnetometerState(void)
/// 1 if magnetometer sampling is enabled, 0 if not - read off the bit the two calls above
/// set. This is the guest's own state, so it is exact.
#[hostcall]
pub(in crate::vita) fn motion_get_magnetometer_state(_ctx: &mut GuestCtx, st: &mut VitaState) -> i32 {
    i32::from(st.motion.magnetometer)
}

/// int sceMotionSetDeadband(int setValue) / int sceMotionSetTiltCorrection(int setValue)
///
/// The two motion tuning bits. Neither changes what [`motion_get_state`] reports - the
/// modelled device is perfectly still and perfectly level, so there is no jitter to
/// filter and no tilt to correct - but each is HELD, because each has a getter below.
/// `tilt` selects which bit.
pub(in crate::vita) fn motion_set_tuning(ctx: &mut GuestCtx, st: &mut VitaState, tilt: bool) {
    let on = ctx.arg(0) != 0;
    if tilt {
        st.motion.tilt_correction = on;
    } else {
        st.motion.deadband = on;
    }
    ctx.ret(0);
}

/// int sceMotionGetDeadband(void) / int sceMotionGetTiltCorrection(void)
/// 1 if the bit is enabled, 0 if not. Both power up enabled, which is what the device
/// documents, so a title that only ever reads them sees the device's own defaults.
pub(in crate::vita) fn motion_get_tuning(ctx: &mut GuestCtx, st: &mut VitaState, tilt: bool) {
    let on = if tilt {
        st.motion.tilt_correction
    } else {
        st.motion.deadband
    };
    ctx.ret(u32::from(on));
}

/// int sceMotionRotateYaw(float radians)
///
/// Rotates the fused orientation's yaw reference. Ours is the identity at rest and the
/// device never moves, so the rotated frame is still a constant one - there is nothing
/// to accumulate into. Accepted (the API returns 0 unconditionally) rather than refused,
/// for the same reason [`motion_reset`] is.
#[hostcall]
pub(in crate::vita) fn motion_rotate_yaw(_ctx: &mut GuestCtx, _st: &mut VitaState, _radians: f32) -> i32 {
    0
}

/// int sceMotionReset(void)
///
/// Re-references the fused orientation to the device's current pose. Ours is already the
/// identity at rest ([`motion_get_state`]), so re-referencing it to the current pose
/// leaves it the identity - this genuinely has nothing to do, rather than having work
/// skipped.
#[hostcall]
pub(in crate::vita) fn motion_reset(_ctx: &mut GuestCtx, _st: &mut VitaState) -> i32 {
    0
}

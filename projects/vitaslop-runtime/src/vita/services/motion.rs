//! SceMotion: fused pose and raw sensor state from the host world.

use super::*;
use crate::world::MotionFrame;

const MOTION_STATE_SIZE: usize = 0xF8;
const MOTION_SENSOR_STATE_SIZE: usize = 0x40;
const MAX_SENSOR_RECORDS: i32 = 64;
const NOT_SAMPLING: i32 = 0x8036_0206u32 as i32;
const NULL_PARAMETER: i32 = 0x8036_0209u32 as i32;
const OUT_OF_BOUNDS: i32 = 0x8036_0205u32 as i32;
const ANGLE_OUT_OF_RANGE: i32 = 0x8036_020au32 as i32;

fn put_f32(buf: &mut [u8], off: usize, v: f32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn put_vec3(buf: &mut [u8], off: usize, v: [f32; 3]) {
    for i in 0..3 {
        put_f32(buf, off + i * 4, v[i]);
    }
}

fn quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    let (ax, ay, az, aw) = (a[0], a[1], a[2], a[3]);
    let (bx, by, bz, bw) = (b[0], b[1], b[2], b[3]);
    [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]
}

fn quat_conj(q: [f32; 4]) -> [f32; 4] {
    [-q[0], -q[1], -q[2], q[3]]
}

fn quat_norm(q: [f32; 4]) -> [f32; 4] {
    let scale = q.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    if scale <= 0.0001 || !scale.is_finite() {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let q = q.map(|x| x / scale);
    let n = q.iter().map(|x| x * x).sum::<f32>().sqrt();
    q.map(|x| x / n)
}

fn rotation_matrix(q: [f32; 4]) -> [f32; 16] {
    let (x, y, z, w) = (q[0], q[1], q[2], q[3]);
    [
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y + z * w),
        2.0 * (x * z - y * w),
        0.0,
        2.0 * (x * y - z * w),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z + x * w),
        0.0,
        2.0 * (x * z + y * w),
        2.0 * (y * z - x * w),
        1.0 - 2.0 * (x * x + y * y),
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
    ]
}

// Acceleration is the gravity vector, so basic orientation is its opposite.
fn basic_orientation(accel: [f32; 3], threshold_deg: f32) -> [f32; 3] {
    let mag = accel.iter().map(|x| x * x).sum::<f32>().sqrt();
    if mag < 0.1 {
        return [0.0; 3];
    }
    let limit = threshold_deg.clamp(0.0, 45.0).to_radians().cos();
    let unit = accel.map(|v| v / mag);
    let axis = (0..3).max_by(|&a, &b| unit[a].abs().total_cmp(&unit[b].abs())).unwrap();
    let mut out = [0.0; 3];
    if unit[axis].abs() >= limit {
        out[axis] = -unit[axis].signum();
    }
    out
}

#[derive(Clone, Copy)]
struct SensorRecord {
    frame: MotionFrame,
    timestamp_us: u64,
    counter: u32,
}

impl MotionState {
    fn presented(&self, mut frame: MotionFrame) -> MotionFrame {
        if self.deadband {
            frame.angular_velocity = frame
                .angular_velocity
                .map(|v| if v.abs() < 0.005 { 0.0 } else { v });
        }
        frame
    }

    fn current(&mut self, world: &mut dyn crate::world::World, now_us: u64) -> MotionFrame {
        if !self.sampling {
            return self.last;
        }
        let frame = self.presented(world.poll_motion().sanitized());
        self.last = frame;
        if self.history.back().map(|r| r.frame) != Some(frame) {
            self.counter = self.counter.wrapping_add(1);
            self.history.push_back(SensorRecord {
                frame,
                timestamp_us: now_us,
                counter: self.counter,
            });
            while self.history.len() > MAX_SENSOR_RECORDS as usize {
                self.history.pop_front();
            }
        }
        frame
    }

    fn oriented(&self, frame: MotionFrame) -> [f32; 4] {
        let yaw = [0.0, 0.0, (self.yaw * 0.5).sin(), (self.yaw * 0.5).cos()];
        quat_norm(quat_mul(
            yaw,
            quat_mul(quat_conj(self.origin), frame.quaternion),
        ))
    }
}

/// int sceMotionGetState(SceMotionState *motionState)
#[hostcall]
pub(in crate::vita) fn motion_get_state(ctx: &mut GuestCtx, st: &mut VitaState, state: Ptr) -> i32 {
    if !st.motion.sampling {
        ctx.ret(NOT_SAMPLING as u32); return;
    }
    if state.is_null() {
        ctx.ret(NULL_PARAMETER as u32); return;
    }
    let now = st.guest_mono_us();
    let frame = st.motion.current(&mut *st.world, now);
    let q = st.motion.oriented(frame);
    let matrix = rotation_matrix(q);
    let mut buf = [0u8; MOTION_STATE_SIZE];
    buf[0..4].copy_from_slice(&(now as u32).to_le_bytes());
    put_vec3(&mut buf, 4, frame.acceleration);
    put_vec3(&mut buf, 16, frame.angular_velocity);
    for i in 0..4 {
        put_f32(&mut buf, 40 + i * 4, q[i]);
    }
    for (i, v) in matrix.iter().enumerate() {
        put_f32(&mut buf, 56 + i * 4, *v);
    }
    if st.motion.magnetometer {
        for (i, v) in matrix.iter().enumerate() {
            put_f32(&mut buf, 120 + i * 4, *v);
        }
        buf[244] = 0;
    } else {
        for d in 0..4 {
            put_f32(&mut buf, 120 + d * 20, 1.0);
        }
        buf[244] = 1;
    }
    let threshold = f32::from_bits(st.motion.angle_threshold);
    put_vec3(&mut buf, 188, basic_orientation(frame.acceleration, threshold));
    buf[200..208].copy_from_slice(&now.to_le_bytes());
    ctx.write_bytes(state.addr(), &buf);
    0
}

/// int sceMotionGetSensorState(SceMotionSensorState *sensorState, int numRecords)
#[hostcall]
pub(in crate::vita) fn motion_get_sensor_state(ctx: &mut GuestCtx, st: &mut VitaState, state: Ptr, num_records: i32) -> i32 {
    if !st.motion.sampling {
        ctx.ret(NOT_SAMPLING as u32); return;
    }
    if num_records <= 0 || num_records >= MAX_SENSOR_RECORDS {
        ctx.ret(OUT_OF_BOUNDS as u32); return;
    }
    if state.is_null() {
        ctx.ret(NULL_PARAMETER as u32); return;
    }
    let now = st.guest_mono_us();
    let frame = st.motion.current(&mut *st.world, now);
    let n = num_records as usize;
    let fallback = SensorRecord {
        frame,
        timestamp_us: now,
        counter: st.motion.counter,
    };
    let hist: Vec<SensorRecord> = st.motion.history.iter().copied().collect();
    let mut buf = vec![0u8; MOTION_SENSOR_STATE_SIZE * n];
    for i in 0..n {
        let record = if hist.is_empty() {
            fallback
        } else {
            hist[hist.len().saturating_sub(n - i).min(hist.len() - 1)]
        };
        let b = i * MOTION_SENSOR_STATE_SIZE;
        put_vec3(&mut buf, b, record.frame.acceleration);
        put_vec3(&mut buf, b + 12, record.frame.angular_velocity);
        buf[b + 36..b + 40].copy_from_slice(&(record.timestamp_us as u32).to_le_bytes());
        buf[b + 40..b + 44].copy_from_slice(&record.counter.to_le_bytes());
        buf[b + 48..b + 56].copy_from_slice(&record.timestamp_us.to_le_bytes());
    }
    ctx.write_bytes(state.addr(), &buf);
    0
}

pub(crate) struct MotionState {
    magnetometer: bool,
    deadband: bool,
    tilt_correction: bool,
    angle_threshold: u32,
    gyro_bias: bool,
    sampling: bool,
    origin: [f32; 4],
    yaw: f32,
    last: MotionFrame,
    history: std::collections::VecDeque<SensorRecord>,
    counter: u32,
}

impl Default for MotionState {
    fn default() -> Self {
        Self {
            magnetometer: false,
            deadband: true,
            tilt_correction: true,
            angle_threshold: 20.0f32.to_bits(),
            gyro_bias: true,
            sampling: false,
            origin: [0.0, 0.0, 0.0, 1.0],
            yaw: 0.0,
            last: MotionFrame::default(),
            history: std::collections::VecDeque::new(),
            counter: 0,
        }
    }
}

pub(in crate::vita) fn motion_sampling_set(ctx: &mut GuestCtx, st: &mut VitaState, on: bool) {
    if on && st.motion.sampling {
        ctx.ret(0x8036_0207);
        return;
    }
    if !on && !st.motion.sampling {
        ctx.ret(NOT_SAMPLING as u32);
        return;
    }
    st.motion.sampling = on;
    st.motion.history.clear();
    if on {
        let now = st.guest_mono_us();
        let frame = st.motion.current(&mut *st.world, now);
        st.motion.origin = frame.quaternion;
        st.motion.yaw = 0.0;
    }
    ctx.ret(0);
}

#[hostcall]
pub(in crate::vita) fn motion_get_basic_orientation(ctx: &mut GuestCtx, st: &mut VitaState, out: Ptr) -> i32 {
    if !st.motion.sampling {
        ctx.ret(NOT_SAMPLING as u32); return;
    }
    if out.is_null() {
        ctx.ret(NULL_PARAMETER as u32); return;
    }
    let now = st.guest_mono_us();
    let frame = st.motion.current(&mut *st.world, now);
    let v = basic_orientation(
        frame.acceleration,
        f32::from_bits(st.motion.angle_threshold),
    );
    let mut buf = [0u8; 12];
    put_vec3(&mut buf, 0, v);
    ctx.write_bytes(out.addr(), &buf);
    0
}

#[hostcall]
pub(in crate::vita) fn motion_get_device_location(ctx: &mut GuestCtx, _st: &mut VitaState, out: Ptr) -> i32 {
    if out.is_null() {
        ctx.ret(NULL_PARAMETER as u32); return;
    }
    let mut buf = [0u8; 0x30];
    put_vec3(&mut buf, 0, [13.0, 19.0, -8.0]);
    put_vec3(&mut buf, 12, [13.0, 19.0, -8.0]);
    ctx.write_bytes(out.addr(), &buf);
    0
}

pub(in crate::vita) fn motion_set_gyro_bias(ctx: &mut GuestCtx, st: &mut VitaState) {
    st.motion.gyro_bias = ctx.arg(0) != 0;
    ctx.ret(0);
}

pub(in crate::vita) fn motion_get_gyro_bias(ctx: &mut GuestCtx, st: &mut VitaState) {
    ctx.ret(u32::from(st.motion.gyro_bias));
}

pub(in crate::vita) fn motion_magnetometer_set(ctx: &mut GuestCtx, st: &mut VitaState, on: bool) {
    st.motion.magnetometer = on;
    ctx.ret(0);
}

#[hostcall]
pub(in crate::vita) fn motion_set_angle_threshold(ctx: &mut GuestCtx, st: &mut VitaState, angle: f32) -> i32 {
    if !angle.is_finite() || angle > 45.0 {
        ctx.ret(ANGLE_OUT_OF_RANGE as u32); return;
    }
    st.motion.angle_threshold = angle.max(0.0).to_bits();
    0
}

#[hostcall]
pub(in crate::vita) fn motion_get_angle_threshold(_ctx: &mut GuestCtx, st: &mut VitaState) -> f32 {
    f32::from_bits(st.motion.angle_threshold)
}

#[hostcall]
pub(in crate::vita) fn motion_get_magnetometer_state(_ctx: &mut GuestCtx, st: &mut VitaState) -> i32 {
    i32::from(st.motion.magnetometer)
}

pub(in crate::vita) fn motion_set_tuning(ctx: &mut GuestCtx, st: &mut VitaState, tilt: bool) {
    let on = ctx.arg(0) != 0;
    if tilt {
        st.motion.tilt_correction = on;
    } else {
        st.motion.deadband = on;
    }
    ctx.ret(0);
}

pub(in crate::vita) fn motion_get_tuning(ctx: &mut GuestCtx, st: &mut VitaState, tilt: bool) {
    ctx.ret(u32::from(if tilt {
        st.motion.tilt_correction
    } else {
        st.motion.deadband
    }));
}

#[hostcall]
pub(in crate::vita) fn motion_rotate_yaw(_ctx: &mut GuestCtx, st: &mut VitaState, radians: f32) -> i32 {
    if radians.is_finite() {
        st.motion.yaw = (st.motion.yaw + radians).rem_euclid(std::f32::consts::TAU);
        if st.motion.yaw > std::f32::consts::PI {
            st.motion.yaw -= std::f32::consts::TAU;
        }
    }
    0
}

#[hostcall]
pub(in crate::vita) fn motion_reset(_ctx: &mut GuestCtx, st: &mut VitaState) -> i32 {
    let frame = if st.motion.sampling {
        let now = st.guest_mono_us();
        st.motion.current(&mut *st.world, now)
    } else {
        st.world.poll_motion().sanitized()
    };
    st.motion.origin = frame.quaternion;
    st.motion.yaw = 0.0;
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_orientation_faces_up() {
        assert_eq!(basic_orientation([0.0, 0.0, -1.0], 20.0), [0.0, 0.0, 1.0]);
        assert_eq!(basic_orientation([0.0, 0.1, -0.99], 20.0), [0.0, 0.0, 1.0]);
    }

    #[test]
    fn identity_matrix() {
        assert_eq!(rotation_matrix([0.0, 0.0, 0.0, 1.0])[0], 1.0);
    }
}

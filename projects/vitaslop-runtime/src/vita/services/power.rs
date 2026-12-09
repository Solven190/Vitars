//! ScePower: clock and power state.

use super::*;

/// What ScePower keeps between calls, owned here; `VitaState` holds one.
pub(crate) struct PowerState {
    /// ScePower's four clocks in MHz (ARM, bus, GPU, GPU crossbar), as the guest last
    /// set them; the device's defaults until it does. Held so a getter answers with
    /// what the setter was given.
    clocks: [u32; 4],
    /// `scePowerSetUsingWireless`, read back by `scePowerGetUsingWireless`.
    using_wireless: bool,
}

impl Default for PowerState {
    fn default() -> Self {
        PowerState {
            clocks: [333, 166, 111, 166],
            using_wireless: false,
        }
    }
}

/// int scePowerSet{Arm,Bus,Gpu,GpuXbar}ClockFrequency(int mhz)
/// Held in `PowerState::clocks[which]` so the matching getter reads it back. Nothing here
/// runs faster or slower for it: this engine's clock is the emulated device's, and the
/// guest's request is recorded, not obeyed.
pub(in crate::vita) fn power_set_clock(ctx: &mut GuestCtx, st: &mut VitaState, which: usize) {
    st.power.clocks[which] = ctx.arg(0);
    ctx.ret(0);
}

/// int scePowerGet{Arm,Bus,Gpu,GpuXbar}ClockFrequency(void)
pub(in crate::vita) fn power_get_clock(ctx: &mut GuestCtx, st: &mut VitaState, which: usize) {
    ctx.ret(st.power.clocks[which]);
}

const SCE_POWER_ERROR_NO_BATTERY: u32 = 0x802B_0100;
const SCE_POWER_ERROR_DETECTING: u32 = 0x802B_0101;

/// Battery/power query from the host world: 0 online, 1 exists,
/// 2 charging, 3 low, 4 suspend-required, 5 percent.
pub(in crate::vita) fn power_query(ctx: &mut GuestCtx, st: &mut VitaState, kind: u32) {
    ctx.ret(power_answer(st.world.poll_power(), kind));
}
fn power_answer(p: crate::world::HostPower, kind: u32) -> u32 {
    let percent = match (p.present, p.percent) {
        (false, _) => Err(SCE_POWER_ERROR_NO_BATTERY),
        (true, None) => Err(SCE_POWER_ERROR_DETECTING),
        (true, Some(value)) => Ok(value.min(100)),
    };
    match kind {
        0 => u32::from(p.online),
        1 => u32::from(p.present),
        2 => u32::from(p.present && p.charging),
        3 => match percent {
            Ok(value) => u32::from(value <= 15 && !p.charging),
            Err(SCE_POWER_ERROR_NO_BATTERY) => 0,
            Err(error) => error,
        },
        4 => match percent {
            Ok(value) => u32::from(value <= 5 && !p.charging),
            Err(SCE_POWER_ERROR_NO_BATTERY) => 0,
            Err(error) => error,
        },
        _ => match percent {
            Ok(value) => u32::from(value),
            Err(error) => error,
        },
    }
}

/// int scePowerSetUsingWireless(SceBool enabled) / scePowerGetUsingWireless(void): the title's
/// own setting, held and read back.
pub(in crate::vita) fn power_using_wireless(ctx: &mut GuestCtx, st: &mut VitaState, set: bool) {
    if set {
        st.power.using_wireless = ctx.arg(0) != 0;
        ctx.ret(0);
    } else {
        ctx.ret(u32::from(st.power.using_wireless));
    }
}

#[cfg(test)]
mod power_answer_tests {
    use super::*;
    use crate::world::HostPower;

    fn power(percent: Option<u8>, charging: bool, online: bool, present: bool) -> HostPower {
        HostPower {
            percent,
            charging,
            online,
            present,
            temp_c: None,
            voltage_mv: None,
            remain_mah: None,
            full_mah: None,
        }
    }

    #[test]
    fn unknown_power_is_not_full_or_online() {
        let unknown = power(None, false, false, false);
        assert_eq!(power_answer(unknown, 0), 0);
        assert_eq!(power_answer(unknown, 1), 0);
        assert_eq!(power_answer(unknown, 5), SCE_POWER_ERROR_NO_BATTERY);
        let detecting = power(None, false, true, true);
        assert_eq!(power_answer(detecting, 3), SCE_POWER_ERROR_DETECTING);
        assert_eq!(power_answer(detecting, 5), SCE_POWER_ERROR_DETECTING);
    }

    #[test]
    fn reported_power_is_answered_as_reported() {
        let low = power(Some(4), false, false, true);
        assert_eq!(power_answer(low, 3), 1);
        assert_eq!(power_answer(low, 4), 1);
        assert_eq!(power_answer(low, 5), 4);
        let charging = power(Some(4), true, true, true);
        assert_eq!(power_answer(charging, 2), 1);
        assert_eq!(power_answer(charging, 4), 0);
    }
}

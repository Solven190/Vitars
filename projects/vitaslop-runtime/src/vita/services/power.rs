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

/// The battery this engine presents: the console is on its AC adapter with a full battery -
/// so power is online, a battery exists, it is not charging (it is full), it is not low, it is
/// at 100%, and nothing asks the title to suspend. One state, so the calls cannot contradict
/// each other. `answer` is what the dispatch arm asks for.
pub(in crate::vita) fn power_state(ctx: &mut GuestCtx, answer: u32) {
    ctx.ret(answer);
}

/// SceBool `scePowerIsPowerOnline` / `IsBatteryExist`: yes.
pub(in crate::vita) const POWER_YES: u32 = 1;

/// SceBool `scePowerIsBatteryCharging` / `IsLowBattery` / `IsSuspendRequired`: no.
pub(in crate::vita) const POWER_NO: u32 = 0;

/// int `scePowerGetBatteryLifePercent`: full.
pub(in crate::vita) const POWER_FULL_PERCENT: u32 = 100;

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

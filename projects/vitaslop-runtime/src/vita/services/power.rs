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


/// Battery/power query from the host world: 0 online, 1 exists,
/// 2 charging, 3 low, 4 suspend-required, 5 percent.
pub(in crate::vita) fn power_query(ctx: &mut GuestCtx, st: &mut VitaState, kind: u32) {
    let p = st.world.poll_power();
    let percent = p.percent.unwrap_or(100).min(100);
    ctx.ret(match kind {
        0 => u32::from(p.online),
        1 => u32::from(p.present),
        2 => u32::from(p.charging),
        3 => u32::from(p.present && percent <= 15 && !p.charging),
        4 => u32::from(p.present && percent <= 5 && !p.charging),
        _ => u32::from(percent),
    });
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

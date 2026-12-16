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
/// 2 charging, 3 low, 4 suspend-required, 5 percent, 6 temperature
/// (degrees Celsius times 100), 7 voltage (mV), 8 remaining capacity
/// (mAh), 9 full capacity (mAh). The four detail readings answer from
/// the same host battery the percent does, with the same refusals: no
/// battery, or a battery whose reading the host has not reported.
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
        5 => match percent {
            Ok(value) => u32::from(value),
            Err(error) => error,
        },
        _ => {
            let detail = match kind {
                6 => p.temp_c.map(|c| (c * 100.0).round() as i32 as u32),
                7 => p.voltage_mv,
                8 => p.remain_mah,
                _ => p.full_mah,
            };
            match (p.present, detail) {
                (false, _) => SCE_POWER_ERROR_NO_BATTERY,
                (true, None) => SCE_POWER_ERROR_DETECTING,
                (true, Some(value)) => value,
            }
        }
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

/// int scePowerRequestDisplayOn(void): always 0, as published. The
/// modelled display is the lit built-in panel, so the request is
/// already satisfied and nothing changes.
pub(in crate::vita) fn power_request_display_on(ctx: &mut GuestCtx, _st: &mut VitaState) {
    ctx.ret(0);
}

/// int scePowerRequestDisplayOff(void): always 0, as published. The
/// modelled panel is the host-owned built-in display and stays lit,
/// so the request changes nothing here.
pub(in crate::vita) fn power_request_display_off(ctx: &mut GuestCtx, _st: &mut VitaState) {
    ctx.ret(0);
}

/// int scePowerRequestColdReset(void): always 0, as published. The
/// modelled device is host-owned and is not reset, so the request
/// changes nothing here.
pub(in crate::vita) fn power_request_cold_reset(ctx: &mut GuestCtx, _st: &mut VitaState) {
    ctx.ret(0);
}

/// int scePowerRequestStandby(void): always 0, as published. The
/// modelled device is host-owned and is not put in standby, so the
/// request changes nothing here.
pub(in crate::vita) fn power_request_standby(ctx: &mut GuestCtx, _st: &mut VitaState) {
    ctx.ret(0);
}

/// int scePowerRequestSuspend(void): always 0, as published. The
/// modelled device is host-owned and is not suspended, so the
/// request changes nothing here.
pub(in crate::vita) fn power_request_suspend(ctx: &mut GuestCtx, _st: &mut VitaState) {
    ctx.ret(0);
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

    #[test]
    fn battery_detail_getters_report_the_host_battery() {
        // scePowerGetBattery{Temp,Volt,RemainCapacity,FullCapacity},
        // dispatched by raw NID: the host world already carries all four
        // readings, so each getter answers in its published unit.
        struct Battery(std::sync::Arc<std::sync::Mutex<HostPower>>);
        impl crate::world::World for Battery {
            fn monotonic_us(&mut self) -> u64 {
                0
            }
            fn wall_us(&mut self) -> u64 {
                0
            }
            fn poll_ctrl(&mut self, _port: u32) -> crate::world::CtrlFrame {
                crate::world::CtrlFrame::default()
            }
            fn fill_random(&mut self, _buf: &mut [u8]) {}
            fn poll_power(&mut self) -> HostPower {
                *self.0.lock().unwrap()
            }
        }
        let shared = std::sync::Arc::new(std::sync::Mutex::new(HostPower {
            percent: Some(73),
            charging: false,
            online: false,
            present: true,
            temp_c: Some(31.5),
            voltage_mv: Some(4123),
            remain_mah: Some(1800),
            full_mah: Some(2210),
        }));
        let mut st = VitaState::new(0, 0x1000, Box::new(Battery(shared.clone())));
        let mut mem = vec![0u8; 0x1000];
        let mut run = |mem: &mut [u8], nid: u32| {
            let mut regs = [0u32; 16];
            regs[13] = 0xF00;
            let mut vfp = [0u32; crate::host_calls::VFP_ARG_COUNT];
            let mut slice = crate::host_calls::SliceMemory(mem);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut slice, 0);
            let outcome = super::super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(outcome, crate::SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            ctx.regs[0]
        };
        // Temp is degrees Celsius times 100, volt is mV, capacities mAh.
        assert_eq!(run(&mut mem, 0x28E1_2023), 3150);
        assert_eq!(run(&mut mem, 0x483C_E86B), 4123);
        assert_eq!(run(&mut mem, 0x94F5_A53F), 1800);
        assert_eq!(run(&mut mem, 0xFD18_A0FF), 2210);
        // No battery: the same refusal the percent getter gives.
        shared.lock().unwrap().present = false;
        for nid in [0x28E1_2023, 0x483C_E86B, 0x94F5_A53F, 0xFD18_A0FF] {
            assert_eq!(run(&mut mem, nid), SCE_POWER_ERROR_NO_BATTERY);
        }
        // Present but unreported: detecting, as an unreported percent is.
        *shared.lock().unwrap() = power(Some(73), false, false, true);
        for nid in [0x28E1_2023, 0x483C_E86B, 0x94F5_A53F, 0xFD18_A0FF] {
            assert_eq!(run(&mut mem, nid), SCE_POWER_ERROR_DETECTING);
        }
    }
    #[test]
    fn request_display_on_answers_zero_on_the_lit_panel() {
        // scePowerRequestDisplayOn, dispatched by raw NID: the published
        // header declares it always answers 0, and the modelled display
        // is the lit built-in panel, so the request is already satisfied.
        // It takes no argument and writes nothing.
        let mut st = VitaState::new(
            0,
            0x400,
            Box::new(crate::world::DeterministicWorld::default()),
        );
        let mut mem = vec![0xEEu8; 0x400];
        let mut run = |mem: &mut [u8]| {
            let mut regs = [0u32; 16];
            regs[0] = 0xDEAD_BEEF;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; crate::host_calls::VFP_ARG_COUNT];
            let mut slice = crate::host_calls::SliceMemory(mem);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut slice, 0);
            let outcome = super::super::super::dispatch(0, 0x3EA7_5C88, &mut ctx, &mut st);
            assert!(
                matches!(outcome, crate::SvcOutcome::Continue),
                "scePowerRequestDisplayOn must dispatch, not stop the run"
            );
            ctx.regs[0] as i32
        };
        assert_eq!(run(&mut mem), 0);
        assert_eq!(run(&mut mem), 0);
        assert!(mem.iter().all(|&x| x == 0xEE));
    }

    #[test]
    fn request_display_off_answers_zero_and_changes_nothing() {
        // scePowerRequestDisplayOff, dispatched by raw NID: the published
        // header declares it always answers 0. The modelled panel is the
        // host-owned built-in display and stays lit, so nothing changes.
        // It takes no argument and writes nothing.
        let mut st = VitaState::new(
            0,
            0x400,
            Box::new(crate::world::DeterministicWorld::default()),
        );
        let mut mem = vec![0xEEu8; 0x400];
        let mut run = |mem: &mut [u8]| {
            let mut regs = [0u32; 16];
            regs[0] = 0xDEAD_BEEF;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; crate::host_calls::VFP_ARG_COUNT];
            let mut slice = crate::host_calls::SliceMemory(mem);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut slice, 0);
            let outcome = super::super::super::dispatch(0, 0x160E_B506, &mut ctx, &mut st);
            assert!(
                matches!(outcome, crate::SvcOutcome::Continue),
                "scePowerRequestDisplayOff must dispatch, not stop the run"
            );
            ctx.regs[0] as i32
        };
        assert_eq!(run(&mut mem), 0);
        assert_eq!(run(&mut mem), 0);
        assert!(mem.iter().all(|&x| x == 0xEE));
    }

    #[test]
    fn request_cold_reset_answers_zero_and_changes_nothing() {
        // scePowerRequestColdReset, dispatched by raw NID: the published
        // header declares it always answers 0. The modelled device is
        // host-owned and is not reset, so nothing changes. It takes no
        // argument and writes nothing.
        let mut st = VitaState::new(
            0,
            0x400,
            Box::new(crate::world::DeterministicWorld::default()),
        );
        let mut mem = vec![0xEEu8; 0x400];
        let mut run = |mem: &mut [u8]| {
            let mut regs = [0u32; 16];
            regs[0] = 0xDEAD_BEEF;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; crate::host_calls::VFP_ARG_COUNT];
            let mut slice = crate::host_calls::SliceMemory(mem);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut slice, 0);
            let outcome = super::super::super::dispatch(0, 0x0442_D852, &mut ctx, &mut st);
            assert!(
                matches!(outcome, crate::SvcOutcome::Continue),
                "scePowerRequestColdReset must dispatch, not stop the run"
            );
            ctx.regs[0] as i32
        };
        assert_eq!(run(&mut mem), 0);
        assert_eq!(run(&mut mem), 0);
        assert!(mem.iter().all(|&x| x == 0xEE));
    }

    #[test]
    fn request_standby_answers_zero_and_changes_nothing() {
        // scePowerRequestStandby, dispatched by raw NID: the published
        // header declares it always answers 0. The modelled device is
        // host-owned and is not put in standby, so nothing changes. It
        // takes no argument and writes nothing.
        let mut st = VitaState::new(
            0,
            0x400,
            Box::new(crate::world::DeterministicWorld::default()),
        );
        let mut mem = vec![0xEEu8; 0x400];
        let mut run = |mem: &mut [u8]| {
            let mut regs = [0u32; 16];
            regs[0] = 0xDEAD_BEEF;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; crate::host_calls::VFP_ARG_COUNT];
            let mut slice = crate::host_calls::SliceMemory(mem);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut slice, 0);
            let outcome = super::super::super::dispatch(0, 0x2B7C_7CF4, &mut ctx, &mut st);
            assert!(
                matches!(outcome, crate::SvcOutcome::Continue),
                "scePowerRequestStandby must dispatch, not stop the run"
            );
            ctx.regs[0] as i32
        };
        assert_eq!(run(&mut mem), 0);
        assert_eq!(run(&mut mem), 0);
        assert!(mem.iter().all(|&x| x == 0xEE));
    }

    #[test]
    fn request_suspend_answers_zero_and_changes_nothing() {
        // scePowerRequestSuspend, dispatched by raw NID: the published
        // header declares it always answers 0. The modelled device is
        // host-owned and is not suspended, so nothing changes. It
        // takes no argument and writes nothing.
        let mut st = VitaState::new(
            0,
            0x400,
            Box::new(crate::world::DeterministicWorld::default()),
        );
        let mut mem = vec![0xEEu8; 0x400];
        let mut run = |mem: &mut [u8]| {
            let mut regs = [0u32; 16];
            regs[0] = 0xDEAD_BEEF;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; crate::host_calls::VFP_ARG_COUNT];
            let mut slice = crate::host_calls::SliceMemory(mem);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut slice, 0);
            let outcome = super::super::super::dispatch(0, 0xAC32_C9CC, &mut ctx, &mut st);
            assert!(
                matches!(outcome, crate::SvcOutcome::Continue),
                "scePowerRequestSuspend must dispatch, not stop the run"
            );
            ctx.regs[0] as i32
        };
        assert_eq!(run(&mut mem), 0);
        assert_eq!(run(&mut mem), 0);
        assert!(mem.iter().all(|&x| x == 0xEE));
    }
}

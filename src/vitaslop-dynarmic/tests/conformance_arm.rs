//! Dynarmic against the existing 91-case ARM conformance corpus
//! (qemu goldens). Only built with `dynarmic-link`; default builds
//! stay CMake-free. Goldens capture core regs/NZCV/output only, so
//! this does not prove VFP/NEON ext_regs or FPSCR conformance.
#![cfg(feature = "dynarmic-link")]

use vitaslop_conformance_harness::{BASE, CaseRun, Engine, MEM_BYTES, linux_svc, run_all};
use vitaslop_dynarmic::backend::{DEFAULT_CODE_CACHE, DynarmicBackend, Monitor};
use vitaslop_dynarmic::{CpuBackend, CpuState, Exit, GuestMemory, HintKind, MemFault};
use vitaslop_runtime::{Flags, SliceMemory, SvcOutcome};

struct Mem {
    bytes: Vec<u8>,
    code_len: usize,
    thumb: bool,
}

impl Mem {
    fn slice(&self, addr: u32, len: usize) -> Result<&[u8], MemFault> {
        let off = addr.checked_sub(BASE).ok_or(MemFault)? as usize;
        self.bytes.get(off..off + len).ok_or(MemFault)
    }
    fn slice_mut(&mut self, addr: u32, len: usize) -> Result<&mut [u8], MemFault> {
        let off = addr.checked_sub(BASE).ok_or(MemFault)? as usize;
        self.bytes.get_mut(off..off + len).ok_or(MemFault)
    }
}

macro_rules! impl_mem {
    () => {
        fn read8(&mut self, a: u32) -> Result<u8, MemFault> {
            Ok(self.slice(a, 1)?[0])
        }
        fn read16(&mut self, a: u32) -> Result<u16, MemFault> {
            Ok(u16::from_le_bytes(self.slice(a, 2)?.try_into().unwrap()))
        }
        fn read32(&mut self, a: u32) -> Result<u32, MemFault> {
            Ok(u32::from_le_bytes(self.slice(a, 4)?.try_into().unwrap()))
        }
        fn read64(&mut self, a: u32) -> Result<u64, MemFault> {
            Ok(u64::from_le_bytes(self.slice(a, 8)?.try_into().unwrap()))
        }
        fn write8(&mut self, a: u32, v: u8) -> Result<(), MemFault> {
            self.slice_mut(a, 1)?[0] = v;
            Ok(())
        }
        fn write16(&mut self, a: u32, v: u16) -> Result<(), MemFault> {
            self.slice_mut(a, 2)?.copy_from_slice(&v.to_le_bytes());
            Ok(())
        }
        fn write32(&mut self, a: u32, v: u32) -> Result<(), MemFault> {
            self.slice_mut(a, 4)?.copy_from_slice(&v.to_le_bytes());
            Ok(())
        }
        fn write64(&mut self, a: u32, v: u64) -> Result<(), MemFault> {
            self.slice_mut(a, 8)?.copy_from_slice(&v.to_le_bytes());
            Ok(())
        }
        fn read_code32(&mut self, a: u32) -> Option<u32> {
            // The corpus image is finite: fetching past its end is
            // the case exit, matching the native engine. Without
            // this, Dynarmic would execute zero-filled memory.
            let off = a.checked_sub(BASE)? as usize;
            if off >= self.code_len {
                // Synthesize a sentinel SVC at image end so the
                // case stops exactly there instead of executing
                // zero padding.
                return Some(if self.thumb { 0xDFFF_DFFF } else { 0xEF0F_FFFF });
            }
            let mut word = self.read32(a).ok()?;
            if self.thumb && off + 2 == self.code_len {
                word = (word & 0xFFFF) | (0xDFFF << 16);
            }
            Some(word)
        }
        fn write_exclusive8(&mut self, a: u32, v: u8, e: u8) -> Result<bool, MemFault> {
            if self.read8(a)? == e {
                self.write8(a, v)?;
                Ok(true)
            } else {
                Ok(false)
            }
        }
        fn write_exclusive16(&mut self, a: u32, v: u16, e: u16) -> Result<bool, MemFault> {
            if self.read16(a)? == e {
                self.write16(a, v)?;
                Ok(true)
            } else {
                Ok(false)
            }
        }
        fn write_exclusive32(&mut self, a: u32, v: u32, e: u32) -> Result<bool, MemFault> {
            if self.read32(a)? == e {
                self.write32(a, v)?;
                Ok(true)
            } else {
                Ok(false)
            }
        }
        fn write_exclusive64(&mut self, a: u32, v: u64, e: u64) -> Result<bool, MemFault> {
            if self.read64(a)? == e {
                self.write64(a, v)?;
                Ok(true)
            } else {
                Ok(false)
            }
        }
    };
}

impl GuestMemory for Mem {
    impl_mem!();
}

struct DynarmicEngine {
    backend: DynarmicBackend,
}

impl Engine for DynarmicEngine {
    fn run_case(
        &mut self,
        bin: &[u8],
        thumb: bool,
        in_regs: &[(usize, u32)],
    ) -> Result<CaseRun, String> {
        let mut mem = Mem {
            bytes: vec![0u8; MEM_BYTES as usize],
            code_len: bin.len(),
            thumb,
        };
        mem.bytes[..bin.len()].copy_from_slice(bin);
        let mut state = CpuState::default();
        state.regs[13] = BASE + MEM_BYTES;
        state.regs[15] = BASE;
        if thumb {
            state.cpsr |= 1 << 5;
        }
        for &(index, value) in in_regs {
            state.regs[index] = value;
        }
        if !self.backend.reset(state) {
            return Err("backend reset failed".into());
        }
        let mut output = Vec::new();
        // Total tick cap so a diverging case fails instead of hanging.
        for _ in 0..100 {
            match self.backend.run(&mut mem, 1_000_000) {
                Exit::Svc { imm } if imm == 0xF_FFFF || imm == 0xFF => {
                    let cpsr = self.backend.state().cpsr;
                    return Ok(CaseRun {
                        regs: self.backend.state().regs,
                        flags: Flags {
                            n: cpsr & (1 << 31) != 0,
                            z: cpsr & (1 << 30) != 0,
                            c: cpsr & (1 << 29) != 0,
                            v: cpsr & (1 << 28) != 0,
                        },
                        output,
                    });
                }
                Exit::Svc { .. } => {
                    let mut regs = self.backend.state().regs;
                    let outcome = {
                        let slice = SliceMemory(&mut mem.bytes);
                        linux_svc(&regs, &slice, BASE, &mut output)
                    };
                    regs = self.backend.state().regs;
                    match outcome {
                        SvcOutcome::Halt => {
                            let cpsr = self.backend.state().cpsr;
                            return Ok(CaseRun {
                                regs,
                                flags: Flags {
                                    n: cpsr & (1 << 31) != 0,
                                    z: cpsr & (1 << 30) != 0,
                                    c: cpsr & (1 << 29) != 0,
                                    v: cpsr & (1 << 28) != 0,
                                },
                                output,
                            });
                        }
                        _ => continue,
                    }
                }
                Exit::Quantum | Exit::CacheInvalidation | Exit::Hint(HintKind::Preload) => {
                    continue;
                }
                Exit::InstructionBarrier => {
                    self.backend.clear_cache();
                }
                Exit::NoExecute { pc } if pc == BASE + bin.len() as u32 => {
                    let cpsr = self.backend.state().cpsr;
                    return Ok(CaseRun {
                        regs: self.backend.state().regs,
                        flags: Flags {
                            n: cpsr & (1 << 31) != 0,
                            z: cpsr & (1 << 30) != 0,
                            c: cpsr & (1 << 29) != 0,
                            v: cpsr & (1 << 28) != 0,
                        },
                        output,
                    });
                }
                other => return Err(format!("unexpected exit {other:?}")),
            }
        }
        Err("tick cap exceeded".into())
    }
}

#[test]
fn dynarmic_runs_arm_corpus() {
    let cases = vitaslop_conformance_suite_arm::embedded_cases().expect("load arm corpus");
    assert_eq!(cases.len(), 91, "corpus size changed; update the gate");
    let monitor = Monitor::new(1).unwrap();
    let backend = DynarmicBackend::new(&monitor, DEFAULT_CODE_CACHE, None).unwrap();
    let mut engine = DynarmicEngine { backend };
    let mut outcomes = Vec::new();
    for case in &cases {
        outcomes.extend(run_all(&mut engine, std::slice::from_ref(case)));
    }
    let failures: Vec<_> = outcomes.iter().filter(|o| !o.pass).collect();
    for failure in &failures {
        eprintln!("FAIL {}: {:?}", failure.name, failure.detail);
    }
    assert!(
        failures.is_empty(),
        "{} of {} conformance cases failed",
        failures.len(),
        outcomes.len()
    );
}

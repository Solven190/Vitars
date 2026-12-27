//! Ownership spine, written from zero for the refounded
//! renderer (`docs/vulkan-restructure.md`, restart 2026-12-27).
//!
//! One renderer state owns everything with a lifetime longer
//! than a scene. This file owns the identities that state is
//! judged by, with no Vulkan handles, so the discipline is
//! testable without a device:
//!
//! - a [`DeviceId`] names one opened device generation. Every
//!   cache entry, pipeline and surface created under it dies
//!   with it; a handle from a previous device generation is
//!   stale and acts on nothing;
//! - a [`ChainId`] names one chain of scenes from begin to
//!   commit or abandon, and the chain's phase is a state
//!   machine, not a boolean. The proven renderer's
//!   `chain_pending` flag could say a chain was pending but
//!   not which chain, whether it was still building, or
//!   whether the caller asking was the chain that set it.
//!   Here every transition names its chain, a stale chain
//!   handle cannot commit or abandon the chain that replaced
//!   it, and an illegal transition refuses without changing
//!   state instead of corrupting the next chain.
//!
//! The device itself, the caches and recording join this spine
//! file by file; nothing outside the renderer state they form
//! owns Vulkan objects in the finished renderer.

/// One opened device generation. Opaque: issued by
/// [`Core::open_device`], powerless after that device closes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DeviceId(u64);

impl DeviceId {
    pub fn generation(self) -> u64 {
        self.0
    }
}

/// One chain of scenes. Opaque: issued by
/// [`Core::begin_chain`], powerless once that chain commits
/// or abandons.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ChainId(u64);

impl ChainId {
    pub fn sequence(self) -> u64 {
        self.0
    }
}

/// Where the current chain stands. `Idle` is the only phase
/// that accepts a new chain or a device close.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ChainPhase {
    #[default]
    Idle,
    /// Scenes are being judged and recorded into the chain.
    Building {
        chain: ChainId,
    },
    /// The chain is complete and waiting for its commit: the
    /// state the old boolean called pending, now naming which
    /// chain is pending.
    Pending {
        chain: ChainId,
    },
}

impl ChainPhase {
    pub fn chain(&self) -> Option<ChainId> {
        match self {
            ChainPhase::Idle => None,
            ChainPhase::Building { chain } | ChainPhase::Pending { chain } => Some(*chain),
        }
    }
}

/// Why a transition refused. Named so the log spells the
/// condition instead of a bare failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoreRefusal {
    /// No device is open.
    NoDevice,
    /// A device is already open; close it first.
    DeviceAlreadyOpen,
    /// The handle names a previous device generation.
    StaleDevice,
    /// A chain is already building or pending.
    ChainAlreadyOpen,
    /// The handle names a chain that is not current.
    StaleChain,
    /// The chain is current but in the wrong phase for this
    /// transition (committing while still building, marking
    /// pending twice, closing the device mid-chain).
    WrongPhase,
}

/// The ownership spine: current device generation and current
/// chain phase, with the counters a frame log reads.
#[derive(Debug, Default)]
pub struct Core {
    device: Option<DeviceId>,
    next_device_generation: u64,
    phase: ChainPhase,
    next_chain_sequence: u64,
    chains_committed: u64,
    chains_abandoned: u64,
}

impl Core {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn device(&self) -> Option<DeviceId> {
        self.device
    }

    pub fn phase(&self) -> ChainPhase {
        self.phase
    }

    pub fn chains_committed(&self) -> u64 {
        self.chains_committed
    }

    pub fn chains_abandoned(&self) -> u64 {
        self.chains_abandoned
    }

    /// Open a device generation. Refused while one is open:
    /// two generations alive at once would let caches answer
    /// for the wrong device.
    pub fn open_device(&mut self) -> Result<DeviceId, CoreRefusal> {
        if self.device.is_some() {
            return Err(CoreRefusal::DeviceAlreadyOpen);
        }
        self.next_device_generation += 1;
        let device = DeviceId(self.next_device_generation);
        self.device = Some(device);
        Ok(device)
    }

    /// Whether `device` is the open generation. Every cache
    /// and recording entry point judges its handle here first.
    pub fn is_current_device(&self, device: DeviceId) -> bool {
        self.device == Some(device)
    }

    /// Close the open device. Refused mid-chain and for a
    /// stale handle: the chain's surfaces and pipelines belong
    /// to this generation and must commit or abandon first.
    pub fn close_device(&mut self, device: DeviceId) -> Result<(), CoreRefusal> {
        match self.device {
            None => Err(CoreRefusal::NoDevice),
            Some(open) if open != device => Err(CoreRefusal::StaleDevice),
            Some(_) if self.phase != ChainPhase::Idle => Err(CoreRefusal::WrongPhase),
            Some(_) => {
                self.device = None;
                Ok(())
            }
        }
    }

    /// Begin a chain on the open device. One chain at a time:
    /// a second begin while one builds or pends refuses, so
    /// chain state can never be silently overwritten.
    pub fn begin_chain(&mut self, device: DeviceId) -> Result<ChainId, CoreRefusal> {
        match self.device {
            None => return Err(CoreRefusal::NoDevice),
            Some(open) if open != device => return Err(CoreRefusal::StaleDevice),
            Some(_) => {}
        }
        if self.phase != ChainPhase::Idle {
            return Err(CoreRefusal::ChainAlreadyOpen);
        }
        self.next_chain_sequence += 1;
        let chain = ChainId(self.next_chain_sequence);
        self.phase = ChainPhase::Building { chain };
        Ok(chain)
    }

    /// Mark the building chain complete and pending its commit.
    pub fn mark_pending(&mut self, chain: ChainId) -> Result<(), CoreRefusal> {
        match self.phase {
            ChainPhase::Building { chain: current } if current == chain => {
                self.phase = ChainPhase::Pending { chain };
                Ok(())
            }
            ChainPhase::Idle => Err(CoreRefusal::StaleChain),
            phase if phase.chain() != Some(chain) => Err(CoreRefusal::StaleChain),
            _ => Err(CoreRefusal::WrongPhase),
        }
    }

    /// Commit the pending chain: its retained surfaces
    /// register and the spine returns to idle. Committing a
    /// chain still building refuses; the caller marks it
    /// pending first, so a half-built chain cannot register.
    pub fn commit_chain(&mut self, chain: ChainId) -> Result<(), CoreRefusal> {
        match self.phase {
            ChainPhase::Pending { chain: current } if current == chain => {
                self.phase = ChainPhase::Idle;
                self.chains_committed += 1;
                Ok(())
            }
            ChainPhase::Idle => Err(CoreRefusal::StaleChain),
            phase if phase.chain() != Some(chain) => Err(CoreRefusal::StaleChain),
            _ => Err(CoreRefusal::WrongPhase),
        }
    }

    /// Abandon the current chain, building or pending: a
    /// refused or failed chain leaves nothing registered and
    /// the spine returns to idle.
    pub fn abandon_chain(&mut self, chain: ChainId) -> Result<(), CoreRefusal> {
        match self.phase {
            ChainPhase::Idle => Err(CoreRefusal::StaleChain),
            phase if phase.chain() != Some(chain) => Err(CoreRefusal::StaleChain),
            _ => {
                self.phase = ChainPhase::Idle;
                self.chains_abandoned += 1;
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_chain_walks_building_pending_committed() {
        let mut core = Core::new();
        assert_eq!(core.phase(), ChainPhase::Idle);
        let device = core.open_device().expect("open");
        let chain = core.begin_chain(device).expect("begin");
        assert_eq!(core.phase(), ChainPhase::Building { chain });
        assert_eq!(
            core.commit_chain(chain),
            Err(CoreRefusal::WrongPhase),
            "half-built chain cannot register"
        );
        core.mark_pending(chain).expect("pending");
        assert_eq!(core.phase(), ChainPhase::Pending { chain });
        assert_eq!(core.mark_pending(chain), Err(CoreRefusal::WrongPhase));
        core.commit_chain(chain).expect("commit");
        assert_eq!(core.phase(), ChainPhase::Idle);
        assert_eq!(core.chains_committed(), 1);
        assert_eq!(
            core.commit_chain(chain),
            Err(CoreRefusal::StaleChain),
            "committed handle is powerless"
        );
    }

    #[test]
    fn a_stale_chain_cannot_commit_or_abandon_its_replacement() {
        let mut core = Core::new();
        let device = core.open_device().expect("open");
        let stale = core.begin_chain(device).expect("first chain");
        core.abandon_chain(stale).expect("abandon first");
        let current = core.begin_chain(device).expect("second chain");
        core.mark_pending(current).expect("pending");

        assert_eq!(core.commit_chain(stale), Err(CoreRefusal::StaleChain));
        assert_eq!(core.abandon_chain(stale), Err(CoreRefusal::StaleChain));
        assert_eq!(core.mark_pending(stale), Err(CoreRefusal::StaleChain));
        assert_eq!(
            core.phase(),
            ChainPhase::Pending { chain: current },
            "stale handle changed nothing"
        );
        core.commit_chain(current).expect("real chain commits");
        assert_eq!(core.chains_abandoned(), 1);
        assert_eq!(core.chains_committed(), 1);
    }

    #[test]
    fn one_chain_at_a_time_and_no_close_mid_chain() {
        let mut core = Core::new();
        let device = core.open_device().expect("open");
        assert_eq!(core.open_device(), Err(CoreRefusal::DeviceAlreadyOpen));
        let chain = core.begin_chain(device).expect("begin");
        assert_eq!(core.begin_chain(device), Err(CoreRefusal::ChainAlreadyOpen));
        assert_eq!(core.close_device(device), Err(CoreRefusal::WrongPhase));
        core.abandon_chain(chain).expect("abandon");
        core.close_device(device).expect("close when idle");
        assert_eq!(core.device(), None);
        assert_eq!(core.begin_chain(device), Err(CoreRefusal::NoDevice));
    }

    #[test]
    fn a_previous_device_generation_is_stale_everywhere() {
        let mut core = Core::new();
        let first = core.open_device().expect("first device");
        core.close_device(first).expect("close first");
        let second = core.open_device().expect("second device");
        assert_ne!(first, second);
        assert!(core.is_current_device(second));
        assert!(!core.is_current_device(first));
        assert_eq!(core.begin_chain(first), Err(CoreRefusal::StaleDevice));
        assert_eq!(core.close_device(first), Err(CoreRefusal::StaleDevice));
        assert_eq!(core.device(), Some(second), "stale close changed nothing");
    }
}

//! The idle present state: the backend parked between
//! presents, taken out whole for a present so GPU work
//! never holds the bridge lock. Presents run
//! synchronously on the render thread; a deferrable
//! chain holds across the guest frame inside the
//! backend itself, not on a present worker.

/// The parked present state, in exactly one place at a
/// time: idle here, or taken out for a present.
pub(crate) struct PresentPipe<S> {
    idle: Option<S>,
}

impl<S> Default for PresentPipe<S> {
    fn default() -> Self {
        PresentPipe { idle: None }
    }
}

impl<S> PresentPipe<S> {
    pub fn new() -> Self {
        Self::default()
    }

    /// Take the idle state for a present.
    pub fn take_idle(&mut self) -> Option<S> {
        self.idle.take()
    }

    /// Park the state idle after a present.
    pub fn put_idle(&mut self, state: S) {
        self.idle = Some(state);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_idle_state_parks_and_takes_whole() {
        let mut pipe = PresentPipe::new();
        assert!(pipe.take_idle().is_none());
        pipe.put_idle(7u32);
        assert_eq!(pipe.take_idle(), Some(7));
        assert!(pipe.take_idle().is_none());
    }
}

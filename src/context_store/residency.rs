use super::{AcquireRoute, BlockKey, ResidencyTier};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io;
use std::num::NonZeroU64;
use std::sync::{Arc, Condvar, Mutex};

/// Stable prefix identity and exclusive token position.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Prefix {
    pub key: BlockKey,
    pub end: u64,
}

/// Device bindings are injected by the scheduler. These operations complete
/// within the current device fence before Active buffers are handed out.
pub trait DeviceBufferCloner {
    type Buffers;

    fn clone_on_device(&mut self, source: &Self::Buffers) -> io::Result<Self::Buffers>;

    /// Return the base allocation address for every mutable buffer, including
    /// recurrent/MTP state. Views of an allocation report its base address.
    fn allocation_addresses(&self, buffers: &Self::Buffers) -> Vec<usize>;

    /// Restore the recurrent checkpoint and set the attention row count to
    /// the anchor position. On failure these buffers are dropped.
    fn rewind_to(&mut self, buffers: &mut Self::Buffers, anchor: Prefix) -> io::Result<()>;
}

pub struct ActiveContext<B> {
    pub tip: Prefix,
    pub buffers: B,
}

impl<B> ActiveContext<B> {
    pub fn tier(&self) -> ResidencyTier {
        ResidencyTier::Active
    }

    /// Park exclusively owned Active buffers. Prefixes and anchors must belong
    /// to this lineage and remain available for the lifetime of the Warm tip.
    pub fn park(
        self,
        prefixes: impl IntoIterator<Item = Prefix>,
        anchors: impl IntoIterator<Item = Prefix>,
        consumers: NonZeroU64,
    ) -> io::Result<WarmContext<B>> {
        let tip = self.tip;
        let mut positions = HashSet::from([tip]);
        for prefix in prefixes {
            if prefix.end > tip.end {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "invalid warm prefix lineage",
                ));
            }
            positions.insert(prefix);
        }
        let mut checkpoints = BTreeMap::new();
        for anchor in anchors {
            if anchor.end > tip.end
                || checkpoints
                    .insert(anchor.end, anchor)
                    .is_some_and(|prior| prior != anchor)
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "invalid warm anchor lineage",
                ));
            }
            positions.insert(anchor);
        }
        Ok(WarmContext {
            context: Some(self),
            prefixes: positions,
            anchors: checkpoints,
            consumers: consumers.get(),
            fork_source: consumers.get() > 1,
        })
    }
}

pub struct WarmContext<B> {
    context: Option<ActiveContext<B>>,
    prefixes: HashSet<Prefix>,
    anchors: BTreeMap<u64, Prefix>,
    consumers: u64,
    fork_source: bool,
}

impl<B> WarmContext<B> {
    pub fn tier(&self) -> Option<ResidencyTier> {
        self.context.as_ref().map(|_| ResidencyTier::Warm)
    }

    pub fn is_fork_source(&self) -> bool {
        self.fork_source
    }

    /// Register another consumer before consuming the exclusively owned tip.
    /// Fork sources stay immutable until the scheduler releases them.
    pub fn reserve_fork(&mut self) -> io::Result<()> {
        if self.context.is_none() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                "warm tip already moved",
            ));
        }
        self.consumers = self
            .consumers
            .checked_add(1)
            .ok_or_else(|| io::Error::other("too many warm consumers"))?;
        self.fork_source = true;
        Ok(())
    }

    fn hit(&self, query: Prefix, source: usize) -> Option<PrefixHit> {
        let context = self.context.as_ref()?;
        if !self.prefixes.contains(&query) {
            return None;
        }
        let exact_tip = context.tip.end == query.end;
        let base = if exact_tip {
            context.tip
        } else {
            *self.anchors.range(..=query.end).next_back()?.1
        };
        let route = if self.fork_source || self.consumers > 1 {
            AcquireRoute::Copy
        } else if exact_tip {
            AcquireRoute::Move
        } else {
            AcquireRoute::Rewind
        };
        Some(PrefixHit {
            query,
            base,
            source: Some(source),
            source_tip: Some(context.tip),
            route,
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PrefixHit {
    query: Prefix,
    base: Prefix,
    source: Option<usize>,
    source_tip: Option<Prefix>,
    route: AcquireRoute,
}

impl PrefixHit {
    pub fn route(self) -> AcquireRoute {
        self.route
    }

    pub fn source_tier(self) -> ResidencyTier {
        if self.source.is_some() {
            ResidencyTier::Warm
        } else {
            ResidencyTier::Cold
        }
    }

    pub fn replay_tokens(self) -> u64 {
        self.query.end - self.base.end
    }

    pub fn source(self) -> Option<usize> {
        self.source
    }
}

/// The caller supplies matching Cold coverage when the Cold chain is
/// complete. For warm matches, prefer in-place exact hits, then mutations of
/// exclusively owned buffers, then copies, then a disk restore. Within each
/// route prefer the deepest valid recurrent checkpoint.
pub fn select_prefix<B>(
    query: Prefix,
    warm: &[WarmContext<B>],
    cold: Option<Prefix>,
) -> Option<PrefixHit> {
    warm.iter()
        .enumerate()
        .filter_map(|(i, context)| context.hit(query, i))
        .min_by_key(|hit| (route_rank(hit.route), hit.replay_tokens()))
        .or_else(|| {
            cold.filter(|base| base.end <= query.end)
                .map(|base| PrefixHit {
                    query,
                    base,
                    source: None,
                    source_tip: None,
                    route: AcquireRoute::Restore,
                })
        })
}

fn route_rank(route: AcquireRoute) -> u8 {
    match route {
        AcquireRoute::Move => 0,
        AcquireRoute::Rewind => 1,
        AcquireRoute::Copy => 2,
        AcquireRoute::Restore => 3,
    }
}

/// Activate a selected prefix. Cold restoration must allocate a fresh mutable
/// device destination per call. Share validated host pages via Singleflight.
pub fn activate<C: DeviceBufferCloner>(
    hit: PrefixHit,
    warm: &mut [WarmContext<C::Buffers>],
    device: &mut C,
    restore: impl FnOnce(Prefix) -> io::Result<C::Buffers>,
) -> io::Result<(AcquireRoute, ActiveContext<C::Buffers>)> {
    let Some(source) = hit.source else {
        return Ok((
            AcquireRoute::Restore,
            ActiveContext {
                tip: hit.base,
                buffers: restore(hit.base)?,
            },
        ));
    };
    let context = warm.get_mut(source).ok_or_else(stale_selection)?;
    let current = context.hit(hit.query, source).ok_or_else(stale_selection)?;
    if current != hit {
        return Err(stale_selection());
    }
    let mut active = match hit.route {
        AcquireRoute::Copy => {
            let parent = context.context.as_ref().unwrap();
            let buffers = device.clone_on_device(&parent.buffers)?;
            let original = device.allocation_addresses(&parent.buffers);
            let copy = device.allocation_addresses(&buffers);
            let copy_set: HashSet<_> = copy.iter().copied().collect();
            assert!(
                !original.is_empty()
                    && original.len() == copy.len()
                    && original
                        .iter()
                        .all(|&address| address != 0 && !copy_set.contains(&address))
                    && copy.iter().all(|&address| address != 0),
                "device fork must own distinct mutable allocations"
            );
            ActiveContext {
                tip: parent.tip,
                buffers,
            }
        }
        AcquireRoute::Move | AcquireRoute::Rewind => context.context.take().unwrap(),
        AcquireRoute::Restore => unreachable!(),
    };
    if active.tip.end != hit.base.end {
        device.rewind_to(&mut active.buffers, hit.base)?;
    }
    active.tip = hit.base;
    Ok((hit.route, active))
}

fn stale_selection() -> io::Error {
    io::Error::new(
        io::ErrorKind::NotFound,
        "prefix hit changed before activation",
    )
}

#[derive(Clone)]
struct ReadError {
    kind: io::ErrorKind,
    message: String,
}

type ReadResult<T> = Result<Option<Arc<T>>, ReadError>;

struct Flight<T> {
    result: Mutex<Option<ReadResult<T>>>,
    complete: Condvar,
}

/// Session-scoped for ephemeral records. Persistent callers share one
/// instance per store. Only concurrent reads are retained.
pub struct Singleflight<T> {
    flights: Mutex<HashMap<BlockKey, Arc<Flight<T>>>>,
}

impl<T> Default for Singleflight<T> {
    fn default() -> Self {
        Self {
            flights: Mutex::new(HashMap::new()),
        }
    }
}

impl<T> Singleflight<T> {
    pub fn restore(
        &self,
        key: BlockKey,
        load: impl FnOnce() -> io::Result<Option<T>>,
    ) -> io::Result<Option<Arc<T>>> {
        let (flight, leader) = {
            let mut flights = self.flights.lock().unwrap();
            match flights.entry(key) {
                std::collections::hash_map::Entry::Occupied(entry) => {
                    (Arc::clone(entry.get()), false)
                }
                std::collections::hash_map::Entry::Vacant(entry) => {
                    let flight = Arc::new(Flight {
                        result: Mutex::new(None),
                        complete: Condvar::new(),
                    });
                    entry.insert(Arc::clone(&flight));
                    (flight, true)
                }
            }
        };
        if leader {
            let mut completion = Completion {
                owner: self,
                key,
                flight: &flight,
                result: None,
            };
            completion.result =
                Some(
                    load()
                        .map(|value| value.map(Arc::new))
                        .map_err(|error| ReadError {
                            kind: error.kind(),
                            message: error.to_string(),
                        }),
                );
        }
        let result = flight
            .complete
            .wait_while(flight.result.lock().unwrap(), |result| result.is_none())
            .unwrap();
        match result.as_ref().unwrap() {
            Ok(value) => Ok(value.clone()),
            Err(error) => Err(io::Error::new(error.kind, error.message.clone())),
        }
    }
}

struct Completion<'a, T> {
    owner: &'a Singleflight<T>,
    key: BlockKey,
    flight: &'a Flight<T>,
    result: Option<ReadResult<T>>,
}

impl<T> Drop for Completion<'_, T> {
    fn drop(&mut self) {
        // Wake followers even if the caller's injected loader unwinds.
        let mut flights = self.owner.flights.lock().unwrap();
        *self.flight.result.lock().unwrap() = Some(self.result.take().unwrap_or_else(|| {
            Err(ReadError {
                kind: io::ErrorKind::Other,
                message: "context restore loader unwound".into(),
            })
        }));
        flights.remove(&self.key);
        self.flight.complete.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        sync::mpsc,
        thread,
        time::{Duration, Instant},
    };

    #[test]
    #[should_panic(expected = "device fork must own distinct mutable allocations")]
    fn fork_rejects_buffers_sharing_an_allocation() {
        struct AliasingDevice;
        impl DeviceBufferCloner for AliasingDevice {
            type Buffers = Arc<u64>;

            fn clone_on_device(&mut self, source: &Self::Buffers) -> io::Result<Self::Buffers> {
                Ok(Arc::clone(source))
            }

            fn allocation_addresses(&self, buffers: &Self::Buffers) -> Vec<usize> {
                vec![Arc::as_ptr(buffers) as usize]
            }

            fn rewind_to(&mut self, _: &mut Self::Buffers, _: Prefix) -> io::Result<()> {
                unreachable!()
            }
        }

        let tip = Prefix {
            key: BlockKey([17; 32]),
            end: 1_048_576,
        };
        let parent = ActiveContext {
            tip,
            buffers: Arc::new(11),
        };
        let mut warm = [parent.park([], [], NonZeroU64::new(2).unwrap()).unwrap()];
        let hit = select_prefix(tip, &warm, None).unwrap();
        let _ = activate(hit, &mut warm, &mut AliasingDevice, |_| unreachable!());
    }

    #[test]
    fn singleflight_shares_one_load_across_four_waiters() {
        let store = Singleflight::default();
        let key = BlockKey([33; 32]);
        thread::scope(|scope| {
            let (started, ready) = mpsc::channel();
            let (release, stop) = mpsc::channel();
            let leader = scope.spawn(|| {
                store
                    .restore(key, move || {
                        started.send(()).unwrap();
                        stop.recv().unwrap();
                        Ok(Some(123))
                    })
                    .unwrap()
                    .unwrap()
            });
            ready.recv().unwrap();
            let waiters: Vec<_> = (0..4)
                .map(|_| {
                    scope.spawn(|| {
                        store
                            .restore(key, || panic!("follower attempted a duplicate read"))
                            .unwrap()
                            .unwrap()
                    })
                })
                .collect();
            let deadline = Instant::now() + Duration::from_secs(5);
            let joined = loop {
                let references = Arc::strong_count(&store.flights.lock().unwrap()[&key]);
                if references == 6 {
                    break true;
                }
                if Instant::now() >= deadline {
                    break false;
                }
                thread::yield_now();
            };
            release.send(()).unwrap();
            assert!(joined, "followers failed to join the in-flight read");
            let result = leader.join().unwrap();
            assert!(
                waiters
                    .into_iter()
                    .all(|waiter| Arc::ptr_eq(&result, &waiter.join().unwrap()))
            );
        });
        assert_eq!(*store.restore(key, || Ok(Some(321))).unwrap().unwrap(), 321);
    }
}

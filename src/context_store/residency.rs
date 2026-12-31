use super::BlockKey;
use std::collections::HashMap;
use std::io;
use std::sync::{Arc, Condvar, Mutex};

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

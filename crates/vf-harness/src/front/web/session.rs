//! In-memory browser sessions owned by one listener.

use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use axum::http::{HeaderMap, StatusCode, header};
use sha2::{Digest, Sha256};
use tokio::sync::watch;
use tokio::time::{Instant, sleep_until};

use super::constant_time_eq;

const CAPACITY: usize = 128;
const LIFETIME: Duration = Duration::from_secs(3600);
const EMPTY_DIGEST: [u8; 32] = [0; 32];

pub(super) const COOKIE_NAME: &str = "vf_session";

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) struct SessionId {
    slot: usize,
    serial: u64,
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum Identity {
    Bearer,
    Browser(SessionId),
}

#[derive(Clone)]
pub(super) enum AuthSource {
    Bearer,
    Browser(Lease),
}

impl AuthSource {
    pub(super) fn can_sign_out(&self) -> bool {
        matches!(self, Self::Browser(_))
    }

    pub(super) fn identity(&self) -> Identity {
        match self {
            Self::Bearer => Identity::Bearer,
            Self::Browser(lease) => Identity::Browser(lease.id),
        }
    }
}

#[derive(Clone)]
pub(super) struct Lease {
    id: SessionId,
    deadline: Instant,
    closed: watch::Receiver<()>,
}

impl Lease {
    pub(super) async fn next<T>(&mut self, event: impl Future<Output = Option<T>>) -> Option<T> {
        let event = tokio::select! {
            biased;
            _ = self.closed.changed() => return None,
            _ = sleep_until(self.deadline) => return None,
            event = event => event,
        };
        if self.closed.has_changed().is_err() || Instant::now() >= self.deadline {
            return None;
        }
        event
    }
}

struct Entry {
    digest: [u8; 32],
    deadline: Instant,
    serial: u64,
    notify: watch::Sender<()>,
}

struct Table {
    entries: [Option<Entry>; CAPACITY],
    serial: u64,
}

impl Default for Table {
    fn default() -> Self {
        Self {
            entries: std::array::from_fn(|_| None),
            serial: 0,
        }
    }
}

type Result<T> = std::result::Result<T, StatusCode>;

#[derive(Clone, Default)]
pub(super) struct Sessions(Arc<Mutex<Table>>);

impl Sessions {
    fn lock(&self) -> Result<MutexGuard<'_, Table>> {
        self.0.lock().map_err(|_| StatusCode::SERVICE_UNAVAILABLE)
    }

    pub(super) fn issue(&self, headers: &HeaderMap) -> Result<String> {
        let mut table = self.lock()?;
        table.issue(cookie(headers), Instant::now(), || {
            let mut bytes = [0; 32];
            getrandom::fill(&mut bytes).ok()?;
            Some(bytes)
        })
    }

    pub(super) fn verify(&self, headers: &HeaderMap) -> Result<Option<Lease>> {
        let mut table = self.lock()?;
        Ok(table.verify(cookie(headers), Instant::now()))
    }

    pub(super) fn revoke(&self, headers: &HeaderMap) -> Result<()> {
        let mut table = self.lock()?;
        table.expire(Instant::now());
        let slot = cookie(headers)
            .and_then(|ticket| table.lookup(&digest(ticket)))
            .ok_or(StatusCode::UNAUTHORIZED)?;
        table.entries[slot] = None;
        Ok(())
    }

    pub(super) fn revoke_all(&self, actor: Identity) -> Result<()> {
        let mut table = self.lock()?;
        table.expire(Instant::now());
        if let Identity::Browser(id) = actor
            && !table.entries[id.slot]
                .as_ref()
                .is_some_and(|entry| entry.serial == id.serial)
        {
            return Err(StatusCode::UNAUTHORIZED);
        }
        table.entries.fill_with(|| None);
        Ok(())
    }
}

impl Table {
    fn expire(&mut self, now: Instant) {
        for slot in &mut self.entries {
            if slot.as_ref().is_some_and(|entry| now >= entry.deadline) {
                *slot = None;
            }
        }
    }

    fn lookup(&self, presented: &[u8; 32]) -> Option<usize> {
        let mut selected = 0;
        let mut matched = 0;
        for (slot, entry) in self.entries.iter().enumerate() {
            let expected = entry.as_ref().map_or(&EMPTY_DIGEST, |entry| &entry.digest);
            let equal = usize::from(constant_time_eq(expected, presented) & entry.is_some());
            let mask = 0usize.wrapping_sub(equal);
            selected = (selected & !mask) | (slot & mask);
            matched |= equal;
        }
        (matched != 0).then_some(selected)
    }

    fn verify(&mut self, ticket: Option<&str>, now: Instant) -> Option<Lease> {
        self.expire(now);
        let slot = self.lookup(&digest(ticket?))?;
        let entry = self.entries[slot].as_ref()?;
        Some(Lease {
            id: SessionId {
                slot,
                serial: entry.serial,
            },
            deadline: entry.deadline,
            closed: entry.notify.subscribe(),
        })
    }

    fn issue(
        &mut self,
        old_ticket: Option<&str>,
        now: Instant,
        random: impl FnOnce() -> Option<[u8; 32]>,
    ) -> Result<String> {
        self.expire(now);
        let replacement = old_ticket.and_then(|old| self.lookup(&digest(old)));
        let slot = replacement
            .or_else(|| self.entries.iter().position(Option::is_none))
            .ok_or(StatusCode::TOO_MANY_REQUESTS)?;
        let bytes = random().ok_or(StatusCode::SERVICE_UNAVAILABLE)?;
        let ticket = encode(&bytes);
        let digest = digest(&ticket);
        if self.lookup(&digest).is_some() {
            return Err(StatusCode::SERVICE_UNAVAILABLE);
        }
        let serial = self
            .serial
            .checked_add(1)
            .ok_or(StatusCode::SERVICE_UNAVAILABLE)?;
        let (notify, _) = watch::channel(());
        self.entries[slot] = Some(Entry {
            digest,
            deadline: now + LIFETIME,
            serial,
            notify,
        });
        self.serial = serial;
        Ok(ticket)
    }
}

fn cookie(headers: &HeaderMap) -> Option<&str> {
    let mut found = None;
    for header in headers.get_all(header::COOKIE).iter() {
        for pair in header.to_str().ok()?.split(';').map(str::trim_start) {
            let (name, value) = pair.split_once('=').unwrap_or((pair, ""));
            if name.trim_end() != COOKIE_NAME {
                continue;
            }
            if found.is_some()
                || name != COOKIE_NAME
                || value.len() != 64
                || !value
                    .bytes()
                    .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
            {
                return None;
            }
            found = Some(value);
        }
    }
    found
}

fn digest(ticket: &str) -> [u8; 32] {
    let mut digest = Sha256::new();
    digest.update(b"vf-harness browser ticket\0");
    digest.update(ticket.as_bytes());
    digest.finalize().into()
}

fn encode(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut ticket = String::with_capacity(64);
    for &byte in bytes {
        ticket.push(char::from(HEX[(byte >> 4) as usize]));
        ticket.push(char::from(HEX[(byte & 15) as usize]));
    }
    ticket
}

#[cfg(test)]
mod tests {
    use std::future::{pending, ready};
    use std::pin::pin;

    use super::*;

    fn random(seed: u16) -> Option<[u8; 32]> {
        let mut bytes = [0; 32];
        bytes[..2].copy_from_slice(&seed.to_le_bytes());
        Some(bytes)
    }

    fn headers(ticket: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(
            header::COOKIE,
            format!("{COOKIE_NAME}={ticket}").parse().unwrap(),
        );
        headers
    }

    #[test]
    fn lifetime_is_absolute_from_issue_and_expired_slots_are_reused() {
        let now = Instant::now();
        let mut table = Table::default();
        let tickets: Vec<_> = (0..CAPACITY as u16)
            .map(|seed| table.issue(None, now, || random(seed)).unwrap())
            .collect();
        let original = &tickets[0];
        let last_valid = now + LIFETIME - Duration::from_nanos(1);
        assert_eq!(
            table.verify(Some(original), last_valid).unwrap().deadline,
            now + LIFETIME
        );
        assert_eq!(
            table.verify(Some(original), last_valid).unwrap().deadline,
            now + LIFETIME
        );
        assert_eq!(
            table.issue(None, last_valid, || random(300)),
            Err(StatusCode::TOO_MANY_REQUESTS)
        );
        assert!(table.verify(Some(original), now + LIFETIME).is_none());
        let next = table.issue(None, now + LIFETIME, || random(300)).unwrap();
        assert!(table.verify(Some(&next), now + LIFETIME).is_some());
    }

    #[tokio::test]
    async fn replacement_is_atomic_when_full_and_random_errors_preserve_the_old_lease() {
        let now = Instant::now();
        let mut table = Table::default();
        let original = table.issue(None, now, || random(0)).unwrap();
        let mut lease = table.verify(Some(&original), now).unwrap();
        let tokens: Vec<_> = (1..CAPACITY as u16)
            .map(|seed| table.issue(None, now, || random(seed)).unwrap())
            .collect();
        let mut waiting = pin!(lease.next(pending::<Option<()>>()));
        assert!(futures_util::poll!(&mut waiting).is_pending());
        for failed in [None, random(0), random(1)] {
            assert_eq!(
                table.issue(Some(&original), now, || failed),
                Err(StatusCode::SERVICE_UNAVAILABLE)
            );
            assert!(futures_util::poll!(&mut waiting).is_pending());
            assert!(table.verify(Some(&original), now).is_some());
        }
        let replacement = table.issue(Some(&original), now, || random(300)).unwrap();
        assert_eq!(waiting.await, None);
        assert!(table.verify(Some(&original), now).is_none());
        assert!(table.verify(Some(&tokens[0]), now).is_some());
        assert!(table.verify(Some(&replacement), now).is_some());
    }

    #[test]
    fn concurrent_issuance_stays_within_capacity_and_clones_share_the_table() {
        let now = Instant::now();
        let sessions = Sessions::default();
        let successes = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..8)
                .map(|thread| {
                    let sessions = sessions.clone();
                    scope.spawn(move || {
                        (0..24)
                            .filter(|&offset| {
                                let result = sessions
                                    .lock()
                                    .unwrap()
                                    .issue(None, now, || random(thread * 24 + offset));
                                if let Err(status) = result {
                                    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
                                    false
                                } else {
                                    true
                                }
                            })
                            .count()
                    })
                })
                .collect();
            workers
                .into_iter()
                .map(|worker| worker.join().unwrap())
                .sum::<usize>()
        });
        assert_eq!(successes, CAPACITY);
        let independent = Sessions::default();
        let ticket = independent
            .lock()
            .unwrap()
            .issue(None, now, || random(300))
            .unwrap();
        assert!(sessions.verify(&headers(&ticket)).unwrap().is_none());
        assert!(
            independent
                .clone()
                .verify(&headers(&ticket))
                .unwrap()
                .is_some()
        );
    }

    #[tokio::test]
    async fn revocation_wakes_idle_receivers_and_is_preferred_to_ready_events() {
        let now = Instant::now();
        let sessions = Sessions::default();
        let issue = |seed| {
            sessions
                .lock()
                .unwrap()
                .issue(None, now, || random(seed))
                .unwrap()
        };
        let a = headers(&issue(1));
        let b = headers(&issue(2));
        let mut first = sessions.verify(&a).unwrap().unwrap();
        let mut second = sessions.verify(&b).unwrap().unwrap();
        let old_actor = Identity::Browser(first.id);

        let mut idle = pin!(first.next(pending::<Option<()>>()));
        assert!(futures_util::poll!(&mut idle).is_pending());
        sessions.revoke(&a).unwrap();
        assert_eq!(idle.await, None);
        assert_eq!(
            sessions.revoke_all(old_actor),
            Err(StatusCode::UNAUTHORIZED)
        );
        assert_eq!(second.next(ready(Some(1))).await, Some(1));

        let mut also_second = second.clone();
        let mut idle = pin!(second.next(pending::<Option<()>>()));
        assert!(futures_util::poll!(&mut idle).is_pending());
        sessions.revoke_all(Identity::Bearer).unwrap();
        assert_eq!(idle.await, None);
        assert_eq!(also_second.next(ready(Some(1))).await, None);
        assert!(sessions.verify(&b).unwrap().is_none());
    }

    #[tokio::test]
    async fn stream_ends_at_deadline_and_checks_again_after_receiving_an_event() {
        let now = Instant::now();
        let sessions = Sessions::default();
        let ticket = sessions
            .lock()
            .unwrap()
            .issue(None, now, || random(1))
            .unwrap();
        let headers = headers(&ticket);
        let mut expiring = sessions.verify(&headers).unwrap().unwrap();
        expiring.deadline = Instant::now();
        assert_eq!(expiring.next(pending::<Option<()>>()).await, None);

        let mut raced = sessions.verify(&headers).unwrap().unwrap();
        assert_eq!(
            raced
                .next(async {
                    sessions.revoke(&headers).unwrap();
                    Some(1)
                })
                .await,
            None
        );
    }
}

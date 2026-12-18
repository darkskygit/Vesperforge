use vf_web::state::ClientIntent;

/// Sink that executes intents produced by `VfWebApp` without mutating private app state.
pub trait IntentSink {
    fn execute(&mut self, intents: Vec<ClientIntent>);
}

/// Discards intents during offline rendering and local demo sessions.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopIntentSink;

impl IntentSink for NoopIntentSink {
    fn execute(&mut self, _intents: Vec<ClientIntent>) {}
}

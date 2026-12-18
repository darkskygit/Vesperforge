use vf_web::app::VfWebApp;
use vf_web::state::ClientIntent;

/// Sink that executes intents produced by `VfWebApp`.
pub trait IntentSink {
    fn execute(&mut self, app: &mut VfWebApp, intents: Vec<ClientIntent>);
}

/// Discards intents during offline rendering and local demo sessions.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopIntentSink;

impl IntentSink for NoopIntentSink {
    fn execute(&mut self, _app: &mut VfWebApp, _intents: Vec<ClientIntent>) {}
}

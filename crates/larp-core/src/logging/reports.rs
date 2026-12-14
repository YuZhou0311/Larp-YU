//! Optional off-thread sink for routine GPU reports. Timestamps and formatting
//! stay at the call site. Control messages, errors and other modules keep the
//! normal stderr writer. No descriptor, list or title pointer crosses threads.
use std::io::{self, Write};
use std::sync::OnceLock;
use std::sync::mpsc::{self, Receiver, SyncSender};
use tracing_subscriber::fmt::MakeWriter;

enum Message {
    Line(Box<[u8]>),
    Drain(SyncSender<()>),
}

static CHANNEL: OnceLock<SyncSender<Message>> = OnceLock::new();

fn write_loop(rx: Receiver<Message>, mut stream: impl Write) {
    for message in rx {
        match message {
            Message::Line(bytes) => {
                if stream.write_all(&bytes).is_err() {
                    break;
                }
            }
            Message::Drain(done) => {
                let _ = stream.flush();
                let _ = done.send(());
            }
        }
    }
}

/// Normal suspension exits the process without running main's destructors.
/// Never wait indefinitely for a slow or disconnected log reader.
pub fn drain() {
    if let Some(tx) = CHANNEL.get() {
        let (done, rx) = mpsc::sync_channel(1);
        if tx.try_send(Message::Drain(done)).is_ok() {
            let _ = rx.recv_timeout(std::time::Duration::from_millis(250));
        }
    }
}

pub(super) struct Reports;

impl Reports {
    pub(super) fn new() -> Self {
        if std::env::var("LARP_ASYNC_FRAME_LOG").as_deref() == Ok("1") && CHANNEL.get().is_none() {
            let (tx, rx) = mpsc::sync_channel(1024);
            if std::thread::Builder::new()
                .name("larp-frame-log".into())
                .spawn(move || write_loop(rx, io::stderr()))
                .is_ok()
            {
                let _ = CHANNEL.set(tx);
            }
        }
        Self
    }
}

pub(super) struct Sink<'a>(Option<&'a SyncSender<Message>>);

impl<'a> MakeWriter<'a> for Reports {
    type Writer = Sink<'a>;
    fn make_writer(&'a self) -> Self::Writer {
        Sink(None)
    }
    fn make_writer_for(&'a self, meta: &tracing::Metadata<'_>) -> Self::Writer {
        if *meta.level() == tracing::Level::INFO
            && matches!(
                meta.target(),
                "larp_gpu::host" | "larp_gpu::host::flip" | "larp_gpu::cardzones" | "larp_gpu::shadow"
            )
        {
            return Sink(CHANNEL.get());
        }
        Sink(None)
    }
}

impl Write for Sink<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        // Backpressure only at saturation. Keep the ordering of the frame
        // reports in that case instead of losing samples or reordering a line.
        if let Some(tx) = self.0
            && tx.send(Message::Line(bytes.into())).is_ok()
        {
            return Ok(bytes.len());
        }
        io::stderr().write(bytes)
    }
    fn flush(&mut self) -> io::Result<()> {
        if self.0.is_some() {
            drain();
        }
        io::stderr().flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_report_owns_its_bytes_and_drains_in_order() {
        let (tx, rx) = mpsc::sync_channel(3);
        let mut buffer = b"one\n".to_vec();
        let mut sink = Sink(Some(&tx));
        sink.write_all(&buffer).unwrap();
        buffer.copy_from_slice(b"two\n");
        sink.write_all(&buffer).unwrap();
        let (ack, seen) = mpsc::sync_channel(1);
        assert!(tx.try_send(Message::Drain(ack)).is_ok());
        drop(tx);
        let mut output = Vec::new();
        write_loop(rx, &mut output);
        seen.try_recv().unwrap();
        assert_eq!(output, b"one\ntwo\n");
    }
}

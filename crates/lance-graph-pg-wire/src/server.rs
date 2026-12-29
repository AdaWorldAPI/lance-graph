//! Listening: one thread per client.

use std::io::{self, ErrorKind};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::message::{put_report, Refused};
use crate::{session, Tables};

/// PostgreSQL's `max_connections`.
const CLIENTS: usize = 100;
/// PostgreSQL's `authentication_timeout`.
const START: Duration = Duration::from_secs(60);
/// Enough for the deepest statement `lance-graph-sql-quack` reads, also in a
/// build without optimisation. Only what is used takes memory.
const STACK: usize = 8 << 20;

#[derive(Default)]
struct Shared {
    stopped: AtomicBool,
    clients: Mutex<Vec<(u64, TcpStream)>>,
}

impl Shared {
    fn clients(&self) -> MutexGuard<'_, Vec<(u64, TcpStream)>> {
        self.clients.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Leaves the list also when the session panics.
struct Entry(Arc<Shared>, u64);

impl Drop for Entry {
    fn drop(&mut self) {
        self.0.clients().retain(|(id, _)| *id != self.1);
    }
}

/// A running server. Dropping it stops it and hangs up on every client.
pub struct Server {
    at: SocketAddr,
    shared: Arc<Shared>,
    listening: Option<JoinHandle<()>>,
}

impl Server {
    /// Listen on `at`, port 0 for a free one. An address that is not loopback
    /// is refused: nobody is asked for a password.
    pub fn start(at: SocketAddr, tables: Arc<dyn Tables>) -> io::Result<Server> {
        if !at.ip().is_loopback() {
            let why = format!(
                "{} is not a loopback address, and there is no password",
                at.ip()
            );
            return Err(io::Error::new(ErrorKind::PermissionDenied, why));
        }
        let listener = TcpListener::bind(at)?;
        let at = listener.local_addr()?;
        let shared = Arc::new(Shared::default());
        let ours = Arc::clone(&shared);
        let listening = thread::Builder::new()
            .name("pg-wire".to_owned())
            .spawn(move || listen(&listener, &ours, &tables))?;
        Ok(Server {
            at,
            shared,
            listening: Some(listening),
        })
    }

    pub fn address(&self) -> SocketAddr {
        self.at
    }

    /// Stop listening and hang up. Does nothing the second time.
    pub fn stop(&mut self) {
        let Some(listening) = self.listening.take() else {
            return;
        };
        self.shared.stopped.store(true, Ordering::SeqCst);
        // Wakes `accept`, which sees `stopped`.
        let woken = TcpStream::connect(self.at).is_ok();
        for (_, client) in self.shared.clients().iter() {
            let _ = client.shutdown(Shutdown::Both);
        }
        if woken {
            let _ = listening.join();
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stop();
    }
}

fn listen(listener: &TcpListener, shared: &Arc<Shared>, tables: &Arc<dyn Tables>) {
    for id in 0.. {
        let client = listener.accept();
        if shared.stopped.load(Ordering::SeqCst) {
            return;
        }
        match client {
            // A client that fails to start costs only itself.
            Ok((client, _)) => drop(admit(id, client, shared, tables)),
            // Out of file handles, or the client is gone already.
            Err(_) => thread::sleep(Duration::from_millis(10)),
        }
    }
}

fn admit(
    id: u64,
    client: TcpStream,
    shared: &Arc<Shared>,
    tables: &Arc<dyn Tables>,
) -> io::Result<()> {
    client.set_nodelay(true)?;
    client.set_read_timeout(Some(START))?;
    {
        let mut clients = shared.clients();
        if clients.len() >= CLIENTS {
            let mut out = Vec::new();
            let text = "sorry, too many clients already".to_owned();
            put_report(
                &mut out,
                "FATAL",
                &Refused {
                    code: "53300",
                    text,
                },
            );
            return io::Write::write_all(&mut &client, &out);
        }
        clients.push((id, client.try_clone()?));
    }
    let (entry, tables) = (Entry(Arc::clone(shared), id), Arc::clone(tables));
    let serve = move || {
        let entry = entry;
        // `stop` may have gone through the list before this client was in it.
        if !entry.0.stopped.load(Ordering::SeqCst) {
            // An error of the connection has nobody left to be told to.
            let _ = session(&client, &*tables, |c| c.set_read_timeout(None));
        }
        let _ = client.shutdown(Shutdown::Both);
    };
    let thread = thread::Builder::new().stack_size(STACK);
    thread.name(format!("pg-wire {id}")).spawn(serve)?;
    Ok(())
}

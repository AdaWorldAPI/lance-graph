//! What a server owes any client, without PostgreSQL to compare with. The
//! comparison is `crates/lance-graph-live-py/tests/test_wire.py`.

use std::io::{self, Cursor, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use lance_graph_intake::{ShapeConfig, Table};
use lance_graph_pg_wire::{session, Server, Tables};

struct One(Mutex<Table>);

impl Tables for One {
    fn read(&self, name: &str, f: &mut dyn FnMut(&Table)) -> bool {
        let t = self.0.lock().expect("no panic");
        let ours = t.name() == name;
        if ours {
            f(&t);
        }
        ours
    }
}

fn people(rows: usize) -> Arc<One> {
    let ids: Vec<String> = (1..=rows).map(|n| n.to_string()).collect();
    let rows: Vec<_> = ids
        .iter()
        .map(|id| vec![Some(id.as_str()), Some("Bonn")])
        .collect();
    let config = ShapeConfig::default();
    let t = Table::from_rows("people", 0x2B09_0003, &["id", "city"], &rows, &config);
    Arc::new(One(Mutex::new(t.expect("table"))))
}

fn packet(kind: &[u8], body: &[u8]) -> Vec<u8> {
    let size = (body.len() as u32 + 4).to_be_bytes();
    [kind, &size, body].concat()
}

fn hello(version: i32, rest: &[u8]) -> Vec<u8> {
    packet(&[], &[&version.to_be_bytes(), rest].concat())
}

fn start() -> Vec<u8> {
    hello(3 << 16, b"user\0me\0\0")
}

fn query(text: &str) -> Vec<u8> {
    packet(b"Q", &[text.as_bytes(), b"\0"].concat())
}

/// A client that says all at once and then leaves.
struct Said(Cursor<Vec<u8>>, Vec<u8>);

impl Read for Said {
    fn read(&mut self, to: &mut [u8]) -> io::Result<usize> {
        self.0.read(to)
    }
}

impl Write for Said {
    fn write(&mut self, from: &[u8]) -> io::Result<usize> {
        self.1.write(from)
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// What is answered to `said`, and how the session ended.
fn answered(said: Vec<u8>, tables: &One) -> (Vec<u8>, io::Result<()>) {
    let mut io = Said(Cursor::new(said), Vec::new());
    let end = session(&mut io, tables, |_| Ok(()));
    (io.1, end)
}

/// The type bytes of messages, and the SQLSTATEs among them.
fn kinds(mut out: &[u8]) -> String {
    let mut kinds = String::new();
    while let [kind, a, b, c, d, rest @ ..] = out {
        let size = u32::from_be_bytes([*a, *b, *c, *d]) as usize - 4;
        kinds.push(char::from(*kind));
        if *kind == b'E' {
            let code = rest[..size]
                .split(|b| *b == 0)
                .find(|f| f.first() == Some(&b'C'));
            kinds.push_str(std::str::from_utf8(&code.expect("a code")[1..]).expect("text"));
        }
        out = &rest[size..];
    }
    kinds
}

/// `kinds` without the greeting.
fn after_start(said: &[Vec<u8>], tables: &One) -> String {
    let (out, _) = answered([start(), said.concat()].concat(), tables);
    let all = kinds(&out);
    let (greeting, rest) = all.split_at(all.find('Z').expect("ready") + 1);
    assert_eq!(
        greeting.trim_start_matches('R').trim_start_matches('S'),
        "Z"
    );
    rest.to_owned()
}

/// FAILS IF: a start-up is taken that asks for what is not there, or one of
/// the known ones is not.
#[test]
fn start_up() {
    let t = people(1);
    let first = |said: Vec<u8>| {
        let out = answered(said, &t).0;
        out.first()
            .map(|b| (*b == b'N', kinds(&out[usize::from(*b == b'N')..])))
    };
    let ready = "RSSSSSSSSSZ";
    let rest = b"user\0me\0database\0x\0client_encoding\0'utf-8'\0DateStyle\0ISO\0\0";
    assert_eq!(first(hello(3 << 16, rest)), Some((false, ready.into())));
    let ssl = [hello(80_877_103, b""), start()].concat();
    assert_eq!(first(ssl), Some((true, ready.into())));
    // Cancelling is not there, and a cancel request gets no answer.
    assert_eq!(first(hello(80_877_102, &[0; 8])), None);
    // A later minor version and an unknown option are talked down to 3.0.
    let newer = hello((3 << 16) + 2, b"user\0me\0_pq_.x\x001\0\0");
    assert_eq!(first(newer), Some((false, format!("v{ready}"))));
    for (said, code) in [
        (hello(2 << 16, b""), "E0A000"),
        (hello(3 << 16, b"\0"), "E28000"),
        (hello(3 << 16, b"user\0me\0"), "E08P01"),
        (hello(3 << 16, b"user\0me\0options\0-c x=1\0\0"), "E0A000"),
        (
            hello(3 << 16, b"user\0me\0client_encoding\0latin1\0\0"),
            "E0A000",
        ),
        (hello(3 << 16, b"user\0me\0DateStyle\0German\0\0"), "E0A000"),
        (
            hello(3 << 16, b"user\0me\0replication\0database\0\0"),
            "E0A000",
        ),
        (hello(3 << 16, &[b'x'; 20_000]), "E08P01"),
        (b"GET / HTTP/1.1\r\n\r\n".to_vec(), "E08P01"),
        (vec![0, 0, 0, 3], "E08P01"),
    ] {
        assert_eq!(first(said), Some((false, code.into())));
    }
    let again = [
        hello(80_877_103, b""),
        hello(80_877_104, b""),
        hello(80_877_103, b""),
    ];
    let out = answered(again.concat(), &t).0;
    assert_eq!(
        (&out[..3], kinds(&out[3..]).as_str()),
        (&b"NNN"[..], "E08P01")
    );
}

/// FAILS IF: an error ends the session, or what follows it is not skipped.
#[test]
fn an_error_is_told_and_the_session_goes_on() {
    let t = people(3);
    let (bind, execute) = (bind("", "", &[]), execute("", 0));
    let sync = packet(b"S", b"");
    let count = "SELECT count(*) FROM people";
    assert_eq!(
        after_start(
            &[
                query("SELECT id FROM people ORDER BY id"),
                query("DROP TABLE people"),
                query("SHOW ALL"),
                parse("", "SELECT nope FROM people"),
                bind.clone(),
                query(count),
                execute.clone(),
                sync.clone(),
                parse("", count),
                bind,
                execute,
                sync,
                packet(b"F", b""),
                packet(b"d", b"left over"),
                query("SELECT id FROM people WHERE id > 1"),
                packet(b"X", b""),
                query(count),
            ],
            &t
        ),
        "E0A000ZE0A000ZE0A000ZE42703Z12DCZE0A000ZTDDCZ"
    );
    // A type that is no message, and a length that cannot be, end it.
    assert_eq!(
        after_start(&[packet(b"y", b""), query(count)], &t),
        "E08P01"
    );
    assert_eq!(after_start(&[b"Q\0\0\0\x03".to_vec()], &t), "E08P01");
    assert_eq!(after_start(&[b"Q\x7f\xff\xff\xff".to_vec()], &t), "E08P01");
}

fn parse(name: &str, text: &str) -> Vec<u8> {
    let body = [name.as_bytes(), b"\0", text.as_bytes(), b"\0\0\0"];
    packet(b"P", &body.concat())
}

/// `None` is NULL; all values and columns as text.
fn bind(portal: &str, name: &str, values: &[Option<&str>]) -> Vec<u8> {
    let mut body = [portal.as_bytes(), b"\0", name.as_bytes(), b"\0\0\0"].concat();
    body.extend((values.len() as u16).to_be_bytes());
    for v in values {
        body.extend(v.map_or(-1, |v| v.len() as i32).to_be_bytes());
        body.extend(v.unwrap_or_default().as_bytes());
    }
    body.extend([0; 2]);
    packet(b"B", &body)
}

fn execute(portal: &str, most: i32) -> Vec<u8> {
    let body = [portal.as_bytes(), b"\0", &most.to_be_bytes()];
    packet(b"E", &body.concat())
}

/// FAILS IF: a failed transaction answers before its end, or a step, a portal
/// or a name lives longer or shorter than PostgreSQL's. Each answer here is
/// also PostgreSQL 16's, except for NULL, which is refused.
#[test]
fn transactions_portals_and_pages() {
    let t = people(4);
    let sync = || packet(b"S", b"");
    let all = "SELECT id FROM people";
    let one = "SELECT id FROM people WHERE id = $1";
    let wide = format!("SELECT {}id FROM people", "id, ".repeat(65535));
    for (said, answer) in [
        (
            vec![
                query("BEGIN"),
                query("SELECT nope FROM people"),
                query(all),
                query("COMMIT"),
                query(all),
            ],
            "CZE42703ZE25P02ZCZTDDDDCZ",
        ),
        // Outside a transaction a portal ends with Sync, inside it stays.
        (
            vec![
                parse("", all),
                bind("p", "", &[]),
                sync(),
                execute("p", 0),
                sync(),
            ],
            "12ZE34000Z",
        ),
        (
            vec![
                query("BEGIN"),
                parse("", all),
                bind("p", "", &[]),
                sync(),
                execute("p", 0),
                sync(),
            ],
            "CZ12ZDDDDCZ",
        ),
        // A full page may be followed by an empty one.
        (
            vec![
                parse("", all),
                bind("", "", &[]),
                execute("", 3),
                execute("", 3),
                sync(),
            ],
            "12DDDsDCZ",
        ),
        (
            vec![
                parse("", all),
                bind("", "", &[]),
                execute("", 4),
                execute("", 4),
                sync(),
            ],
            "12DDDDsCZ",
        ),
        (
            vec![
                parse("", all),
                bind("p", "", &[]),
                bind("p", "", &[]),
                sync(),
            ],
            "12E42P03Z",
        ),
        (
            vec![
                parse("", "BEGIN"),
                bind("p", "", &[]),
                execute("p", 0),
                execute("p", 0),
                sync(),
            ],
            "12CE55000Z",
        ),
        (
            vec![
                parse("s", one),
                bind("", "s", &[Some("2")]),
                execute("", 0),
                sync(),
            ],
            "12DCZ",
        ),
        (
            vec![parse("s", one), bind("", "s", &[None]), sync()],
            "1E0A000Z",
        ),
        (vec![query(one)], "E42P02Z"),
        // The protocol counts columns in 16 bits; PostgreSQL stops at 1664.
        (vec![query(&wide)], "E0A000Z"),
        (vec![parse("", &wide), sync()], "E0A000Z"),
        (
            vec![query("SELECT id FROM people WHERE id = $1 OR city = $1")],
            "E42P02Z",
        ),
    ] {
        assert_eq!(after_start(&said, &t), answer);
    }
}

/// FAILS IF: an integer is read otherwise than PostgreSQL 16 reads it. Four
/// people have the ids 1 to 4.
#[test]
fn an_integer_as_postgresql_reads_it() {
    let t = people(4);
    for (text, answer) in [
        ("3", "12DDCZ"),
        (" +0x3 ", "12DDCZ"),
        ("0B1_1", "12DDCZ"),
        ("0o_3", "12DDCZ"),
        ("1_000", "12DDDDCZ"),
        ("-1", "12CZ"),
        ("-2147483648", "12CZ"),
        ("0x7fff_ffff", "12DDDDCZ"),
        ("2147483648", "1E22003Z"),
        ("-0x80000001", "1E22003Z"),
        ("99999999999z", "1E22003Z"),
        ("", "1E22P02Z"),
        ("0x", "1E22P02Z"),
        ("_1", "1E22P02Z"),
        ("1__0", "1E22P02Z"),
        ("1_", "1E22P02Z"),
        ("0b2", "1E22P02Z"),
        ("- 1", "1E22P02Z"),
    ] {
        let said = [
            parse("", "SELECT id FROM people WHERE id < $1"),
            bind("", "", &[Some(text)]),
            execute("", 0),
            packet(b"S", b""),
        ];
        assert_eq!(after_start(&said, &t), answer, "{text:?}");
    }
}

/// Another table under the same name each time it is asked for.
struct Replaced(Mutex<usize>);

impl Tables for Replaced {
    fn read(&self, _: &str, f: &mut dyn FnMut(&Table)) -> bool {
        let mut n = self.0.lock().expect("no panic");
        *n += 1;
        let names = if *n == 1 {
            ["id", "city"]
        } else {
            ["id", "town"]
        };
        let rows = [vec![Some("1"), Some("Bonn")]];
        let config = ShapeConfig::default();
        f(&Table::from_rows("people", 0x2B09_0003, &names, &rows, &config).expect("table"));
        true
    }
}

/// FAILS IF: rows are sent under column names they do not have.
#[test]
fn a_replaced_table_is_not_answered_under_the_old_columns() {
    let said = [
        start(),
        parse("", "SELECT * FROM people"),
        bind("", "", &[]),
        execute("", 0),
        packet(b"S", b""),
    ];
    let mut io = Said(Cursor::new(said.concat()), Vec::new());
    session(&mut io, &Replaced(Mutex::new(0)), |_| Ok(())).expect("ends");
    assert!(kinds(&io.1).ends_with("Z12E0A000Z"), "{}", kinds(&io.1));
}

/// FAILS IF: some bytes panic, are answered with a broken message, or go
/// unanswered up to a Sync.
#[test]
fn any_bytes() {
    let t = people(3);
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 8) as usize % n
    };
    let whole = [
        packet(
            b"P",
            b"s\0SELECT id FROM people WHERE id = $1\0\0\x01\0\0\0\x17",
        ),
        packet(
            b"B",
            b"p\0s\0\0\x01\0\x01\0\x01\0\0\0\x04\0\0\0\x02\0\x01\0\x01",
        ),
        packet(b"D", b"Ss\0"),
        packet(b"E", b"p\0\0\0\0\x01"),
        query("BEGIN"),
        packet(b"C", b"Pp\0"),
    ];
    let mut good = 0;
    for _ in 0..20_000 {
        let mut said = start();
        for _ in 0..1 + next(4) {
            let mut one = whole[next(whole.len())].clone();
            // The type and the length stay, so that the body is read.
            for _ in 0..next(3) {
                let at = 5 + next(one.len() - 5);
                one[at] = [0, 1, 0xff, b'$', next(256) as u8][next(5)];
            }
            said.extend(one);
        }
        said.extend(packet(b"S", b""));
        let (out, end) = answered(said, &t);
        assert!(end.is_ok(), "{end:?}");
        let kinds = kinds(&out);
        assert!(kinds.ends_with('Z'), "{kinds}");
        good += usize::from(kinds.matches('E').count() == 0);
    }
    assert!((1_000..19_000).contains(&good), "{good}");
    for _ in 0..20_000 {
        let noise: Vec<u8> = (0..next(60)).map(|_| next(256) as u8).collect();
        let _ = answered(noise.clone(), &t);
        kinds(&answered([start(), noise].concat(), &t).0);
    }
}

/// FAILS IF: a deep text overflows a client's thread, which ends the process,
/// or a broken one keeps it busy.
#[test]
fn a_deep_text_costs_only_an_error() {
    let at = "127.0.0.1:0".parse().expect("address");
    let server = Server::start(at, people(1)).expect("server");
    let mut client = dial(server.address());
    until_ready(&mut client);
    let since = Instant::now();
    for deep in ["(", "NOT ", "NOT (", "- ", "count(", "id = 1 OR ", "t."] {
        for n in [20, 48, 100_000] {
            let text = format!("SELECT id FROM people WHERE {}", deep.repeat(n));
            client.write_all(&query(&text)).expect("asked");
            let told = until_ready(&mut client);
            assert!(
                told.starts_with('E') && told.ends_with('Z'),
                "{deep}: {told}"
            );
        }
    }
    assert!(since.elapsed() < Duration::from_secs(60));
}

fn dial(at: SocketAddr) -> TcpStream {
    let mut s = TcpStream::connect(at).expect("connect");
    s.set_read_timeout(Some(Duration::from_secs(20)))
        .expect("timeout");
    s.write_all(&start()).expect("start");
    s
}

/// Messages up to ReadyForQuery, or to the end.
fn until_ready(s: &mut TcpStream) -> String {
    let mut out = Vec::new();
    let mut head = [0; 5];
    while s.read_exact(&mut head).is_ok() {
        let size = u32::from_be_bytes([head[1], head[2], head[3], head[4]]) as u64 - 4;
        out.extend(head);
        s.take(size).read_to_end(&mut out).expect("body");
        if head[0] == b'Z' {
            break;
        }
    }
    kinds(&out)
}

/// FAILS IF: a server without a password listens to other machines.
#[test]
fn only_loopback() {
    for at in ["0.0.0.0:0", "[::]:0", "192.0.2.1:0"] {
        let refused = Server::start(at.parse().expect("address"), people(1)).err();
        let refused = refused.expect("refused");
        assert_eq!(refused.kind(), io::ErrorKind::PermissionDenied, "{at}");
    }
}

/// FAILS IF: one that does not read its answer holds the table, or `stop`
/// waits for it.
#[test]
fn a_client_that_does_not_read_keeps_nobody_waiting() {
    let tables = people(60_000);
    let at = "127.0.0.1:0".parse().expect("address");
    let mut server = Server::start(at, tables.clone()).expect("server");
    let mut slow = dial(server.address());
    let all = query("SELECT * FROM people").repeat(40);
    slow.write_all(&all).expect("asked");
    let mut quick = dial(server.address());
    until_ready(&mut quick);
    for _ in 0..200 {
        quick
            .write_all(&query("SELECT count(*) FROM people"))
            .expect("asked");
        assert_eq!(until_ready(&mut quick), "TDCZ");
    }
    assert!(tables.0.lock().is_ok());
    let since = Instant::now();
    server.stop();
    assert!(since.elapsed() < Duration::from_secs(5));
    assert_eq!(until_ready(&mut quick), "");
}

/// FAILS IF: clients are taken without end, or a place is not given back.
#[test]
fn a_hundred_clients_at_a_time() {
    let at = "127.0.0.1:0".parse().expect("address");
    let server = Server::start(at, people(1)).expect("server");
    let mut clients: Vec<_> = (0..100).map(|_| dial(server.address())).collect();
    for c in &mut clients {
        assert!(until_ready(c).ends_with('Z'));
    }
    let mut one_more = TcpStream::connect(server.address()).expect("connect");
    assert_eq!(until_ready(&mut one_more), "E53300");
    clients.truncate(50);
    let since = Instant::now();
    while !until_ready(&mut dial(server.address())).ends_with('Z') {
        assert!(
            since.elapsed() < Duration::from_secs(10),
            "no place given back"
        );
    }
}

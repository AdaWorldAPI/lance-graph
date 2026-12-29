//! What a text means and which texts are refused. Agreement with PostgreSQL is
//! `crates/lance-graph-live-py/tests/test_sql.py`, which has a server.

use lance_graph_intake::{ColumnConfig, IntakeRefusal, ShapeConfig, Table};
use lance_graph_pg_row::sink::{CellSink, CollectRows};
use lance_graph_quack::bind::{table, Literal, Op, Predicate};
use lance_graph_sql_quack::{parse, prepare, Refusal};

fn people(empty_is_absent: bool) -> Table {
    let mut config = ShapeConfig::default();
    if empty_is_absent {
        let absent = Some(lance_graph_contract::pg_row::AbsentAs::EmptyText);
        let declared = ColumnConfig {
            absent,
            ..ColumnConfig::default()
        };
        config.columns.insert("city".to_owned(), declared);
    }
    let rows = [
        vec![Some("1"), Some("Bonn"), Some("30"), Some("t")],
        vec![Some("2"), None, Some("40"), Some("f")],
        vec![Some("3"), Some("Köln"), None, Some("t")],
        vec![Some("4"), Some("Bonn"), Some("-5"), None],
    ];
    let names = ["id", "city", "age", "ok"];
    Table::from_rows("people", 0x2B09_0003, &names, &rows, &config).expect("table")
}

fn ask(t: &Table, text: &str) -> Result<String, Refusal> {
    let statement = parse(text, &[])?;
    let mut sink = CollectRows::new();
    let n = statement.run(t, &mut sink)?;
    assert_eq!(n, sink.rows.len());
    let names: Vec<String> = statement.columns(t)?.into_iter().map(|c| c.name).collect();
    let cell = |c: &Option<String>| c.clone().unwrap_or_else(|| "-".to_owned());
    let rows = sink.rows.iter();
    let rows = rows.map(|r| r.iter().map(cell).collect::<Vec<_>>().join(","));
    Ok(std::iter::once(names.join(","))
        .chain(rows)
        .collect::<Vec<_>>()
        .join(" "))
}

/// FAILS IF: a select list loses its order, its names or a repeat.
#[test]
fn the_three_shapes_answer() {
    let t = people(false);
    for (text, answer) in [
        (
            "SELECT city, ID, city AS Town FROM People p WHERE p.age > 0",
            "city,id,town Bonn,1,Bonn -,2,-",
        ),
        (
            "SELECT ok, * FROM people WHERE id = 4;",
            "ok,id,city,age,ok -,4,Bonn,-5,-",
        ),
        (
            "SELECT count(*), COUNT(*) AS \"All\" FROM people",
            "count,All 4,4",
        ),
        (
            "SELECT count(city) FROM people WHERE NOT ok OR age IS NULL",
            "count 1",
        ),
        ("SELECT count(*) FROM people WHERE id > 9", "count 0"),
        (
            "SELECT count(*), city FROM people GROUP BY 2",
            "count,city 1,- 2,Bonn 1,Köln",
        ),
        (
            "SELECT city FROM people WHERE id < 4 GROUP BY city",
            "city - Bonn Köln",
        ),
    ] {
        assert_eq!(ask(&t, text).as_deref(), Ok(answer), "{text}");
    }
    let grouped = "SELECT city, count(*) FROM people GROUP BY city";
    assert_eq!(
        ask(&people(true), grouped).as_deref(),
        Ok("city,count ,1 Bonn,2 Köln,1")
    );
}

/// FAILS IF: a condition is read as another one than a caller would write.
#[test]
fn a_condition_is_the_predicate_it_spells() {
    let p = |f: &str, op, v: i64| Predicate::cmp(f, op, v);
    let any = |parts| Predicate::any(parts).expect("parts");
    for (text, want) in [
        (
            "a = 1 OR a = 2 AND NOT b < 3",
            any(vec![
                p("a", Op::Eq, 1),
                Predicate::all(vec![p("a", Op::Eq, 2), p("b", Op::Lt, 3).negate()]).expect("parts"),
            ]),
        ),
        ("-1 <= (a)", p("a", Op::Ge, -1)),
        ("2 > a AND 1 < a", p("a", Op::Lt, 2).and(p("a", Op::Gt, 1))),
        (
            "a IS NULL OR b IS NOT NULL",
            any(vec![Predicate::is_null("a"), Predicate::is_not_null("b")]),
        ),
        (
            "a NOT IN (1, 2)",
            any(vec![p("a", Op::Eq, 1), p("a", Op::Eq, 2)]).negate(),
        ),
        (
            "a BETWEEN 1 AND 2",
            p("a", Op::Ge, 1).and(p("a", Op::Le, 2)),
        ),
        ("t.ok", Predicate::cmp("ok", Op::Eq, true)),
        ("\"A\" <> b", Predicate::cmp_field("A", Op::Ne, "b")),
        ("s LIKE $1", Predicate::cmp("s", Op::Like, "x%")),
    ] {
        let text = format!("SELECT count(*) FROM t WHERE {text}");
        let got = parse(&text, &[Literal::from("x%")]).expect(&text);
        assert_eq!(got.draft(), &table("t").where_(want).count(), "{text}");
    }
}

/// FAILS IF: a part of the text is dropped instead of refused.
#[test]
fn what_is_not_answered_is_refused_by_name() {
    let t = people(false);
    for (tail, named) in [
        ("DISTINCT city FROM people", "DISTINCT"),
        ("city FROM people ORDER BY city", "ORDER BY"),
        ("city FROM people LIMIT 1", "LIMIT"),
        ("city FROM people OFFSET 1", "LIMIT"),
        ("city FROM people FOR UPDATE", "FOR"),
        ("city FROM people UNION SELECT city FROM people", "UNION"),
        ("city FROM people, people", "more than one"),
        ("city FROM people JOIN people p ON true", "JOIN"),
        ("city FROM public.people", "qualified"),
        ("city FROM (SELECT 1) s", "other than a table"),
        ("other.city FROM people", "another table"),
        ("people.city FROM people p", "another table"),
        ("user FROM people", "user"),
        ("primary FROM people", "key word primary"),
        ("city AS year FROM people", "key word year"),
        ("city, count(*) FROM people", "without GROUP BY"),
        ("id, count(*) FROM people GROUP BY city", "not grouped"),
        ("city, count(id) FROM people GROUP BY city", "per group"),
        (
            "count(*) FROM people GROUP BY city, ok",
            "more than one column",
        ),
        ("count(*) FROM people GROUP BY 1", "GROUP BY 1"),
        ("count(*) FROM people GROUP BY 0", "GROUP BY 0"),
        (
            "city FROM people GROUP BY city HAVING count(*) > 1",
            "HAVING",
        ),
        ("count(*), count(id) FROM people", "two different counts"),
        ("count(DISTINCT city) FROM people", "DISTINCT"),
        ("count(*) FILTER (WHERE ok) FROM people", "FILTER"),
        ("count(*) FILTER AS x FROM people", "FILTER"),
        ("(*) FROM people", "* in parentheses"),
        ("count((*)) FROM people", "* in parentheses"),
        ("sum(id) FROM people", "sum"),
        ("id + 1 FROM people", "id + 1"),
        ("id FROM people WHERE id = 1 + 1", "1 + 1"),
        ("id FROM people WHERE id = 1.5", "1.5"),
        ("id FROM people WHERE id == 1", "=="),
        ("id FROM people WHERE 1 = 1", "without a column"),
        ("id FROM people WHERE id = NULL", "NULL"),
        ("id FROM people WHERE id not null", "NOT NULL"),
        ("id FROM people WHERE ok IS TRUE", "IS TRUE"),
        ("id FROM people WHERE id IN (SELECT 1)", "SELECT 1"),
        ("id FROM people WHERE city ILIKE 'b%'", "ILIKE"),
        ("id FROM people WHERE city LIKE 'b%' ESCAPE '!'", "ESCAPE"),
        ("id FROM people WHERE city = E'a'", "E'a'"),
        ("id FROM people END WHERE id = 1", "END"),
        ("id FROM people; SELECT 1", "after the statement"),
    ] {
        match ask(&t, &format!("SELECT {tail}")) {
            Err(Refusal::Unsupported(e)) => assert!(e.contains(named), "{tail}: {e}"),
            other => panic!("{tail}: {other:?}"),
        }
    }
    let e = parse("DROP TABLE people", &[]).expect_err("no SELECT");
    assert_eq!(
        e.to_string(),
        "not supported: a statement other than SELECT"
    );
    assert!(matches!(parse(" ;", &[]), Err(Refusal::Unsupported(_))));
    assert!(matches!(parse("SELEC 1", &[]), Err(Refusal::Syntax(_))));
    let missing = parse("SELECT id FROM t WHERE id = $2", &[Literal::Int(1)]);
    let missing = missing.expect_err("no $2");
    assert_eq!(missing, Refusal::MissingParameter(2));
    assert_eq!(missing.to_string(), "no value for parameter $2");
}

/// FAILS IF: a prepared text means something else than the same text read with
/// its values, or does not say what its parameters are compared with.
#[test]
fn a_prepared_text_takes_its_values_later() {
    let t = people(false);
    let text = "SELECT id FROM people WHERE city IN ($2, 'Rom', $1, city) AND $3 < age OR ok = $1";
    let read = prepare(text).expect(text);
    assert_eq!(read.table(), "people");
    let columns = read.columns(&t).expect("columns");
    assert_eq!(
        (columns[0].name.as_str(), columns[0].ty.as_str()),
        ("id", "integer")
    );
    let met: Vec<_> = read
        .parameters()
        .iter()
        .map(|c| (c.column.as_str(), c.with.clone()))
        .collect();
    let list = vec![Some(2), None, Some(1)];
    assert_eq!(
        met,
        [
            ("city", list),
            ("age", vec![Some(3)]),
            ("ok", vec![Some(1)])
        ]
    );
    assert!(prepare("SELECT id FROM people WHERE id IN (1, 2)")
        .expect("reads")
        .parameters()
        .is_empty());

    let text = "SELECT id FROM people WHERE city = $1 AND age > $2";
    let read = prepare(text).expect(text);
    for (city, age) in [("Bonn", 0i64), ("Bonn", -9), ("Köln", 0)] {
        let values = [Literal::from(city), Literal::Int(age)];
        let later = read.statement(&values).expect("values");
        assert_eq!(later, parse(text, &values).expect(text));
        assert_eq!(later.check(&t), Ok(()));
    }
    let short = read.statement(&[Literal::from("Bonn")]);
    assert_eq!(short.err(), Some(Refusal::MissingParameter(2)));
    // Checking finds what running would refuse.
    let wrong = read
        .statement(&[Literal::Int(1), Literal::Int(1)])
        .expect("values");
    assert!(matches!(wrong.check(&t), Err(Refusal::Table(_))));
    for text in [
        "SELECT nope FROM people",
        "SELECT id, count(*) FROM people GROUP BY id",
    ] {
        let refused = parse(text, &[]).expect(text).check(&t);
        assert!(
            matches!(refused, Err(Refusal::Table(_))),
            "{text}: {refused:?}"
        );
    }
}

struct Never;
impl CellSink for Never {
    fn cell(&mut self, _: Option<&str>) {
        panic!("a cell of a refused statement");
    }
}

/// FAILS IF: a name or a literal the table does not have writes a cell.
#[test]
fn the_table_refuses_before_anything_is_written() {
    let t = people(false);
    for text in [
        "SELECT nope FROM people",
        "SELECT id, nope FROM people",
        "SELECT id FROM peoples",
        "SELECT id FROM people WHERE city = 1",
        "SELECT id FROM people WHERE id = 'x'",
        "SELECT id FROM people WHERE id = 3000000000",
        "SELECT id FROM people WHERE city < 'x'",
        "SELECT count(nope) FROM people",
        "SELECT id, count(*) FROM people GROUP BY id",
        "SELECT nope FROM people GROUP BY nope",
    ] {
        let refused = parse(text, &[]).expect(text).run(&t, &mut Never);
        assert!(
            matches!(refused, Err(Refusal::Table(_))),
            "{text}: {refused:?}"
        );
    }
    let unknown = parse("SELECT nope FROM people", &[])
        .expect("reads")
        .columns(&t);
    let unknown = unknown.expect_err("no such column");
    assert_eq!(
        unknown,
        IntakeRefusal::UnknownColumn("nope".to_owned()).into()
    );
    assert!(unknown.to_string().contains("nope"));
}

/// FAILS IF: a text that does not parse is read again at every level, which
/// takes the parser hours.
#[test]
fn a_broken_text_is_answered_at_once() {
    let since = std::time::Instant::now();
    for deep in [
        "NOT (",
        "NOT NOT (",
        "NOT @ (",
        "BETWEEN ((",
        "(ok OR NOT (",
        "NOT (count(",
        "f(",
        "\"f\"(",
        "CAST(",
        "position(",
        "ARRAY[",
        "(SELECT ",
        "(SELECT id FROM (",
        "NOT (id IN (SELECT ",
        "CASE ",
        "CASE - ",
        "DATE ",
        "INTERVAL NOT (",
        "(FROM (",
        "t.",
        "- ",
        "@ ",
    ] {
        for before in [
            "",
            "SELECT ",
            "SELECT id FROM ",
            "SELECT id FROM people WHERE ",
        ] {
            for n in 1..60 {
                let text = format!("{before}{}ok", deep.repeat(n));
                // A few are statements, such as `FROM date ok`.
                let _ = parse(&text, &[]);
            }
        }
    }
    assert!(since.elapsed().as_secs() < 60, "{:?}", since.elapsed());
    let six = "SELECT id FROM people WHERE NOT (NOT (NOT (NOT (NOT (NOT (ok))))))";
    assert_eq!(ask(&people(false), six).as_deref(), Ok("id 1 3"));
}

/// FAILS IF: a long or deep text overflows the stack, or a long list is
/// refused. Unoptimised, the parser's frames are several times as large.
#[test]
fn long_and_deep_texts() {
    let run = || {
        let t = people(false);
        let list = |n: usize| {
            (0..n)
                .map(|i| format!("'c{i}'"))
                .collect::<Vec<_>>()
                .join(",")
        };
        let text = format!(
            "SELECT count(*) FROM people WHERE city IN ({}, 'Bonn')",
            list(20_000)
        );
        assert_eq!(ask(&t, &text).as_deref(), Ok("count 2"));
        let chain = |n: usize| {
            format!(
                "SELECT id FROM people WHERE id = 1{}",
                " OR id = 2".repeat(n)
            )
        };
        assert_eq!(ask(&t, &chain(1_000)).as_deref(), Ok("id 1 2"));
        for text in [
            chain(200_000),
            format!(
                "SELECT id FROM people WHERE {}ok{}",
                "(".repeat(90_000),
                ")".repeat(90_000)
            ),
            format!("SELECT id FROM people WHERE {}ok", "NOT ".repeat(90_000)),
            format!("SELECT id FROM people WHERE {}ok", "NOT ".repeat(48)),
            format!("SELECT id FROM people WHERE id = {}1", "- ".repeat(90_000)),
        ] {
            assert!(ask(&t, &text).is_err(), "{}…", &text[..60]);
        }
    };
    let size = if cfg!(debug_assertions) {
        8 << 20
    } else {
        1 << 20
    };
    let small = std::thread::Builder::new().stack_size(size);
    small
        .spawn(run)
        .expect("thread")
        .join()
        .expect("no overflow");
}

/// FAILS IF: an answer is wider than PostgreSQL's 1664 columns, or a `*` or a
/// key that is not shown is left out of the count.
#[test]
fn an_answer_is_as_wide_as_postgresqls() {
    let t = people(false);
    let list = |entry: &str, n: usize| vec![entry; n].join(", ");
    for (widest, wider) in [
        (list("id", 1664), list("id", 1665)),
        // Four columns each.
        (list("*", 416), list("*", 417)),
        (list("count(*)", 1664), list("count(*)", 1665)),
    ] {
        assert!(ask(&t, &format!("SELECT {widest} FROM people")).is_ok());
        let wider = parse(&format!("SELECT {wider} FROM people"), &[]).expect("parses");
        let refused = |e| matches!(e, Refusal::Unsupported(why) if why.contains("1664"));
        assert!(refused(wider.columns(&t).unwrap_err()));
        assert!(refused(wider.check(&t).unwrap_err()));
        assert!(refused(wider.run(&t, &mut CollectRows::new()).unwrap_err()));
    }
    let by = |n| format!("SELECT {} FROM people GROUP BY city", list("count(*)", n));
    assert!(ask(&t, &by(1663)).is_ok());
    assert!(ask(&t, &by(1664)).is_err());
}

//! Syntax tree → [`Statement`]. Every struct is taken apart without `..`.

use std::cell::RefCell;

use lance_graph_quack::bind::{table, Literal, Op, Predicate};
use sqlparser::ast::{
    self, BinaryOperator, Expr, FunctionArg, FunctionArgExpr, FunctionArguments, GroupByExpr,
    Ident, ObjectName, ObjectNamePart, SelectFlavor, SelectItem, SetExpr, TableAlias, TableFactor,
    TableWithJoins, UnaryOperator, Value, WildcardAdditionalOptions,
};
use sqlparser::dialect::PostgreSqlDialect;
use sqlparser::keywords::Keyword;
use sqlparser::parser::Parser;
use sqlparser::tokenizer::{Token, TokenWithSpan, Tokenizer};

use crate::{Compared, Item, Output, Prepared, Refusal, Statement};

/// `AND`s and `OR`s of one text. A chain of them is a tree as deep as it is
/// long, and dropping it recurses.
const JUNCTIONS: usize = 1_000;

/// Parentheses after a word, inside one another. When the text between them
/// does not parse, the parser reads it again as something else, so each level
/// multiplies the time.
const RETRIES: usize = 8;

/// The words a `(` may follow. After any other the parser tries a function, a
/// type and more in turn; of these only `count` is answered.
const OPENS: [Keyword; 9] = [
    Keyword::SELECT,
    Keyword::FROM,
    Keyword::WHERE,
    Keyword::AND,
    Keyword::OR,
    Keyword::NOT,
    Keyword::IN,
    Keyword::BETWEEN,
    Keyword::BY,
];

/// The key words that name no column or table in PostgreSQL 16 (`catcode` `R`
/// and `T` of `pg_get_keywords()`): `SELECT user` is the session's user there.
/// Quoted, each is an ordinary name.
const NO_NAME: &str = "all analyse analyze and any array as asc asymmetric authorization binary \
both case cast check collate collation column concurrently constraint create cross \
current_catalog current_date current_role current_schema current_time current_timestamp \
current_user default deferrable desc distinct do else end except false fetch for foreign \
freeze from full grant group having ilike in initially inner intersect into is isnull join \
lateral leading left like limit localtime localtimestamp natural not notnull null offset on \
only or order outer overlaps placing primary references returning right select session_user \
similar some symmetric system_user table tablesample then to trailing true union unique user \
using variadic verbose when where window with";

/// The key words that name no output column without `AS` (`barelabel` false).
/// The syntax tree does not say whether `AS` was there, so they are refused
/// with it as well.
const NO_LABEL: &str = "array as char character create day except fetch filter for from grant \
group having hour intersect into isnull limit minute month notnull offset on order over \
overlaps precision returning second to union varying where window with within without year";

type Out<T> = Result<T, Refusal>;

fn no<T>(what: impl Into<String>) -> Out<T> {
    Err(Refusal::Unsupported(what.into()))
}

/// Refuses `what` if it is there.
fn absent(there: bool, what: &str) -> Out<()> {
    if there {
        no(what)
    } else {
        Ok(())
    }
}

/// Read one `SELECT`. `params[0]` is the value of `$1`.
///
/// Column names and literal types are the table's to judge, in
/// [`Statement::run`].
pub fn parse(text: &str, params: &[Literal]) -> Out<Statement> {
    read(text, Some(params)).map(|(statement, _)| statement)
}

/// Read one `SELECT` whose parameters have no values yet.
pub fn prepare(text: &str) -> Out<Prepared> {
    let (shape, parameters) = read(text, None)?;
    let text = text.to_owned();
    Ok(Prepared {
        text,
        shape,
        parameters,
    })
}

/// The statement, and what its parameters are compared with, in text order. Without
/// values, a parameter stands as 0.
fn read(text: &str, params: Option<&[Literal]>) -> Out<(Statement, Vec<Compared>)> {
    let syntax = |e: String| Refusal::Syntax(e);
    absent(text.contains('\0'), "a zero byte")?;
    let dialect = PostgreSqlDialect {};
    let tokens = Tokenizer::new(&dialect, text)
        .tokenize_with_location()
        .map_err(|e| syntax(e.to_string()))?;
    lenient(&tokens)?;
    let mut parser = Parser::new(&dialect).with_tokens_with_locations(tokens);
    while parser.consume_token(&Token::SemiColon) {}
    absent(parser.peek_token().token == Token::EOF, "an empty text")?;
    let one = parser
        .parse_statement()
        .map_err(|e| syntax(e.to_string()))?;
    // Not `parse_statements`, which drops what follows the word END.
    while parser.consume_token(&Token::SemiColon) {}
    let rest = parser.peek_token().token;
    absent(
        rest != Token::EOF,
        &format!("text after the statement: {rest}"),
    )?;
    match one {
        ast::Statement::Query(q) => query(*q, params),
        _ => no("a statement other than SELECT"),
    }
}

/// What the parser reads without saying so in the tree, and a text that would
/// take it too long or whose tree would be too deep.
fn lenient(tokens: &[TokenWithSpan]) -> Out<()> {
    let mut junctions = 0;
    let mut before = [None, None];
    // 1 after `count`, 2 after a `(` that does not follow it.
    let mut opened = 0;
    let mut word = None;
    // Per open parenthesis, whether it is one of `RETRIES`.
    let mut open: Vec<bool> = Vec::new();
    let mut retries = 0;
    // After a word of `OPENS`, up to the next AND, OR or comma.
    let mut tries = false;
    // Tokens since the last period.
    let mut since = 2;
    let words = tokens.iter().map(|t| &t.token);
    for token in words.filter(|t| !matches!(t, Token::Whitespace(_))) {
        let key = match token {
            Token::Word(w) if w.quote_style.is_none() => Some(w.keyword),
            Token::DoubleEq => return no("=="),
            // `(*)` is the argument of `count` and nothing else.
            Token::Mul if opened == 2 => return no("* in parentheses"),
            Token::LBracket => return no("["),
            Token::AtSign => return no("@"),
            Token::Period if since < 2 => return no("a name of three parts"),
            Token::LParen => {
                if let (Some(w), true) = (word, opened != 1) {
                    return no(format!("{w}(…)"));
                }
                let again = opened == 1 || std::mem::take(&mut tries);
                open.push(again);
                retries += usize::from(again);
                None
            }
            Token::Comma => {
                tries = false;
                None
            }
            Token::RParen => {
                tries = false;
                retries -= usize::from(open.pop() == Some(true));
                None
            }
            _ => None,
        };
        if let (Some(Keyword::SELECT), Some(again @ false), true) =
            (key, open.last_mut(), opened == 2)
        {
            *again = true;
            retries += 1;
        }
        absent(retries > RETRIES, "parentheses nested this deep")?;
        word = match token {
            Token::Word(w) if key.is_none_or(|k| !OPENS.contains(&k)) => Some(&w.value),
            _ => None,
        };
        since = if *token == Token::Period {
            0
        } else {
            since + 1
        };
        opened = match token {
            Token::Word(w) if w.value.eq_ignore_ascii_case("count") => 1,
            Token::LParen if opened != 1 => 2,
            _ => 0,
        };
        match key {
            Some(Keyword::AND | Keyword::OR) => {
                junctions += 1;
                tries = false;
            }
            Some(k) if OPENS.contains(&k) => tries = true,
            Some(Keyword::NULL)
                if before[1] == Some(Keyword::NOT) && before[0] != Some(Keyword::IS) =>
            {
                return no("NOT NULL without IS")
            }
            Some(Keyword::CASE) => return no("CASE"),
            // Quoted, it is a column.
            Some(Keyword::INTERVAL) => return no("INTERVAL"),
            // `count(*) FILTER AS x` loses the word.
            Some(Keyword::FILTER) => return no("FILTER"),
            _ => {}
        }
        before = [before[1], key];
    }
    absent(
        junctions > JUNCTIONS,
        &format!("more than {JUNCTIONS} AND and OR"),
    )
}

fn query(q: ast::Query, params: Option<&[Literal]>) -> Out<(Statement, Vec<Compared>)> {
    let ast::Query {
        with,
        body,
        order_by,
        limit_clause,
        fetch,
        locks,
        for_clause,
        settings,
        format_clause,
        pipe_operators,
    } = q;
    absent(with.is_some(), "WITH")?;
    absent(order_by.is_some(), "ORDER BY")?;
    absent(limit_clause.is_some() || fetch.is_some(), "LIMIT")?;
    absent(!locks.is_empty() || for_clause.is_some(), "FOR")?;
    absent(settings.is_some(), "SETTINGS")?;
    absent(format_clause.is_some(), "FORMAT")?;
    absent(!pipe_operators.is_empty(), "|>")?;
    match *body {
        SetExpr::Select(s) => select(*s, params),
        SetExpr::SetOperation { .. } => no("UNION, INTERSECT and EXCEPT"),
        _ => no("a query other than SELECT"),
    }
}

fn select(s: ast::Select, params: Option<&[Literal]>) -> Out<(Statement, Vec<Compared>)> {
    let ast::Select {
        select_token: _,
        // `/*+ … */`, a comment to PostgreSQL.
        optimizer_hints: _,
        distinct,
        select_modifiers,
        top,
        top_before_distinct: _,
        projection,
        exclude,
        into,
        from,
        lateral_views,
        prewhere,
        selection,
        connect_by,
        group_by,
        cluster_by,
        distribute_by,
        sort_by,
        having,
        named_window,
        qualify,
        window_before_qualify: _,
        value_table_mode,
        flavor,
    } = s;
    absent(distinct.is_some(), "DISTINCT")?;
    absent(into.is_some(), "SELECT INTO")?;
    absent(having.is_some(), "HAVING")?;
    absent(!named_window.is_empty(), "WINDOW")?;
    let foreign = select_modifiers.is_some()
        || top.is_some()
        || exclude.is_some()
        || !lateral_views.is_empty()
        || prewhere.is_some()
        || !connect_by.is_empty()
        || !(cluster_by.is_empty() && distribute_by.is_empty() && sort_by.is_empty())
        || qualify.is_some()
        || value_table_mode.is_some()
        || flavor != SelectFlavor::Standard;
    absent(foreign, "a clause PostgreSQL does not have")?;

    let (name, called) = source(from)?;
    let scope = Scope {
        called,
        params,
        compared: RefCell::default(),
    };
    let mut draft = table(name.clone());
    if let Some(c) = selection {
        draft = draft.where_(scope.condition(&c)?);
    }
    let shown = projection
        .into_iter()
        .map(|item| scope.shown(item))
        .collect::<Out<Vec<_>>>()?;
    absent(shown.is_empty(), "an empty select list")?;

    let output = match scope.group_key(group_by, &shown)? {
        Some(key) => {
            let items = shown.into_iter().map(|s| match s {
                Shown::Item(Item::Column { column, name }) if column == key => Ok((name, true)),
                Shown::Count(None, name) => Ok((name, false)),
                Shown::Count(Some(_), _) => no("count(column) per group"),
                Shown::Item(_) => no("a column that is not grouped by"),
            });
            Output::Groups {
                items: items.collect::<Out<_>>()?,
                key,
            }
        }
        None if shown.iter().all(|s| matches!(s, Shown::Item(_))) => {
            let items = shown.into_iter().filter_map(|s| match s {
                Shown::Item(item) => Some(item),
                Shown::Count(..) => None,
            });
            Output::Rows(items.collect())
        }
        None => {
            let mut counts = Vec::new();
            for s in shown {
                match s {
                    Shown::Count(of, name) => counts.push((of, name)),
                    Shown::Item(_) => return no("a column beside count() without GROUP BY"),
                }
            }
            let of = counts[0].0.clone();
            absent(
                counts.iter().any(|(other, _)| *other != of),
                "two different counts in one statement",
            )?;
            draft = match of {
                Some(column) => draft.count_of(&column),
                None => draft.count(),
            };
            Output::Count(counts.into_iter().map(|(_, name)| name).collect())
        }
    };
    let statement = Statement {
        table: name,
        draft,
        output,
    };
    Ok((statement, scope.compared.into_inner()))
}

/// The one table: its name, and what columns may be qualified with.
fn source(from: Vec<TableWithJoins>) -> Out<(String, String)> {
    let mut from = from.into_iter();
    let (Some(TableWithJoins { relation, joins }), None) = (from.next(), from.next()) else {
        return no("no table, or more than one");
    };
    absent(!joins.is_empty(), "JOIN")?;
    let TableFactor::Table {
        name,
        alias,
        args,
        with_hints,
        version,
        with_ordinality,
        partitions,
        json_path,
        sample,
        index_hints,
    } = relation
    else {
        return no("FROM something other than a table");
    };
    absent(sample.is_some(), "TABLESAMPLE")?;
    let more = args.is_some()
        || !with_hints.is_empty()
        || version.is_some()
        || with_ordinality
        || !partitions.is_empty()
        || json_path.is_some()
        || !index_hints.is_empty();
    absent(more, "FROM something other than a table")?;
    let name = single(&name)?;
    let called = match alias {
        None => name.clone(),
        Some(TableAlias {
            explicit: _,
            name,
            columns,
            at,
        }) => {
            absent(!columns.is_empty() || at.is_some(), "column aliases")?;
            named(&name)?
        }
    };
    Ok((name, called))
}

fn single(name: &ObjectName) -> Out<String> {
    match name.0.as_slice() {
        [ObjectNamePart::Identifier(i)] => named(i),
        _ => no("a qualified name"),
    }
}

/// A name as PostgreSQL stores it: folded unless quoted.
fn fold(i: &Ident) -> Out<String> {
    let name = match i.quote_style {
        None => i.value.to_ascii_lowercase(),
        Some('"') => i.value.clone(),
        Some(_) => return no("a name not quoted with \""),
    };
    absent(
        name.is_empty() || name.len() > 63,
        "a name of 0 or over 63 bytes",
    )?;
    Ok(name)
}

/// [`fold`], refusing an unquoted word of `words`.
fn unless(i: &Ident, words: &str) -> Out<String> {
    let name = fold(i)?;
    let word = i.quote_style.is_none() && words.split(' ').any(|w| w == name);
    absent(word, &format!("the key word {name} as an unquoted name"))?;
    Ok(name)
}

/// The name of a column or a table.
fn named(i: &Ident) -> Out<String> {
    unless(i, NO_NAME)
}

/// One entry of the select list.
enum Shown {
    Item(Item),
    /// `count(*)` or `count(column)`, and its name.
    Count(Option<String>, String),
}

struct Scope<'p> {
    called: String,
    params: Option<&'p [Literal]>,
    /// The tests with a parameter, in text order.
    compared: RefCell<Vec<Compared>>,
}

/// One side of a comparison.
enum Side {
    Column(String),
    /// With `n` when it is `$n`.
    Value(Literal, Option<usize>),
}

impl Scope<'_> {
    fn column(&self, e: &Expr) -> Out<Option<String>> {
        match e {
            Expr::Nested(e) => self.column(e),
            Expr::Identifier(i) => named(i).map(Some),
            Expr::CompoundIdentifier(parts) => match parts.as_slice() {
                [t, c] if named(t)? == self.called => fold(c).map(Some),
                _ => no("a name of another table"),
            },
            _ => Ok(None),
        }
    }

    fn side(&self, e: &Expr) -> Out<Side> {
        if let Some(column) = self.column(e)? {
            return Ok(Side::Column(column));
        }
        let (e, sign) = match e {
            Expr::UnaryOp {
                op: UnaryOperator::Minus,
                expr,
            } => (expr.as_ref(), "-"),
            e => (e, ""),
        };
        let value = match e {
            Expr::Nested(e) if sign.is_empty() => return self.side(e),
            Expr::Value(v) => &v.value,
            _ => return no(format!("the expression {e}")),
        };
        let mut parameter = None;
        let literal = match value {
            Value::Number(n, false) => match format!("{sign}{n}").parse() {
                Ok(n) => Literal::Int(n),
                Err(_) => return no(format!("the number {n}")),
            },
            _ if !sign.is_empty() => return no(format!("the expression -{e}")),
            Value::SingleQuotedString(s) => Literal::Text(s.clone()),
            Value::Boolean(b) => Literal::Bool(*b),
            Value::Null => return no("NULL outside of IS [NOT] NULL"),
            Value::Placeholder(p) => {
                let n = p.strip_prefix('$').and_then(|n| n.parse::<usize>().ok());
                let Some(n) = n.filter(|n| *n > 0) else {
                    return no(format!("the parameter {p}"));
                };
                parameter = Some(n);
                match self.params {
                    None => Literal::Int(0),
                    Some(given) => {
                        let given = given.get(n - 1);
                        given.cloned().ok_or(Refusal::MissingParameter(n))?
                    }
                }
            }
            _ => return no(format!("the literal {e}")),
        };
        Ok(Side::Value(literal, parameter))
    }

    /// `column <op> value`.
    fn test(&self, column: &str, op: Op, value: Literal, parameter: Option<usize>) -> Predicate {
        self.met(column, vec![parameter]);
        Predicate::cmp(column, op, value)
    }

    fn met(&self, column: &str, with: Vec<Option<usize>>) {
        if with.iter().any(Option::is_some) {
            let column = column.to_owned();
            self.compared.borrow_mut().push(Compared { column, with });
        }
    }

    fn compare(&self, left: &Expr, op: Op, right: &Expr) -> Out<Predicate> {
        Ok(match (self.side(left)?, self.side(right)?) {
            (Side::Column(a), Side::Column(b)) => Predicate::cmp_field(&a, op, &b),
            (Side::Column(a), Side::Value(v, n)) => self.test(&a, op, v, n),
            (Side::Value(v, n), Side::Column(a)) => {
                let turned = match op {
                    Op::Lt => Op::Gt,
                    Op::Le => Op::Ge,
                    Op::Gt => Op::Lt,
                    Op::Ge => Op::Le,
                    same => same,
                };
                self.test(&a, turned, v, n)
            }
            (Side::Value(..), Side::Value(..)) => return no("a comparison without a column"),
        })
    }

    fn condition(&self, e: &Expr) -> Out<Predicate> {
        let not = |yes: bool, p: Predicate| if yes { p.negate() } else { p };
        Ok(match e {
            Expr::Nested(e) => self.condition(e)?,
            Expr::UnaryOp {
                op: UnaryOperator::Not,
                expr,
            } => self.condition(expr)?.negate(),
            Expr::BinaryOp { left, op, right } => {
                let op = match op {
                    BinaryOperator::And | BinaryOperator::Or => return self.junction(e, op),
                    BinaryOperator::Eq => Op::Eq,
                    BinaryOperator::NotEq => Op::Ne,
                    BinaryOperator::Lt => Op::Lt,
                    BinaryOperator::LtEq => Op::Le,
                    BinaryOperator::Gt => Op::Gt,
                    BinaryOperator::GtEq => Op::Ge,
                    op => return no(format!("the operator {op}")),
                };
                self.compare(left, op, right)?
            }
            Expr::IsNull(e) => Predicate::is_null(&self.tested(e)?),
            Expr::IsNotNull(e) => Predicate::is_not_null(&self.tested(e)?),
            Expr::InList {
                expr,
                list,
                negated,
            } => {
                let column = self.tested(expr)?;
                let mut with = Vec::new();
                let any = list.iter().map(|e| match self.side(e)? {
                    Side::Value(v, n) => {
                        with.push(n);
                        Ok(Predicate::cmp(&column, Op::Eq, v))
                    }
                    Side::Column(c) => Ok(Predicate::cmp_field(&column, Op::Eq, &c)),
                });
                let any = any.collect::<Out<Vec<_>>>()?;
                self.met(&column, with);
                match Predicate::any(any) {
                    Some(p) => not(*negated, p),
                    None => return no("an empty IN list"),
                }
            }
            Expr::Between {
                expr,
                negated,
                low,
                high,
            } => not(
                *negated,
                self.compare(expr, Op::Ge, low)?
                    .and(self.compare(expr, Op::Le, high)?),
            ),
            Expr::Like {
                negated,
                any: false,
                expr,
                pattern,
                escape_char: None,
            } => {
                let column = self.tested(expr)?;
                match self.side(pattern)? {
                    Side::Value(p, n) => not(*negated, self.test(&column, Op::Like, p, n)),
                    Side::Column(_) => return no("LIKE a column"),
                }
            }
            e => match self.column(e)? {
                // A boolean column; one of another type refuses the literal.
                Some(c) => Predicate::cmp(&c, Op::Eq, true),
                None => return no(format!("the condition {e}")),
            },
        })
    }

    /// The parts of one chain, flat. The parser leans it to the left.
    fn junction(&self, mut e: &Expr, of: &BinaryOperator) -> Out<Predicate> {
        let mut parts = Vec::new();
        while let Expr::BinaryOp { left, op, right } = e {
            if op != of {
                break;
            }
            parts.push(right.as_ref());
            e = left;
        }
        parts.push(e);
        let parts = parts.into_iter().rev().map(|e| self.condition(e));
        let parts = parts.collect::<Out<Vec<_>>>()?;
        let all = match of {
            BinaryOperator::And => Predicate::all(parts),
            _ => Predicate::any(parts),
        };
        all.ok_or_else(|| Refusal::Unsupported("an empty condition".to_owned()))
    }

    /// The column a test is about.
    fn tested(&self, e: &Expr) -> Out<String> {
        match self.column(e)? {
            Some(column) => Ok(column),
            None => no(format!("a test of the expression {e}")),
        }
    }

    fn shown(&self, item: SelectItem) -> Out<Shown> {
        let (e, alias) = match item {
            SelectItem::UnnamedExpr(e) => (e, None),
            SelectItem::ExprWithAlias { expr, alias } => (expr, Some(unless(&alias, NO_LABEL)?)),
            SelectItem::Wildcard(WildcardAdditionalOptions {
                wildcard_token: _,
                opt_ilike: None,
                opt_exclude: None,
                opt_except: None,
                opt_replace: None,
                opt_rename: None,
                opt_alias: None,
            }) => return Ok(Shown::Item(Item::All)),
            _ => return no("this form of the select list"),
        };
        if let Some(column) = self.column(&e)? {
            let name = alias.unwrap_or_else(|| column.clone());
            return Ok(Shown::Item(Item::Column { column, name }));
        }
        let Expr::Function(f) = &e else {
            return no(format!("the expression {e} in the select list"));
        };
        let of = self.count(f)?;
        Ok(Shown::Count(
            of,
            alias.unwrap_or_else(|| "count".to_owned()),
        ))
    }

    /// The column of `count(column)`, or none for `count(*)`.
    fn count(&self, f: &ast::Function) -> Out<Option<String>> {
        let ast::Function {
            name,
            uses_odbc_syntax: false,
            parameters: FunctionArguments::None,
            args: FunctionArguments::List(args),
            filter: None,
            null_treatment: None,
            over: None,
            within_group,
        } = f
        else {
            return no(format!("the function call {f}"));
        };
        let plain = within_group.is_empty()
            && args.duplicate_treatment.is_none()
            && args.clauses.is_empty();
        if !plain || single(name)? != "count" {
            return no(format!("the function call {f}"));
        }
        match args.args.as_slice() {
            [FunctionArg::Unnamed(FunctionArgExpr::Wildcard)] => Ok(None),
            [FunctionArg::Unnamed(FunctionArgExpr::Expr(e))] => self.tested(e).map(Some),
            _ => no(format!("the function call {f}")),
        }
    }

    /// The column after `GROUP BY`, also when it is a place in the list.
    fn group_key(&self, group_by: GroupByExpr, shown: &[Shown]) -> Out<Option<String>> {
        let GroupByExpr::Expressions(by, modifiers) = group_by else {
            return no("GROUP BY ALL");
        };
        absent(!modifiers.is_empty(), "GROUP BY with a modifier")?;
        let e = match by.as_slice() {
            [] => return Ok(None),
            [e] => e,
            _ => return no("GROUP BY more than one column"),
        };
        if let Some(column) = self.column(e)? {
            return Ok(Some(column));
        }
        let place = match e {
            Expr::Value(v) => match &v.value {
                Value::Number(n, false) => n.parse::<usize>().ok(),
                _ => None,
            },
            _ => None,
        };
        match place.and_then(|n| shown.get(n.checked_sub(1)?)) {
            Some(Shown::Item(Item::Column { column, .. })) => Ok(Some(column.clone())),
            _ => no(format!("GROUP BY {e}")),
        }
    }
}

//! Behaviour of functions which are not allowed to do something, or are not correct.

use ballista_monty::{factory::MontyFunctionFactory, udf::MontyUDF};
use datafusion::{
    arrow::{
        array::{Array, ArrayRef, AsArray, Float64Array, RecordBatch},
        datatypes::{DataType, Float64Type},
        util::display::array_value_to_string,
    },
    error::Result,
    logical_expr::ScalarUDF,
    prelude::SessionContext,
};
use std::sync::Arc;
use std::time::{Duration, Instant};

fn context() -> Result<SessionContext> {
    let ctx = SessionContext::new().with_function_factory(Arc::new(MontyFunctionFactory::default()));
    let a: ArrayRef = Arc::new(Float64Array::from(vec![1.0, 2.0, 3.0]));
    ctx.register_batch("t", RecordBatch::try_from_iter(vec![("a", a)])?)?;
    Ok(ctx)
}

/// calls `f`, defined in the code, with column `a`
async fn call(code: &str) -> Result<ArrayRef> {
    let ctx = context()?;
    ctx.register_udf(ScalarUDF::from(MontyUDF::from_code("f", code)?));
    let result = ctx.sql("select f(a) from t").await?.collect().await?;
    Ok(result[0].column(0).clone())
}

async fn call_error(code: &str) -> String {
    call(code).await.expect_err("function should fail").to_string()
}

async fn assert_sandbox_works() {
    let result = call("def f(a):\n    return a").await.unwrap();
    assert_eq!(result.as_primitive::<Float64Type>().values(), &[1.0, 2.0, 3.0]);
}

#[tokio::test]
async fn should_not_access_files() {
    let file = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml");
    let error = call_error(&format!("def f(a):\n    open('{file}').read()\n    return a")).await;
    assert!(error.contains("PermissionError"), "{error}");

    let error = call_error("def f(a):\n    open('/tmp/monty_should_not_write', 'w')\n    return a").await;
    assert!(error.contains("PermissionError"), "{error}");
    assert!(!std::path::Path::new("/tmp/monty_should_not_write").exists());
}

#[tokio::test]
async fn should_not_access_environment() {
    // `PATH` is always set for this process
    let error = call_error("import os\ndef f(a):\n    raise ValueError(repr(os.getenv('PATH')))").await;
    let path = std::env::var("PATH").unwrap();
    assert!(!error.contains(&path), "{error}");
}

#[tokio::test]
async fn should_not_import_other_modules() {
    for module in ["socket", "subprocess", "ctypes", "numpy", "pyarrow.parquet"] {
        let error = call_error(&format!("import {module}\ndef f(a):\n    return a")).await;
        assert!(error.contains("ModuleNotFoundError"), "{module}: {error}");
    }
}

#[tokio::test]
async fn should_stop_infinite_loop() {
    let start = Instant::now();
    let error = call_error("def f(a):\n    while True:\n        pass").await;
    assert!(error.contains("time limit exceeded"), "{error}");
    assert!(start.elapsed() < Duration::from_secs(25));
    assert_sandbox_works().await;
}

/// Interpreter shares the stack with this process, overflow would kill it.
#[tokio::test]
async fn should_survive_deep_recursion() {
    for body in [
        "return f(a)",
        "return sorted([a, a], key=f)",
        "return list(map(f, [a]))",
        "return max([a, a], key=lambda x: f(x))",
        "return [f(x) for x in [a]]",
    ] {
        let error = call_error(&format!("def f(a):\n    {body}")).await;
        assert!(error.contains("RecursionError"), "{body}: {error}");
    }

    for class in [
        "def __repr__(self): return repr(self)",
        "def __eq__(self, other): return self == other",
        "def __hash__(self): return hash(self)",
        "def __getattr__(self, name): return getattr(self, name + 'x')",
    ] {
        let code =
            format!("class C:\n    {class}\ndef f(a):\n    c = C()\n    return (repr(c), c == C(), hash(c), c.x)");
        // some of these are handled without recursion, it's important to get here
        call_error(&code).await;
    }

    // nested values
    for nest in ["x = [x]", "x = (x,)", "x = {'a': x}"] {
        for (import, usage) in [
            ("", "repr(x)"),
            ("", "x == x"),
            ("import json", "json.dumps(x)"),
            ("import copy", "copy.deepcopy(x)"),
            ("", "x"),
        ] {
            let code = format!(
                "{import}\ndef f(a):\n    x = 1\n    for _ in range(100000):\n        {nest}\n    return {usage}"
            );
            call_error(&code).await;
        }
    }

    // nested code
    for (open, close) in [("(", ")"), ("[", "]"), ("-", ""), ("lambda: ", "")] {
        let code = format!("def f(a):\n    return {}1{}", open.repeat(50_000), close.repeat(50_000));
        if MontyUDF::from_code("f", &code).is_ok() {
            call_error(&code).await;
        }
    }
    assert_sandbox_works().await;
}

#[tokio::test]
async fn should_limit_printing() {
    let error = call_error("def f(a):\n    while True:\n        print('x' * 1000)").await;
    assert!(error.contains("MemoryError"), "{error}");
}

#[tokio::test]
async fn should_not_sleep() {
    let start = Instant::now();
    call_error("import time\ndef f(a):\n    time.sleep(5)\n    return a").await;
    assert!(start.elapsed() < Duration::from_secs(3));
}

#[tokio::test]
async fn should_not_support_async() {
    let error = call_error("async def f(a):\n    return a").await;
    assert!(error.contains("has to return an Array"), "{error}");
}

#[tokio::test]
async fn should_limit_number_of_kernel_calls() {
    let error =
        call_error("import pyarrow.compute as pc\ndef f(a):\n    while True:\n        a = pc.add(a, 1.0)").await;
    assert!(error.contains("host calls exceeded"), "{error}");
    // can't be ignored by the function
    let error = call_error("import pyarrow.compute as pc\ndef f(a):\n    while True:\n        try:\n            pc.add(a, 1.0)\n        except BaseException:\n            pass").await;
    assert!(error.contains("host calls exceeded"), "{error}");
    assert_sandbox_works().await;
}

#[tokio::test]
async fn should_not_share_state_between_calls() {
    call("import math\nmath.leaked = 1\nleaked = 1\ndef f(a):\n    return a")
        .await
        .ok();
    let error = call_error("def f(a):\n    return leaked").await;
    assert!(error.contains("NameError"), "{error}");
}

#[tokio::test]
async fn should_report_python_errors() {
    let error = call_error("def f(a):\n    raise ValueError('something is wrong')").await;
    assert!(error.contains("something is wrong"), "{error}");
    let error = call_error("def g(a):\n    return a").await;
    assert!(error.contains("name 'f' is not defined"), "{error}");
    let error = call_error("def f(a):\n    return a.unknown()").await;
    assert!(error.contains("AttributeError"), "{error}");
}

#[tokio::test]
async fn should_check_result() {
    let error = call_error("def f(a):\n    return 1.0").await;
    assert!(
        error.contains("has to return an Array or a list, but it returned 'float'"),
        "{error}"
    );
    let error = call_error("import pyarrow.compute as pc\ndef f(a):\n    return pc.is_null(a)").await;
    assert!(
        error.contains("declared to return Float64, but it returned Boolean"),
        "{error}"
    );
}

#[tokio::test]
async fn should_check_definition() {
    let error = MontyUDF::from_code("f", "def f(a:\n  return").unwrap_err().to_string();
    assert!(error.contains("can't be compiled"), "{error}");

    for name in ["f(); g", "class", "a.b", ""] {
        let error = MontyUDF::from_code(name, "").unwrap_err().to_string();
        assert!(error.contains("not a valid python function name"), "{name}: {error}");
    }
}

#[tokio::test]
async fn should_check_create_function() -> Result<()> {
    let ctx = context()?;
    for (sql, expected) in [
        (
            "CREATE FUNCTION f(DOUBLE) RETURNS DOUBLE LANGUAGE JAVA AS 'x'",
            "language",
        ),
        ("CREATE FUNCTION f(DOUBLE) RETURNS DOUBLE AS 'x'", "language"),
        ("CREATE FUNCTION f(DOUBLE) LANGUAGE PYTHON AS 'x'", "return type"),
        ("CREATE FUNCTION f(DOUBLE) RETURNS DOUBLE LANGUAGE PYTHON", "definition"),
        (
            "CREATE FUNCTION f(DOUBLE) RETURNS DOUBLE LANGUAGE PYTHON AS 'def f('",
            "compiled",
        ),
    ] {
        let error = match ctx.sql(sql).await {
            Ok(df) => df.collect().await.map(|_| ()).expect_err(sql),
            Err(e) => e,
        };
        assert!(error.to_string().contains(expected), "{sql}: {error}");
    }
    Ok(())
}

#[tokio::test]
async fn should_handle_scalars_and_multiple_arguments() -> Result<()> {
    let ctx = context()?;
    let code = "import pyarrow.compute as pc\ndef f(a, b):\n    return pc.add(a, b)";
    let types = vec![DataType::Float64, DataType::Float64];
    ctx.register_udf(ScalarUDF::from(MontyUDF::from_code_with_types(
        "f",
        code,
        types,
        DataType::Float64,
    )?));

    for (sql, expected) in [
        ("select f(a, a) from t", vec![2.0, 4.0, 6.0]),
        ("select f(a, 1) from t", vec![2.0, 3.0, 4.0]),
        ("select f(1, 2) from t", vec![3.0, 3.0, 3.0]),
        ("select f(1, 2)", vec![3.0]),
        ("select f(a, a) from t where a > 100", vec![]),
    ] {
        let result = ctx.sql(sql).await?.collect().await?;
        let values: Vec<f64> = result
            .iter()
            .flat_map(|b| b.column(0).as_primitive::<Float64Type>().values().to_vec())
            .collect();
        assert_eq!(expected, values, "{sql}");
    }

    let result = ctx.sql("select f(null, a) from t").await?.collect().await?;
    assert_eq!(3, result[0].column(0).null_count());
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn should_run_concurrently() {
    let calls = (0..64).map(|_| tokio::spawn(assert_sandbox_works()));
    for call in calls.collect::<Vec<_>>() {
        call.await.unwrap();
    }
}

/// Creates function `f` and returns values of the first column of the query result.
/// Table `v` has a column for each of the common types, and a null in the second row.
async fn query(definition: &str, code: &str, sql: &str) -> Result<Vec<String>> {
    let ctx = context()?;
    ctx.sql(
        "CREATE TABLE v AS SELECT * FROM (VALUES
            (1, 1.5, 'one, two', DATE '2024-02-29', TIMESTAMP '2024-02-29T10:20:30', [1, 2]),
            (2, NULL, NULL, NULL, NULL, NULL),
            (3, 95.0, 'three', DATE '1969-12-31', TIMESTAMP '1969-12-31T00:00:00', [3])
        ) AS t(i, d, s, day, ts, l)",
    )
    .await?
    .collect()
    .await?;
    ctx.sql(&format!("CREATE FUNCTION f{definition} LANGUAGE PYTHON AS $${code}$$"))
        .await?
        .collect()
        .await?;
    let mut values = vec![];
    for batch in ctx.sql(sql).await?.collect().await? {
        for row in 0..batch.num_rows() {
            values.push(array_value_to_string(batch.column(0), row)?);
        }
    }
    Ok(values)
}

#[tokio::test]
async fn should_call_row_functions() -> Result<()> {
    const ROW: &str = "from ballista_udf import row_udf\n@row_udf\n";
    const ALL_ROWS: &str = "from ballista_udf import row_udf\n@row_udf(skip_nulls=False)\n";
    for (definition, decorator, code, call, expected) in [
        (
            "(DOUBLE) RETURNS VARCHAR",
            ROW,
            "def f(x):\n    return 'A' if x > 90 else 'B'",
            "f(d)",
            ["B", "", "A"],
        ),
        (
            "(DOUBLE) RETURNS VARCHAR",
            ALL_ROWS,
            "def f(x):\n    return repr(x)",
            "f(d)",
            ["1.5", "None", "95.0"],
        ),
        (
            "(BIGINT, DOUBLE) RETURNS DOUBLE",
            ROW,
            "def f(a, b):\n    return a + b",
            "f(i, d)",
            ["2.5", "", "98.0"],
        ),
        (
            "(BIGINT, DOUBLE) RETURNS BOOLEAN",
            ALL_ROWS,
            "def f(a, b):\n    return b is None",
            "f(i, d)",
            ["false", "true", "false"],
        ),
        (
            "(BIGINT, BIGINT) RETURNS BIGINT",
            ROW,
            "def f(a, b):\n    return a * b",
            "f(i, 10)",
            ["10", "20", "30"],
        ),
        (
            "(BIGINT, BIGINT) RETURNS BIGINT",
            ROW,
            "def f(a, b):\n    return a * b",
            "f(i, NULL)",
            ["", "", ""],
        ),
        (
            "(BIGINT) RETURNS BIGINT",
            ROW,
            "def f(a):\n    return a",
            "f(5)",
            ["5", "5", "5"],
        ),
        // the name refers to the decorated function
        (
            "(BIGINT) RETURNS BIGINT",
            ROW,
            "def f(n):\n    return 1 if n <= 1 else n * f(n - 1)",
            "f(i)",
            ["1", "2", "6"],
        ),
        (
            "(VARCHAR) RETURNS VARCHAR",
            ROW,
            "def f(s):\n    return s.split(', ')[-1]",
            "f(s)",
            ["two", "", "three"],
        ),
        (
            "(DATE) RETURNS DATE",
            ROW,
            "def f(d):\n    return d.replace(day=1)",
            "f(day)",
            ["2024-02-01", "", "1969-12-01"],
        ),
        (
            "(TIMESTAMP) RETURNS TIMESTAMP",
            "from datetime import timedelta\nfrom ballista_udf import row_udf\n@row_udf\n",
            "def f(t):\n    return t + timedelta(hours=1)",
            "f(ts)",
            ["2024-02-29T11:20:30", "", "1969-12-31T01:00:00"],
        ),
        (
            "(BIGINT[]) RETURNS BIGINT",
            ROW,
            "def f(l):\n    return sum(l)",
            "f(l)",
            ["3", "", "3"],
        ),
        (
            "(BIGINT) RETURNS BIGINT[]",
            ROW,
            "def f(n):\n    return [n] * n",
            "f(i)",
            ["[1]", "[2, 2]", "[3, 3, 3]"],
        ),
        // called from a function which works with arrays
        (
            "(DOUBLE) RETURNS DOUBLE",
            "import pyarrow.compute as pc\nfrom ballista_udf import row_udf\n@row_udf\ndef half(x):\n    return x / 2\n",
            "def f(a):\n    return pc.add(half(a), 1)",
            "f(d)",
            ["1.75", "", "48.5"],
        ),
    ] {
        let code = format!("{decorator}{code}");
        let result = query(definition, &code, &format!("SELECT {call} FROM v ORDER BY i")).await;
        assert_eq!(expected.to_vec(), result?, "{code}");
    }
    Ok(())
}

#[tokio::test]
async fn should_call_functions_without_arguments() -> Result<()> {
    for code in [
        "def f():\n    return 42",
        "from ballista_udf import row_udf\n@row_udf\ndef f():\n    return 42",
        "import pyarrow as pa\ndef f():\n    return pa.array([42])",
    ] {
        assert_eq!(
            vec!["42"; 3],
            query("() RETURNS BIGINT", code, "SELECT f() FROM v").await?
        );
    }
    Ok(())
}

#[tokio::test]
async fn should_use_arrays() -> Result<()> {
    const IMPORT: &str = "import pyarrow as pa\nimport pyarrow.compute as pc\n";
    for (definition, code, call, expected) in [
        (
            "(DOUBLE) RETURNS DOUBLE",
            "[None if v is None else v * 2 for v in a.to_pylist()]",
            "f(d)",
            ["3.0", "", "190.0"],
        ),
        (
            "(DOUBLE) RETURNS DOUBLE",
            "pa.array([1, None, 3], type='double')",
            "f(d)",
            ["1.0", "", "3.0"],
        ),
        (
            "(DOUBLE) RETURNS BIGINT",
            "[a.length, a.null_count, None]",
            "f(d)",
            ["3", "1", ""],
        ),
        (
            "(DOUBLE) RETURNS VARCHAR",
            "[a.type] * 3",
            "f(d)",
            ["Float64", "Float64", "Float64"],
        ),
        (
            "(DOUBLE) RETURNS DOUBLE",
            "a.fill_null(0)",
            "f(d)",
            ["1.5", "0.0", "95.0"],
        ),
        (
            "(DOUBLE) RETURNS DOUBLE",
            "a.fill_null(fill_value=0)",
            "f(d)",
            ["1.5", "0.0", "95.0"],
        ),
        (
            "(DOUBLE) RETURNS BOOLEAN",
            "a.is_null()",
            "f(d)",
            ["false", "true", "false"],
        ),
        (
            "(DOUBLE) RETURNS BIGINT",
            "pc.floor(a).cast('int64')",
            "f(d)",
            ["1", "", "95"],
        ),
        (
            "(DOUBLE) RETURNS BOOLEAN",
            "pc.is_in(a, [95.0, None])",
            "f(d)",
            ["false", "true", "true"],
        ),
        (
            "(DOUBLE) RETURNS DOUBLE",
            "pc.add(a, [1, 2, 3])",
            "f(d)",
            ["2.5", "", "98.0"],
        ),
        // python strings are `Utf8`, and `VARCHAR` is `Utf8View`
        (
            "(DOUBLE) RETURNS VARCHAR",
            "pc.if_else(pc.greater(a, 90), 'A', 'B')",
            "f(d)",
            ["B", "", "A"],
        ),
        (
            "(VARCHAR) RETURNS VARCHAR",
            "pc.utf8_upper(a)",
            "f(s)",
            ["ONE, TWO", "", "THREE"],
        ),
        ("(VARCHAR) RETURNS INT", "pc.utf8_length(a)", "f(s)", ["8", "", "5"]),
        // elements are not compared, only attributes are, which is documented as a pitfall
        (
            "(DOUBLE) RETURNS BOOLEAN",
            "[a == pc.add(a, 1)] * 3",
            "f(d)",
            ["true", "true", "true"],
        ),
        ("(DATE) RETURNS BIGINT", "pc.year(a)", "f(day)", ["2024", "", "1969"]),
    ] {
        let code = format!("{IMPORT}def f(a):\n    return {code}");
        let result = query(definition, &code, &format!("SELECT {call} FROM v ORDER BY i")).await;
        assert_eq!(expected.to_vec(), result?, "{code}");
    }
    Ok(())
}

#[tokio::test]
async fn should_reject_invalid_values() {
    for (code, expected) in [
        ("return [1.0]", "returned 1 rows, expected 3"),
        ("return [1.0, 'a', 2.0]", "can't convert 'str' to Float64"),
        ("return [a, a, a]", "can't convert 'Array' to Float64"),
        ("return pa.array(5)", "expects a list, got 'int'"),
        ("return pa.array([1], type=5)", "expects type to be a string"),
        ("return pa.array([[1]])", "can't be inferred"),
        ("return pc.add(a, {})", "add(): type 'dict' is not supported"),
        ("return pc.add(a, y=1, z=2)", "unexpected keyword argument 'z'"),
        ("return a.fill_null()", "missing required argument: 'fill_value'"),
        ("return a.missing", "AttributeError"),
        ("return a.add(1)", "'Array' object has no attribute 'add'"),
        ("return pa.Array()", "AttributeError"),
        // operators are not supported
        ("return a * 2", "TypeError"),
        ("return a > 2", "TypeError"),
        ("return len(a)", "TypeError"),
    ] {
        let error = call_error(&format!(
            "import pyarrow as pa\nimport pyarrow.compute as pc\ndef f(a):\n    {code}"
        ))
        .await;
        assert!(error.contains(expected), "{code}: {error}");
    }

    let error = call_error("from ballista_udf import row_udf\n@row_udf\ndef f(a):\n    return 'x'").await;
    assert!(error.contains("can't convert 'str' to Float64"), "{error}");
    let error =
        call_error("from ballista_udf import row_udf\n@row_udf\ndef f(a):\n    raise ValueError('bad row')").await;
    assert!(error.contains("bad row"), "{error}");
}

/// Conversion of nested values happens in this process, overflow of the stack would kill it.
#[tokio::test]
async fn should_survive_deeply_nested_values() {
    for (setup, usage) in [
        ("x = [x]", "pa.array(x)"),
        ("x = [x]", "pa.array([x], type='List(List(List(Int64)))')"),
        ("x = [x]", "pc.add(a, x)"),
        ("x = [x]", "pc.is_in(a, value_set=x)"),
        ("x = [x]", "a.fill_null(x)"),
        ("x = [x]", "[x, x, x]"),
        ("x = (x,)", "(x, x, x)"),
    ] {
        call_error(&format!(
            "import pyarrow as pa\nimport pyarrow.compute as pc\ndef f(a):\n    x = 1\n    for _ in range(100000):\n        {setup}\n    return {usage}"
        ))
        .await;
    }
    for usage in ["pa.array([], type='List(' * 100000)", "a.cast('List(' * 100000)"] {
        let error = call_error(&format!("import pyarrow as pa\ndef f(a):\n    return {usage}")).await;
        assert!(error.contains("too long"), "{error}");
    }
    assert_sandbox_works().await;
}

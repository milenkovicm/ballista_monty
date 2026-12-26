# Ballista (Datafusion) Sandboxed Python UDF Support

Make [Datafusion Ballista](https://github.com/apache/datafusion-ballista) support scalar functions written in python, executed in the [Monty](https://github.com/pydantic/monty) sandbox.

Functions are shipped to executors as source code, and run in an interpreter which gives them no access to files, network or environment of the executor. CPython is not needed.

> [!WARNING]
> This is a vibe-coded solution built as a proof of concept. It has not been fully reviewed, so use it with caution.
>

## Why Monty

Running python functions on a cluster usually means installing CPython on every executor, keeping its version and packages in sync with clients, and letting functions do anything the executor process can. Monty is a python interpreter written in rust, compiled into the executor, so there is no python environment to install or maintain. Functions can only use what the executor explicitly provides, and their running time is limited, so an endless loop fails the query rather than blocking the executor. As the interpreter is [cheap to start](https://pydantic.dev/docs/monty/), each batch gets a new one, and functions can't leave state behind for each other. The price is that only a subset of python is supported, without packages like `numpy` or `pandas`, and that the sandbox has [limits](#limits) you should know about before running code you do not trust.

## Environment Setup

There is nothing to install, the interpreter is a rust library. Start [scheduler](examples/scheduler.rs) and [executor](examples/executor.rs):

```bash
cargo run --example scheduler
cargo run --example executor
```

## Defining Function in Rust

[Rust client](examples/client_df.rs) can wrap and execute a python script:

```rust
let ctx = SessionContext::remote_with_state("df://localhost:50050", state).await?;

let code = r#"
import pyarrow.compute as pc

conversation_rate_multiplier = 0.62137119

def to_miles(km_data):    
    return pc.multiply(km_data, conversation_rate_multiplier)    
"#;

let udf = MontyUDF::from_code("to_miles", code).expect("udf created");
let udf = ScalarUDF::from(udf);

ctx.read_parquet("./data/alltypes.parquet", ParquetReadOptions::default())
    .await?
    .select(vec![col("double_col"), udf.call(vec![col("double_col")])])?
    .show()
    .await?;

```

should produce:

```text
+------------+------------------------------+
| double_col | to_miles(?table?.double_col) |
+------------+------------------------------+
| 0.0        | 0.0                          |
| 10.1       | 6.275849019                  |
| 0.0        | 0.0                          |
| 10.1       | 6.275849019                  |
| 0.0        | 0.0                          |
| 10.1       | 6.275849019                  |
| 0.0        | 0.0                          |
| 10.1       | 6.275849019                  |
+------------+------------------------------+
```

## Defining SQL Function

[SQL client](examples/client_sql.rs) creates the same function with a `CREATE FUNCTION` statement:

```rust
let config = SessionConfig::new_with_ballista()
    .with_ballista_logical_extension_codec(Arc::new(MontyLogicalCodec::default()))
    .with_target_partitions(4);

let state = SessionStateBuilder::new()
    .with_config(config)
    .with_default_features()
    .build();

let ctx = SessionContext::remote_with_state("df://localhost:50050", state)
    .await?
    .with_function_factory(Arc::new(MontyFunctionFactory::default()));

let sql = r#"
CREATE FUNCTION to_miles(DOUBLE)
RETURNS DOUBLE
LANGUAGE PYTHON
AS '
import pyarrow.compute as pc

conversation_rate_multiplier = 0.62137119

def to_miles(km_data):
    return pc.multiply(km_data, conversation_rate_multiplier)
'
"#;

ctx.sql(sql).await?.show().await?;

ctx.register_parquet("t", "./data/alltypes.parquet", ParquetReadOptions::default())
    .await?;

ctx.sql("select double_col, to_miles(double_col) from t")
    .await?
    .show()
    .await?;
```

## Writing Functions

There are two ways to write a function: it can work with a single row, or with whole arrays.

### Row Functions

A function decorated with `row_udf` is called for each row. It gets and returns python values, so it can be written in plain python:

```sql
CREATE FUNCTION grade(DOUBLE)
RETURNS VARCHAR
LANGUAGE PYTHON
AS '
from ballista_udf import row_udf

@row_udf
def grade(score):
    if score > 90:
        return "A"
    return "B"
'
```

If any of the arguments is null the result is null, and the function is not called. Use `@row_udf(skip_nulls=False)` to get `None` instead.

Values are converted as follows, other types are not supported:

| SQL | Python |
| --- | --- |
| `BOOLEAN` | `bool` |
| `TINYINT` ... `BIGINT`, signed and unsigned | `int` |
| `REAL`, `DOUBLE` | `float` (`int` can be returned too) |
| `DECIMAL` | `decimal.Decimal` (`int` can be returned too) |
| `VARCHAR` | `str` |
| `BYTEA` | `bytes` |
| `DATE` | `datetime.date` |
| `TIMESTAMP` | `datetime.datetime` |
| arrays of the above | `list` |

A returned value which does not fit the declared type is an error, it is never rounded or replaced with null. Python does not support nanoseconds, a timestamp which has them is an error as well.

### Array Functions

A function without the decorator is called once per batch. It gets an `Array` for each argument, and has to return an `Array` of the declared type, or a `list` which is converted to it. Prefer it for large amounts of data, as values are processed by arrow kernels instead of the interpreter:

```python
import pyarrow.compute as pc

def f(a, b):
    return pc.if_else(pc.greater(a, 10), pc.multiply(a, 2), b.fill_null(0))
```

There is no real `pyarrow` in the sandbox. A part of it is provided by this project, implemented with arrow (rust) kernels. `pyarrow.compute` has the following functions:

| | |
| --- | --- |
| Arithmetic | `add`, `subtract`, `multiply`, `divide`, `negate`, `abs`, `power`, `sqrt` |
| Rounding | `round`, `floor`, `ceil` |
| Comparison | `equal`, `not_equal`, `less`, `less_equal`, `greater`, `greater_equal`, `is_in`, `min_element_wise`, `max_element_wise` |
| Logical | `and_`, `or_`, `invert` |
| Strings | `utf8_lower`, `utf8_upper`, `utf8_trim_whitespace`, `utf8_length`, `starts_with`, `ends_with`, `match_substring` |
| Dates | `year`, `month`, `day` |
| Other | `is_null`, `is_valid`, `fill_null`, `coalesce`, `if_else`, `cast` |

Arguments can be arrays, lists or python values.

An `Array` has:

| | |
| --- | --- |
| Attributes | `length`, `type`, `null_count` |
| Methods | `to_pylist()`, `cast(target_type)`, `fill_null(fill_value)`, `is_null()`, `is_valid()` |

`pyarrow.array(values, type=None)` creates an array from a list. Types are strings, either pyarrow (`'int64'`, `'double'`, `'string'`) or arrow (rust) names (`'Timestamp(us)'`, `'Decimal128(10, 2)'`).

> [!IMPORTANT]
>
> Operators do not work with arrays. `a + b`, `a > b` and `len(a)` raise an error, but **`a == b` and `a != b` do not**, and they do not compare elements. Use `pc.equal(a, b)` and `pc.not_equal(a, b)`.

Other python packages (`numpy`, `pandas` ...) can't be imported, only the part of python standard library [supported by Monty](https://pydantic.dev/docs/monty/) can.

## Limits

| | |
| --- | --- |
| Execution time, per batch | 10 s, excluding time spent in `pyarrow` functions |
| `pyarrow` calls and imports, per batch | 1000 |
| Printed text, per batch | 64 KB |
| Memory | **not limited** |

A function which exceeds a limit fails the query, but not the executor.

> [!WARNING]
>
> The interpreter runs inside the executor process. A function can use all the memory available to the executor, and a crash of the interpreter would crash the executor. Do not run functions written by people you do not trust. [monty-pool](https://crates.io/crates/monty-pool), which runs the interpreter in separate processes, is a better choice in that case.

## Implementation Internals

```text
executor                                        monty interpreter

arrays are kept here
source code, call to_miles(<array 0>)   ---->   import pyarrow.compute
pyarrow.compute module                  <--->
multiply <array 0>, keep the result     <----   pc.multiply(<array 0>, 0.62137119)
<array 1>                               ---->   return <array 1>
result is array 1                       <----
```

Functions work with references to arrays. Array data enters the interpreter only if a function asks for it with `to_pylist()`, which is what [`row_udf`](src/ballista_udf.py) does.

Each batch gets a new interpreter (see [sandbox.rs](src/sandbox.rs)), so functions can't keep state between batches.

Project creates custom logical (`MontyLogicalCodec`) and physical (`MontyPhysicalCodec`) codecs which handle serialization and deserialization of functions. Function name, types and source code are serialized. Nothing is executed when a function is deserialized.

Custom codecs are registered on `SessionContext` creation:

```rust
let config = SessionConfig::new_with_ballista()
    .with_ballista_logical_extension_codec(Arc::new(MontyLogicalCodec::default()))
    .with_target_partitions(4);

let state = SessionStateBuilder::new()
    .with_config(config)
    .with_default_features()
    .build();

let ctx = SessionContext::remote_with_state("df://localhost:50050", state).await?;
```

Custom `FunctionFactory` provider `MontyFunctionFactory` has been implemented to provide support for `CREATE FUNCTION` statements.

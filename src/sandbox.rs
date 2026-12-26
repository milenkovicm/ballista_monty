//! Runs python functions in the [monty](https://github.com/pydantic/monty) interpreter.
//!
//! The interpreter is a part of this process, but it gives functions no access to files,
//! network or environment. Everything a function asks for is answered by [run].
//!
//! There is no protection from a function which uses too much memory, as memory limit
//! can't be enforced if the interpreter shares a process with something else.

use crate::convert;
use crate::pyarrow::{self, Value, Values};
use datafusion::arrow::array::ArrayRef;
use datafusion::arrow::datatypes::DataType;
use datafusion::common::{Result, exec_datafusion_err, exec_err};
use monty::{MontyRun, RunProgress};
use monty_types::{
    CompileOptions, ExcType, ExtFunctionResult, ModuleFile, MontyException, MontyObject, NameLookupResult,
    OsFunctionCall, PrintWriter, ResourceLimits, ResourceTracker,
};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::Duration;

/// Time a function has to process a batch, excluding time spent in arrow kernels.
pub const MAX_DURATION: Duration = Duration::from_secs(10);
/// Number of requests (`pyarrow.compute` calls mostly) a function can make while processing a batch.
pub const MAX_HOST_CALLS: usize = 1000;
/// Size of the text a function can print while processing a batch.
pub const MAX_PRINT_BYTES: usize = 64 * 1024;

/// Stack used by the interpreter. Recursion depth is limited by the interpreter, but that limit
/// needs more stack than tokio threads have (2MB), and stack overflow would kill this process.
const STACK_SIZE: usize = 64 * 1024 * 1024;
const SCRIPT_NAME: &str = "main.py";

/// Module with python helpers. It has to be python, as the host can't call sandboxed functions.
const HELPERS_MODULE: &str = "ballista_udf";
const HELPERS_SOURCE: &str = include_str!("ballista_udf.py");

/// Checks if the code is valid python, without executing it.
pub(crate) fn check(source: &str) -> std::result::Result<(), MontyException> {
    stacker::grow(STACK_SIZE, || {
        MontyRun::new(source.to_owned(), SCRIPT_NAME, vec![], CompileOptions::default()).map(|_| ())
    })
}

/// Calls function `name`, defined in `source`, with given arrays.
///
/// If the function returns a list it is converted to an array of `return_type`. Type of a returned
/// array is not checked.
///
/// Each call gets a new interpreter, functions can't leave anything behind for the next one.
pub(crate) fn call(name: &str, source: &str, args: Vec<ArrayRef>, return_type: &DataType) -> Result<Value> {
    let has_args = !args.is_empty();
    let mut values = Values::default();
    let mut printed = String::new();

    // a bug in the interpreter should fail the query, not the thread
    let result = catch_unwind(AssertUnwindSafe(|| {
        stacker::grow(STACK_SIZE, || run(name, source, args, &mut values, &mut printed))
    }));
    if !printed.is_empty() {
        log::info!("function '{name}' printed: {}", printed.trim_end());
    }

    let result = result
        .map_err(|_| exec_datafusion_err!("function '{name}' failed, interpreter panicked"))?
        .map_err(|e| exec_datafusion_err!("function '{name}' failed: {e}"))?;
    let result = result.as_ref();
    if let Some(value) = values.get(result) {
        return Ok(value.clone());
    }
    let (items, is_scalar) = match convert::list_items(result) {
        Some(items) => (items, false),
        // there is nothing to tell a function without arguments how many rows there are
        None if !has_args => (vec![result], true),
        None => {
            return exec_err!(
                "function '{name}' has to return an Array or a list, but it returned '{}'",
                result.type_name()
            );
        }
    };
    let array = convert::from_python(&items, Some(return_type))
        .map_err(|e| exec_datafusion_err!("function '{name}' returned an invalid value: {e}"))?;
    Ok(Value { array, is_scalar })
}

/// Runs the function, answering its requests, until it returns.
fn run(
    name: &str,
    source: &str,
    args: Vec<ArrayRef>,
    values: &mut Values,
    printed: &mut String,
) -> std::result::Result<MontyObject, MontyException> {
    let parameters: Vec<String> = (0..args.len()).map(|i| format!("__arg{i}")).collect();
    let inputs = args.into_iter().map(|a| values.insert(Value::array(a))).collect();
    let code = format!("{source}\n{name}({})", parameters.join(", "));

    let limits = ResourceLimits::default().max_feed_duration(MAX_DURATION);

    let mut progress = MontyRun::new(code, SCRIPT_NAME, parameters, CompileOptions::default())?.start(
        inputs,
        ResourceTracker::new(limits),
        collect(printed),
    )?;

    // Requests stop the interpreter clock, hence their number has to be limited as well.
    // `abort` raises an exception which can't be handled by the function.
    for _ in 0..MAX_HOST_CALLS {
        progress = match progress {
            RunProgress::Complete(result) => return Ok(result),
            RunProgress::OsCall(call) => call.resume_with(collect(printed), |call| match &call {
                OsFunctionCall::Import(import) if import.module == pyarrow::MODULE => {
                    ExtFunctionResult::Return(pyarrow::module())
                }
                OsFunctionCall::Import(import) if import.module == HELPERS_MODULE => {
                    ExtFunctionResult::ModuleFile(ModuleFile {
                        path: format!("/{HELPERS_MODULE}.py"),
                        source: HELPERS_SOURCE.to_owned(),
                    })
                }
                // files, environment, sleep, other imports ...
                _ => call.no_handler_result(),
            })?,
            RunProgress::FunctionCall(call) => {
                let result = match call.object_id {
                    None => values.call(&call.function_name, &call.args),
                    Some(id) => values.call_method(id, &call.function_name, &call.args),
                };
                call.resume(
                    result.map_or_else(ExtFunctionResult::Error, ExtFunctionResult::Return),
                    collect(printed),
                )?
            }
            RunProgress::NameLookup(lookup) => lookup.resume(NameLookupResult::Undefined, collect(printed))?,
            RunProgress::ResolveFutures(futures) => {
                return futures
                    .abort(runtime_error("async functions are not supported"), collect(printed))
                    .and_then(complete);
            }
        };
    }

    let error = runtime_error(format!("limit of {MAX_HOST_CALLS} host calls exceeded"));
    match progress {
        RunProgress::Complete(result) => Ok(result),
        RunProgress::OsCall(call) => call.abort(error, collect(printed)).and_then(complete),
        RunProgress::FunctionCall(call) => call.abort(error, collect(printed)).and_then(complete),
        RunProgress::NameLookup(lookup) => lookup.abort(error, collect(printed)).and_then(complete),
        RunProgress::ResolveFutures(futures) => futures.abort(error, collect(printed)).and_then(complete),
    }
}

fn collect(printed: &mut String) -> PrintWriter<'_> {
    PrintWriter::CollectString(printed, Some(MAX_PRINT_BYTES))
}

/// `abort` always returns an error, so there should be nothing to complete.
fn complete(_: RunProgress) -> std::result::Result<MontyObject, MontyException> {
    Err(runtime_error("function has been aborted"))
}

fn runtime_error(message: impl Into<String>) -> MontyException {
    MontyException::new(ExcType::RuntimeError, Some(message.into()))
}

//! Host side implementation of the `pyarrow` subset available to sandboxed functions.
//!
//! The sandbox holds opaque handles, and each `pc.*` call is executed here, by arrow kernels,
//! producing a new handle. Array data enters the sandbox only if a function asks for it,
//! with `to_pylist`.

use crate::{convert, kernels};
use datafusion::arrow::array::{
    Array, ArrayRef, ArrowPrimitiveType, AsArray, BooleanArray, Datum, PrimitiveArray, UInt32Array, new_null_array,
};
use datafusion::arrow::compute::kernels::{boolean, cmp, comparison, numeric, zip::zip};
use datafusion::arrow::compute::{DatePart, cast, nullif, take};
use datafusion::arrow::datatypes::{
    DataType, Decimal128Type, Decimal256Type, Float16Type, Float32Type, Float64Type, Int8Type, Int16Type, Int32Type,
    Int64Type,
};
use datafusion::arrow::error::ArrowError;
use datafusion::logical_expr::Operator;
use datafusion::logical_expr::binary::BinaryTypeCoercer;
use monty_types::unstable::{MontyNode, node};
use monty_types::{CallArgs, ExcType, MontyException, MontyObject, MontyUuid, ObjectRef};
use std::sync::Arc;

/// Name of the module sandboxed functions can import from the host.
pub(crate) const MODULE: &str = "pyarrow";
const COMPUTE_MODULE: &str = "pyarrow.compute";
const ARRAY_FUNCTION: &str = "pyarrow.array";
const ARRAY_CLASS: &str = "Array";

/// A function which can be called from the sandbox.
struct Function {
    name: &'static str,
    /// Names of parameters, as in pyarrow.
    parameters: &'static [&'static str],
    /// Number of parameters which have to be provided.
    required: usize,
    /// Accepts any number of positional arguments, at least one is required.
    variadic: bool,
}

const fn function(name: &'static str, parameters: &'static [&'static str]) -> Function {
    Function {
        name,
        parameters,
        required: parameters.len(),
        variadic: false,
    }
}

const fn variadic(name: &'static str) -> Function {
    Function {
        name,
        parameters: &[],
        required: 1,
        variadic: true,
    }
}

const ARRAY: Function = Function {
    required: 1,
    ..function("array", &["obj", "type"])
};

/// Functions exposed as `pyarrow.compute` attributes.
const FUNCTIONS: &[Function] = &[
    function("abs", &["x"]),
    function("add", &["x", "y"]),
    function("and_", &["x", "y"]),
    function("cast", &["arr", "target_type"]),
    function("ceil", &["x"]),
    variadic("coalesce"),
    function("day", &["values"]),
    function("divide", &["dividend", "divisor"]),
    function("ends_with", &["strings", "pattern"]),
    function("equal", &["x", "y"]),
    function("fill_null", &["values", "fill_value"]),
    function("floor", &["x"]),
    function("greater", &["x", "y"]),
    function("greater_equal", &["x", "y"]),
    function("if_else", &["cond", "left", "right"]),
    function("invert", &["values"]),
    function("is_in", &["values", "value_set"]),
    function("is_null", &["values"]),
    function("is_valid", &["values"]),
    function("less", &["x", "y"]),
    function("less_equal", &["x", "y"]),
    function("match_substring", &["strings", "pattern"]),
    variadic("max_element_wise"),
    variadic("min_element_wise"),
    function("month", &["values"]),
    function("multiply", &["x", "y"]),
    function("negate", &["x"]),
    function("not_equal", &["x", "y"]),
    function("or_", &["x", "y"]),
    function("power", &["base", "exponent"]),
    Function {
        required: 1,
        ..function("round", &["x", "ndigits"])
    },
    function("sqrt", &["x"]),
    function("starts_with", &["strings", "pattern"]),
    function("subtract", &["x", "y"]),
    function("utf8_length", &["strings"]),
    function("utf8_lower", &["strings"]),
    function("utf8_trim_whitespace", &["strings"]),
    function("utf8_upper", &["strings"]),
    function("year", &["values"]),
];

/// Functions which are methods of an array too, called with the array as the first argument.
const METHODS: &[&str] = &["cast", "fill_null", "is_null", "is_valid"];

pub(crate) type PyResult<T> = Result<T, MontyException>;

/// An array, or a scalar kept as an array with a single element.
#[derive(Debug, Clone)]
pub(crate) struct Value {
    pub array: ArrayRef,
    pub is_scalar: bool,
}

impl Value {
    pub fn array(array: ArrayRef) -> Self {
        Self {
            array,
            is_scalar: false,
        }
    }

    #[cfg(test)]
    pub fn scalar(array: impl Array + 'static) -> Self {
        Self {
            array: Arc::new(array),
            is_scalar: true,
        }
    }

    pub fn cast(&self, to: &DataType) -> PyResult<Self> {
        if self.array.data_type() == to {
            return Ok(self.clone());
        }
        Ok(Self {
            array: cast(&self.array, to).map_err(arrow_error)?,
            is_scalar: self.is_scalar,
        })
    }

    /// Repeats a scalar `len` times, an array has to have that length already.
    pub fn broadcast(&self, len: usize) -> PyResult<ArrayRef> {
        if self.is_scalar {
            take(&self.array, &UInt32Array::from_value(0, len), None).map_err(arrow_error)
        } else if self.array.len() == len {
            Ok(self.array.clone())
        } else {
            Err(value_error(format!(
                "arrays have different lengths: {} and {len}",
                self.array.len()
            )))
        }
    }
}

impl Datum for Value {
    fn get(&self) -> (&dyn Array, bool) {
        (self.array.as_ref(), self.is_scalar)
    }
}

/// Values referenced by handles during a single function invocation.
#[derive(Debug, Default)]
pub(crate) struct Values(Vec<Value>);

impl Values {
    /// Stores the value and returns the handle representing it in the sandbox.
    pub fn insert(&mut self, value: Value) -> MontyObject {
        let id = uuid(Kind::Value, self.0.len() as u64);
        let attributes = [
            ("length", MontyObject::int(value.array.len() as i64)),
            ("type", MontyObject::string(value.array.data_type().to_string())),
            ("null_count", MontyObject::int(value.array.logical_null_count() as i64)),
        ]
        .map(|(name, value)| (MontyObject::string(name), value));
        self.0.push(value);
        MontyObject::class_instance(array_class(), id, attributes)
    }

    /// Resolves a handle, `None` if the object is not one.
    pub fn get(&self, object: ObjectRef<'_>) -> Option<&Value> {
        match node(object) {
            MontyNode::ClassInstance { instance_id, .. } => self.get_by_id(*instance_id),
            _ => None,
        }
    }

    fn get_by_id(&self, id: MontyUuid) -> Option<&Value> {
        let index = value_index(id)?;
        self.0.get(index)
    }

    /// Executes a function called by the sandbox.
    pub fn call(&mut self, name: &str, args: &CallArgs) -> PyResult<MontyObject> {
        if name == ARRAY_FUNCTION {
            return self.array(args);
        }
        let function = name
            .strip_prefix(COMPUTE_MODULE)
            .and_then(|name| name.strip_prefix('.'))
            .and_then(find)
            .ok_or_else(|| MontyException::new(ExcType::NameError, Some(format!("name '{name}' is not defined"))))?;

        let args = bind(function, args, false)?;
        self.compute(function, None, &args)
    }

    /// Executes a method of an array called by the sandbox.
    pub fn call_method(&mut self, object_id: MontyUuid, name: &str, args: &CallArgs) -> PyResult<MontyObject> {
        let method = METHODS
            .iter()
            .find(|method| **method == name)
            .and_then(|name| find(name));
        match (self.get_by_id(object_id).cloned(), method) {
            (Some(array), Some(function)) => {
                let args = bind(function, args, true)?;
                self.compute(function, Some(array), &args)
            }
            (Some(array), None) if name == "to_pylist" => {
                bind(&function("to_pylist", &[]), args, false)?;
                convert::to_python(&array.array)
            }
            _ => Err(MontyException::new(
                ExcType::AttributeError,
                Some(format!("'{ARRAY_CLASS}' object has no attribute '{name}'")),
            )),
        }
    }

    fn compute(&mut self, function: &Function, array: Option<Value>, args: &[ObjectRef<'_>]) -> PyResult<MontyObject> {
        let args = array
            .into_iter()
            .map(Ok)
            .chain(args.iter().map(|arg| self.operand(function.name, *arg)))
            .collect::<PyResult<Vec<_>>>()?;
        let result = compute(function.name, &args)?;
        Ok(self.insert(result))
    }

    /// `pyarrow.array`, creates an array from python values.
    fn array(&mut self, args: &CallArgs) -> PyResult<MontyObject> {
        let args = bind(&ARRAY, args, false)?;
        let data_type = match args.get(1).map(|data_type| node(*data_type)) {
            None | Some(MontyNode::None) => None,
            Some(MontyNode::String(name)) => Some(convert::parse_type(name)?),
            Some(_) => return Err(type_error("array() expects type to be a string, like 'int64'")),
        };
        let items = convert::list_items(args[0])
            .ok_or_else(|| type_error(format!("array() expects a list, got '{}'", args[0].type_name())))?;
        let array = convert::from_python(&items, data_type.as_ref())?;
        Ok(self.insert(Value::array(array)))
    }

    fn operand(&self, function: &str, object: ObjectRef<'_>) -> PyResult<Value> {
        if let Some(value) = self.get(object) {
            return Ok(value.clone());
        }
        let error = |e: MontyException| {
            let message = e.message().unwrap_or_default();
            MontyException::new(e.exc_type(), Some(format!("{function}(): {message}")))
        };
        match convert::list_items(object) {
            Some(items) => convert::from_python(&items, None).map(Value::array),
            None => convert::from_python(&[object], None).map(|array| Value { array, is_scalar: true }),
        }
        .map_err(error)
    }
}

fn find(name: &str) -> Option<&'static Function> {
    FUNCTIONS.iter().find(|function| function.name == name)
}

/// Orders arguments as function parameters are. If function is called as a method
/// its first parameter is not a part of `args`.
fn bind<'a>(function: &Function, args: &'a CallArgs, is_method: bool) -> PyResult<Vec<ObjectRef<'a>>> {
    let name = function.name;
    let skip = usize::from(is_method);
    let mut bound: Vec<_> = args.args().collect();
    if function.variadic {
        if args.kwargs().len() > 0 {
            return Err(type_error(format!("{name}() does not support keyword arguments")));
        }
        if bound.is_empty() {
            return Err(type_error(format!("{name}() takes at least 1 argument")));
        }
        return Ok(bound);
    }

    let parameters = &function.parameters[skip..];
    if bound.len() > parameters.len() {
        return Err(type_error(format!(
            "{name}() takes {} positional argument(s) but {} were given",
            parameters.len(),
            bound.len()
        )));
    }
    for (keyword, _) in args.kwargs() {
        let keyword = keyword.as_str().unwrap_or_default();
        match parameters.iter().position(|p| *p == keyword) {
            None => {
                return Err(type_error(format!(
                    "{name}() got an unexpected keyword argument '{keyword}'"
                )));
            }
            Some(position) if position < args.args().len() => {
                return Err(type_error(format!(
                    "{name}() got multiple values for argument '{keyword}'"
                )));
            }
            Some(_) => {}
        }
    }
    for (index, parameter) in parameters.iter().enumerate().skip(bound.len()) {
        match args.kwarg(parameter) {
            Some(value) => bound.push(value),
            None if index + skip < function.required => {
                return Err(type_error(format!("{name}() missing required argument: '{parameter}'")));
            }
            // there are no functions with more than one optional parameter
            None => break,
        }
    }
    Ok(bound)
}

/// Class of all handles.
fn array_class() -> MontyObject {
    MontyObject::class_type(ARRAY_CLASS, uuid(Kind::Class, 0), true, false, [])
}

/// The `pyarrow` module, containing `array`, `Array` and `compute`.
pub(crate) fn module() -> MontyObject {
    let functions = FUNCTIONS.iter().map(|Function { name, .. }| {
        (
            MontyObject::string(*name),
            MontyObject::function(format!("{COMPUTE_MODULE}.{name}"), None),
        )
    });
    let compute = MontyObject::module(COMPUTE_MODULE, uuid(Kind::Module, 1), functions);
    MontyObject::module(
        MODULE,
        uuid(Kind::Module, 0),
        [
            ("array", MontyObject::function(ARRAY_FUNCTION, None)),
            (ARRAY_CLASS, array_class()),
            ("compute", compute),
        ]
        .map(|(name, value)| (MontyObject::string(name), value)),
    )
}

pub(crate) fn compute(name: &str, args: &[Value]) -> PyResult<Value> {
    match (name, args) {
        ("add", [l, r]) => arithmetic(Operator::Plus, l, r),
        ("subtract", [l, r]) => arithmetic(Operator::Minus, l, r),
        ("multiply", [l, r]) => arithmetic(Operator::Multiply, l, r),
        ("divide", [l, r]) => arithmetic(Operator::Divide, l, r),
        ("equal", [l, r]) => compare(Operator::Eq, l, r),
        ("not_equal", [l, r]) => compare(Operator::NotEq, l, r),
        ("less", [l, r]) => compare(Operator::Lt, l, r),
        ("less_equal", [l, r]) => compare(Operator::LtEq, l, r),
        ("greater", [l, r]) => compare(Operator::Gt, l, r),
        ("greater_equal", [l, r]) => compare(Operator::GtEq, l, r),
        ("and_", [l, r]) => logical(name, l, r, boolean::and),
        ("or_", [l, r]) => logical(name, l, r, boolean::or),
        ("invert", [v]) => {
            let array = boolean::not(as_boolean(name, &v.array)?.as_boolean()).map_err(arrow_error)?;
            Ok(like(v, Arc::new(array)))
        }
        ("negate", [v]) => Ok(like(v, numeric::neg_wrapping(&v.array).map_err(arrow_error)?)),
        ("abs", [v]) => Ok(like(v, abs(&v.array)?)),
        ("is_null", [v]) => Ok(like(v, Arc::new(boolean::is_null(&v.array).map_err(arrow_error)?))),
        ("is_valid", [v]) => Ok(like(v, Arc::new(boolean::is_not_null(&v.array).map_err(arrow_error)?))),
        ("if_else", [condition, l, r]) => if_else(condition, l, r),
        ("fill_null", [v, fill]) => kernels::fill_null(v, fill),
        ("coalesce", [first, rest @ ..]) => rest.iter().try_fold(first.clone(), |l, r| kernels::coalesce(&l, r)),
        ("cast", [v, data_type]) => kernels::cast_to(v, data_type),
        ("is_in", [v, set]) => kernels::is_in(v, set),
        ("utf8_lower", [v]) => kernels::map_strings(name, v, |s| s.to_lowercase().into()),
        ("utf8_upper", [v]) => kernels::map_strings(name, v, |s| s.to_uppercase().into()),
        ("utf8_trim_whitespace", [v]) => kernels::map_strings(name, v, |s| s.trim().into()),
        ("utf8_length", [v]) => kernels::string_length(name, v),
        ("starts_with", [v, pattern]) => kernels::match_strings(name, v, pattern, comparison::starts_with),
        ("ends_with", [v, pattern]) => kernels::match_strings(name, v, pattern, comparison::ends_with),
        ("match_substring", [v, pattern]) => kernels::match_strings(name, v, pattern, comparison::contains),
        ("round", [v]) => kernels::round(v, None),
        ("round", [v, digits]) => kernels::round(v, Some(digits)),
        ("floor", [v]) => kernels::round_with(name, v, f64::floor),
        ("ceil", [v]) => kernels::round_with(name, v, f64::ceil),
        ("sqrt", [v]) => kernels::sqrt(v),
        ("power", [l, r]) => kernels::power(l, r),
        ("min_element_wise", [first, rest @ ..]) => rest
            .iter()
            .try_fold(first.clone(), |l, r| kernels::select(Operator::Lt, &l, r)),
        ("max_element_wise", [first, rest @ ..]) => rest
            .iter()
            .try_fold(first.clone(), |l, r| kernels::select(Operator::Gt, &l, r)),
        ("year", [v]) => kernels::date_part(name, v, DatePart::Year),
        ("month", [v]) => kernels::date_part(name, v, DatePart::Month),
        ("day", [v]) => kernels::date_part(name, v, DatePart::Day),
        // number of arguments is checked before we get here
        _ => Err(type_error(format!(
            "{name}() can't be called with {} argument(s)",
            args.len()
        ))),
    }
}

fn arithmetic(op: Operator, l: &Value, r: &Value) -> PyResult<Value> {
    let (l, r) = coerce(op, l, r)?;
    // integer overflow wraps around, as it does in pyarrow (unless `_checked` variant is used)
    let array = match op {
        Operator::Plus => numeric::add_wrapping(&l, &r),
        Operator::Minus => numeric::sub_wrapping(&l, &r),
        Operator::Multiply => numeric::mul_wrapping(&l, &r),
        _ => numeric::div(&l, &r),
    }
    .map_err(arrow_error)?;
    Ok(both(&l, &r, array))
}

pub(crate) fn compare(op: Operator, l: &Value, r: &Value) -> PyResult<Value> {
    let (l, r) = coerce(op, l, r)?;
    let array = match (l.array.data_type(), r.array.data_type()) {
        (DataType::Float16, DataType::Float16) => compare_floats::<Float16Type>(op, &l, &r)?,
        (DataType::Float32, DataType::Float32) => compare_floats::<Float32Type>(op, &l, &r)?,
        (DataType::Float64, DataType::Float64) => compare_floats::<Float64Type>(op, &l, &r)?,
        _ => match op {
            Operator::Eq => cmp::eq(&l, &r),
            Operator::NotEq => cmp::neq(&l, &r),
            Operator::Lt => cmp::lt(&l, &r),
            Operator::LtEq => cmp::lt_eq(&l, &r),
            Operator::Gt => cmp::gt(&l, &r),
            _ => cmp::gt_eq(&l, &r),
        }
        .map_err(arrow_error)?,
    };
    Ok(both(&l, &r, Arc::new(array)))
}

/// Arrow (rust) kernels use total order for floats, where `NaN == NaN` and `-0.0 != 0.0`.
/// Pyarrow follows IEEE 754, and so does this function.
fn compare_floats<T: ArrowPrimitiveType>(op: Operator, l: &Value, r: &Value) -> PyResult<BooleanArray>
where
    T::Native: PartialOrd,
{
    let test = |a: T::Native, b: T::Native| match op {
        Operator::Eq => a == b,
        Operator::NotEq => a != b,
        Operator::Lt => a < b,
        Operator::LtEq => a <= b,
        Operator::Gt => a > b,
        _ => a >= b,
    };
    let len = common_len(&[l, r]);
    let (l, r) = (l.broadcast(len)?, r.broadcast(len)?);
    Ok(BooleanArray::from_binary(
        l.as_primitive::<T>(),
        r.as_primitive::<T>(),
        test,
    ))
}

fn logical(
    name: &str,
    l: &Value,
    r: &Value,
    kernel: fn(&BooleanArray, &BooleanArray) -> Result<BooleanArray, ArrowError>,
) -> PyResult<Value> {
    let len = common_len(&[l, r]);
    let left = as_boolean(name, &l.broadcast(len)?)?;
    let right = as_boolean(name, &r.broadcast(len)?)?;
    let array = kernel(left.as_boolean(), right.as_boolean()).map_err(arrow_error)?;
    Ok(both(l, r, Arc::new(array)))
}

fn if_else(condition: &Value, l: &Value, r: &Value) -> PyResult<Value> {
    let (l, r) = coerce(Operator::Eq, l, r)?;
    let len = common_len(&[condition, &l, &r]);
    let mask = as_boolean("if_else", &condition.broadcast(len)?)?;
    let array = zip(mask.as_boolean(), &l.broadcast(len)?, &r.broadcast(len)?).map_err(arrow_error)?;
    // `zip` handles null as false, in pyarrow result is null if condition is null
    let array = nullif(&array, &boolean::is_null(&mask).map_err(arrow_error)?).map_err(arrow_error)?;
    Ok(Value {
        array,
        is_scalar: condition.is_scalar && l.is_scalar && r.is_scalar,
    })
}

fn abs(array: &ArrayRef) -> PyResult<ArrayRef> {
    fn unary<T: ArrowPrimitiveType>(array: &ArrayRef, op: impl Fn(T::Native) -> T::Native) -> ArrayRef {
        let result: PrimitiveArray<T> = array.as_primitive::<T>().unary(op);
        // keeps decimal precision and scale
        Arc::new(result.with_data_type(array.data_type().clone()))
    }
    let result = match array.data_type() {
        DataType::Null => array.clone(),
        data_type if data_type.is_unsigned_integer() => array.clone(),
        DataType::Int8 => unary::<Int8Type>(array, i8::wrapping_abs),
        DataType::Int16 => unary::<Int16Type>(array, i16::wrapping_abs),
        DataType::Int32 => unary::<Int32Type>(array, i32::wrapping_abs),
        DataType::Int64 => unary::<Int64Type>(array, i64::wrapping_abs),
        DataType::Float32 => unary::<Float32Type>(array, f32::abs),
        DataType::Float64 => unary::<Float64Type>(array, f64::abs),
        DataType::Decimal128(_, _) => unary::<Decimal128Type>(array, i128::wrapping_abs),
        DataType::Decimal256(_, _) => unary::<Decimal256Type>(array, |v| v.wrapping_abs()),
        other => return Err(type_error(format!("abs() does not support type {other}"))),
    };
    Ok(result)
}

/// Casts operands to types the kernel accepts, following datafusion coercion rules.
pub(crate) fn coerce(op: Operator, l: &Value, r: &Value) -> PyResult<(Value, Value)> {
    let (left, right) = BinaryTypeCoercer::new(l.array.data_type(), &op, r.array.data_type())
        .get_input_types()
        .map_err(|e| type_error(e.strip_backtrace()))?;
    Ok((l.cast(&left)?, r.cast(&right)?))
}

fn as_boolean(function: &str, array: &ArrayRef) -> PyResult<ArrayRef> {
    match array.data_type() {
        DataType::Boolean => Ok(array.clone()),
        DataType::Null => Ok(new_null_array(&DataType::Boolean, array.len())),
        other => Err(type_error(format!("{function}() expects boolean, got {other}"))),
    }
}

/// Length of the first array, 1 if there are only scalars.
pub(crate) fn common_len(values: &[&Value]) -> usize {
    values.iter().find(|v| !v.is_scalar).map_or(1, |v| v.array.len())
}

pub(crate) fn like(value: &Value, array: ArrayRef) -> Value {
    Value {
        array,
        is_scalar: value.is_scalar,
    }
}

pub(crate) fn both(l: &Value, r: &Value, array: ArrayRef) -> Value {
    Value {
        array,
        is_scalar: l.is_scalar && r.is_scalar,
    }
}

enum Kind {
    Module = 1,
    Class = 2,
    Value = 3,
}

/// Reverse of [uuid], for values.
fn value_index(id: MontyUuid) -> Option<usize> {
    let index = u64::from_be_bytes(id.as_bytes()[8..].try_into().ok()?);
    (uuid(Kind::Value, index) == id).then_some(index as usize)
}

/// Identifiers only have to be unique in a session, which lasts for a single invocation.
fn uuid(kind: Kind, index: u64) -> MontyUuid {
    let mut bytes = [0; 16];
    bytes[0] = kind as u8;
    bytes[8..].copy_from_slice(&index.to_be_bytes());
    MontyUuid::try_from_slice(&bytes).expect("16 bytes")
}

pub(crate) fn arrow_error(e: ArrowError) -> MontyException {
    match e {
        ArrowError::DivideByZero => value_error("divide by zero"),
        e => value_error(e.to_string()),
    }
}

pub(crate) fn value_error(message: impl Into<String>) -> MontyException {
    MontyException::new(ExcType::ValueError, Some(message.into()))
}

pub(crate) fn type_error(message: impl Into<String>) -> MontyException {
    MontyException::new(ExcType::TypeError, Some(message.into()))
}

#[cfg(test)]
mod test {
    use super::*;
    use datafusion::arrow::array::{
        Decimal128Array, Float32Array, Float64Array, Int32Array, Int64Array, NullArray, StringArray,
    };

    fn floats(v: Vec<Option<f64>>) -> Value {
        Value::array(Arc::new(Float64Array::from(v)))
    }
    fn ints(v: Vec<Option<i64>>) -> Value {
        Value::array(Arc::new(Int64Array::from(v)))
    }
    fn bools(v: Vec<Option<bool>>) -> Value {
        Value::array(Arc::new(BooleanArray::from(v)))
    }
    fn int(v: i64) -> Value {
        Value::scalar(Int64Array::from(vec![v]))
    }
    fn float(v: f64) -> Value {
        Value::scalar(Float64Array::from(vec![v]))
    }

    #[track_caller]
    fn check(name: &str, args: &[Value], expected: Value) {
        let result = compute(name, args).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(&expected.array, &result.array, "{name}");
        assert_eq!(expected.is_scalar, result.is_scalar, "{name}");
    }

    #[test]
    fn arithmetic_functions() {
        let a = || ints(vec![Some(7), None, Some(-3)]);
        check("add", &[a(), int(1)], ints(vec![Some(8), None, Some(-2)]));
        check("subtract", &[int(1), a()], ints(vec![Some(-6), None, Some(4)]));
        check("multiply", &[a(), a()], ints(vec![Some(49), None, Some(9)]));
        check("divide", &[a(), int(2)], ints(vec![Some(3), None, Some(-1)]));
        check("negate", &[a()], ints(vec![Some(-7), None, Some(3)]));
        check("abs", &[a()], ints(vec![Some(7), None, Some(3)]));
        check("add", &[int(1), int(2)], int(3));
        // mixed types
        check(
            "multiply",
            &[a(), float(0.5)],
            floats(vec![Some(3.5), None, Some(-1.5)]),
        );
        // overflow
        check("add", &[ints(vec![Some(i64::MAX)]), int(1)], ints(vec![Some(i64::MIN)]));
        // division by zero
        check(
            "divide",
            &[floats(vec![Some(1.0)]), float(0.0)],
            floats(vec![Some(f64::INFINITY)]),
        );
        let error = compute("divide", &[a(), int(0)]).unwrap_err();
        assert_eq!(ExcType::ValueError, error.exc_type());
    }

    #[test]
    fn abs_types() {
        let decimal = |v| {
            let array = Decimal128Array::from(vec![v]).with_precision_and_scale(10, 2).unwrap();
            Value::array(Arc::new(array))
        };
        check("abs", &[decimal(-123)], decimal(123));
        let v = |v| Value::array(Arc::new(Float32Array::from(vec![v])));
        check("abs", &[v(-1.5)], v(1.5));
        let v = |v| Value::array(Arc::new(Int32Array::from(vec![v])));
        check("abs", &[v(-1)], v(1));
        assert!(compute("abs", &[bools(vec![Some(true)])]).is_err());
    }

    #[test]
    fn comparison_functions() {
        let a = || ints(vec![Some(1), Some(2), Some(3), None]);
        for (name, expected) in [
            ("equal", [false, true, false]),
            ("not_equal", [true, false, true]),
            ("less", [true, false, false]),
            ("less_equal", [true, true, false]),
            ("greater", [false, false, true]),
            ("greater_equal", [false, true, true]),
        ] {
            let expected = || bools(expected.iter().map(|v| Some(*v)).chain([None]).collect());
            check(name, &[a(), int(2)], expected());
            check(name, &[a(), float(2.0)], expected());
        }
        let text = Value::array(Arc::new(StringArray::from(vec!["a", "b"])));
        let b = Value::scalar(StringArray::from(vec!["b"]));
        check("equal", &[text, b], bools(vec![Some(false), Some(true)]));
    }

    #[test]
    fn float_comparison_follows_ieee() {
        let nan = || floats(vec![Some(f64::NAN)]);
        for name in ["equal", "less", "less_equal", "greater", "greater_equal"] {
            check(name, &[nan(), nan()], bools(vec![Some(false)]));
            check(name, &[nan(), float(1.0)], bools(vec![Some(false)]));
        }
        check("not_equal", &[nan(), nan()], bools(vec![Some(true)]));
        check(
            "equal",
            &[floats(vec![Some(-0.0)]), float(0.0)],
            bools(vec![Some(true)]),
        );
    }

    #[test]
    fn logical_functions() {
        let a = || bools(vec![Some(true), Some(false), None]);
        let yes = || Value::scalar(BooleanArray::from(vec![true]));
        check("and_", &[a(), yes()], bools(vec![Some(true), Some(false), None]));
        // not kleene logic, null if any side is null
        check("or_", &[a(), yes()], bools(vec![Some(true), Some(true), None]));
        check("invert", &[a()], bools(vec![Some(false), Some(true), None]));
        check("is_null", &[a()], bools(vec![Some(false), Some(false), Some(true)]));
        check("is_valid", &[a()], bools(vec![Some(true), Some(true), Some(false)]));
        assert!(compute("and_", &[a(), int(1)]).is_err());
    }

    #[test]
    fn if_else_function() {
        let condition = || bools(vec![Some(true), Some(false), None]);
        let a = ints(vec![Some(1), Some(2), Some(3)]);
        check(
            "if_else",
            &[condition(), a.clone(), int(0)],
            ints(vec![Some(1), Some(0), None]),
        );
        check(
            "if_else",
            &[condition(), a, float(0.5)],
            floats(vec![Some(1.0), Some(0.5), None]),
        );
        let null = Value::scalar(NullArray::new(1));
        check("if_else", &[condition(), int(1), null], ints(vec![Some(1), None, None]));
        let yes = Value::scalar(BooleanArray::from(vec![true]));
        check("if_else", &[yes, int(1), int(2)], int(1));
    }

    #[test]
    fn invalid_arguments() {
        let (two, three) = (ints(vec![Some(1); 2]), ints(vec![Some(1); 3]));
        for name in ["add", "equal", "less"] {
            assert!(compute(name, &[two.clone(), three.clone()]).is_err(), "{name}");
        }
        for function in FUNCTIONS {
            let error = compute(function.name, &[]).unwrap_err();
            assert_eq!(ExcType::TypeError, error.exc_type());
        }
        let mut values = Values::default();
        for name in ["pyarrow.compute.sum", "sum", "add", "pyarrow.compute."] {
            let error = values.call(name, &CallArgs::new()).unwrap_err();
            assert_eq!(ExcType::NameError, error.exc_type());
        }
    }

    #[test]
    fn binds_arguments() {
        let mut values = Values::default();
        let mut call = |args: Vec<MontyObject>, kwargs: Vec<(&str, MontyObject)>| {
            let kwargs = kwargs.into_iter().map(|(k, v)| (MontyObject::string(k), v)).collect();
            let result = values.call("pyarrow.compute.round", &CallArgs::from((args, kwargs)));
            result.map(|v| {
                values
                    .get(v.as_ref())
                    .unwrap()
                    .array
                    .as_primitive::<Float64Type>()
                    .value(0)
            })
        };
        let x = || MontyObject::float(1.26);
        let one = || MontyObject::int(1);
        assert_eq!(1.0, call(vec![x()], vec![]).unwrap());
        assert_eq!(1.3, call(vec![x(), one()], vec![]).unwrap());
        assert_eq!(1.3, call(vec![x()], vec![("ndigits", one())]).unwrap());
        assert_eq!(1.3, call(vec![], vec![("ndigits", one()), ("x", x())]).unwrap());
        for (args, kwargs, expected) in [
            (vec![], vec![], "missing required argument: 'x'"),
            (vec![], vec![("ndigits", one())], "missing required argument: 'x'"),
            (vec![x()], vec![("x", x())], "multiple values for argument 'x'"),
            (
                vec![x()],
                vec![("digits", one())],
                "unexpected keyword argument 'digits'",
            ),
            (
                vec![x(), one(), one()],
                vec![],
                "takes 2 positional argument(s) but 3 were given",
            ),
        ] {
            let error = call(args, kwargs).unwrap_err();
            assert_eq!(ExcType::TypeError, error.exc_type());
            assert!(error.to_string().contains(expected), "{error}");
        }
    }
}

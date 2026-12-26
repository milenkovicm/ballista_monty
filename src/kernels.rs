//! `pyarrow.compute` functions which are more than a call to a single arrow kernel.

use crate::convert::{STRICT, parse_type};
use crate::pyarrow::{PyResult, Value, arrow_error, both, coerce, common_len, compare, like, type_error, value_error};
use datafusion::arrow::array::{
    Array, ArrayRef, ArrowPrimitiveType, AsArray, BooleanArray, Datum, Float32Array, Float64Array, Int32Array,
    PrimitiveArray, StringArray, downcast_integer_array,
};
use datafusion::arrow::compute::kernels::{boolean, temporal, zip::zip};
use datafusion::arrow::compute::{DatePart, cast, cast_with_options, try_binary};
use datafusion::arrow::datatypes::{DataType, Float32Type, Float64Type, Int64Type};
use datafusion::arrow::error::ArrowError;
use datafusion::arrow::row::{RowConverter, SortField};
use datafusion::logical_expr::Operator;
use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::Arc;

/// `l` where it is not null, `r` elsewhere.
pub(crate) fn coalesce(l: &Value, r: &Value) -> PyResult<Value> {
    let (l, r) = coerce(Operator::Eq, l, r)?;
    let len = common_len(&[&l, &r]);
    let (left, right) = (l.broadcast(len)?, r.broadcast(len)?);
    let mask = boolean::is_not_null(&left).map_err(arrow_error)?;
    Ok(both(&l, &r, zip(&mask, &left, &right).map_err(arrow_error)?))
}

/// Like [coalesce], but type of the array does not change.
pub(crate) fn fill_null(v: &Value, fill: &Value) -> PyResult<Value> {
    let (from, to) = (fill.array.data_type(), v.array.data_type());
    if from == to || from.is_null() || to.is_null() {
        return coalesce(v, fill);
    }
    let error = || type_error(format!("fill_null() can't fill {to} array with a value of type {from}"));
    if is_string(from) != is_string(to) || from.is_numeric() != to.is_numeric() {
        return Err(error());
    }
    let converted = cast_with_options(&fill.array, to, &STRICT).map_err(|_| error())?;
    // `0.5` can't be put in an array of integers, rounding to a less precise float is fine
    if !to.is_floating() && cast(&converted, from).map_err(arrow_error)?.as_ref() != fill.array.as_ref() {
        return Err(error());
    }
    coalesce(v, &like(fill, converted))
}

pub(crate) fn cast_to(v: &Value, data_type: &Value) -> PyResult<Value> {
    let name = match data_type.array.as_string_opt::<i32>() {
        Some(name) if data_type.is_scalar && name.is_valid(0) => name.value(0),
        _ => return Err(type_error("cast() expects type to be a string, like 'int64'")),
    };
    let (from, to) = (v.array.data_type(), parse_type(name)?);
    let array = cast_with_options(&v.array, &to, &STRICT).map_err(arrow_error)?;
    if from.is_floating() && to.is_integer() {
        let back = like(v, cast(&array, from).map_err(arrow_error)?);
        if compare(Operator::NotEq, v, &back)?.array.as_boolean().true_count() > 0 {
            return Err(value_error(format!(
                "cast() to {to} would lose fractions, round the values first"
            )));
        }
    }
    Ok(like(v, array))
}

/// Checks which values are in the `set`. Null is in the set only if the set contains it.
pub(crate) fn is_in(v: &Value, set: &Value) -> PyResult<Value> {
    if set.is_scalar {
        return Err(type_error("is_in() expects value_set to be a list or an array"));
    }
    let (values, set) = coerce(Operator::Eq, v, set)?;
    let converter = RowConverter::new(vec![SortField::new(values.array.data_type().clone())]).map_err(arrow_error)?;
    let set = converter.convert_columns(&[set.array]).map_err(arrow_error)?;
    let set: HashSet<_> = set.iter().collect();
    let rows = converter.convert_columns(&[values.array]).map_err(arrow_error)?;
    let result: BooleanArray = rows.iter().map(|row| Some(set.contains(&row))).collect();
    Ok(like(v, Arc::new(result)))
}

fn is_string(data_type: &DataType) -> bool {
    matches!(data_type, DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View)
}

/// The array, as [DataType::Utf8].
fn as_strings(function: &str, v: &Value) -> PyResult<ArrayRef> {
    match v.array.data_type() {
        data_type if is_string(data_type) || data_type.is_null() => {
            cast(&v.array, &DataType::Utf8).map_err(arrow_error)
        }
        other => Err(type_error(format!("{function}() expects strings, got {other}"))),
    }
}

/// Changes each string, type of the array is preserved.
pub(crate) fn map_strings(function: &str, v: &Value, f: impl Fn(&str) -> Cow<'_, str>) -> PyResult<Value> {
    let strings = as_strings(function, v)?;
    if v.array.data_type().is_null() {
        return Ok(v.clone());
    }
    let result: StringArray = strings.as_string::<i32>().iter().map(|s| s.map(&f)).collect();
    Ok(like(v, cast(&result, v.array.data_type()).map_err(arrow_error)?))
}

/// Number of characters.
pub(crate) fn string_length(function: &str, v: &Value) -> PyResult<Value> {
    let strings = as_strings(function, v)?;
    let result: Int32Array = strings
        .as_string::<i32>()
        .iter()
        .map(|s| s.map(|s| s.chars().count() as i32))
        .collect();
    Ok(like(v, Arc::new(result)))
}

pub(crate) fn match_strings(
    function: &str,
    v: &Value,
    pattern: &Value,
    kernel: fn(&dyn Datum, &dyn Datum) -> Result<BooleanArray, ArrowError>,
) -> PyResult<Value> {
    let strings = like(v, as_strings(function, v)?);
    let patterns = like(pattern, as_strings(function, pattern)?);
    let result = kernel(&strings, &patterns).map_err(arrow_error)?;
    Ok(both(v, pattern, Arc::new(result)))
}

/// Rounds to `digits` decimal places, half to even.
pub(crate) fn round(v: &Value, digits: Option<&Value>) -> PyResult<Value> {
    let digits = match digits {
        None => 0,
        Some(digits) => match digits.array.as_primitive_opt::<Int64Type>() {
            Some(array) if digits.is_scalar && array.is_valid(0) => array.value(0),
            _ => return Err(type_error("round() expects ndigits to be an integer")),
        },
    };
    if digits == 0 {
        return round_with("round", v, f64::round_ties_even);
    }
    if digits < 0 && v.array.data_type().is_integer() {
        return Err(value_error("round() does not support negative ndigits for integers"));
    }
    let factor = 10f64.powi(digits.unsigned_abs().min(f64::MAX_10_EXP as u64) as i32);
    round_with("round", v, |value| {
        let result = if digits > 0 {
            (value * factor).round_ties_even() / factor
        } else {
            (value / factor).round_ties_even() * factor
        };
        // more digits than the type has, there is nothing to round
        if digits > 0 && !result.is_finite() {
            value
        } else {
            result
        }
    })
}

/// Applies a function which has no effect on integers.
pub(crate) fn round_with(function: &str, v: &Value, f: impl Fn(f64) -> f64) -> PyResult<Value> {
    let array: ArrayRef = match v.array.data_type() {
        data_type if data_type.is_integer() || data_type.is_null() => v.array.clone(),
        DataType::Float32 => {
            let result: Float32Array = v.array.as_primitive::<Float32Type>().unary(|v| f(v.into()) as f32);
            Arc::new(result)
        }
        DataType::Float64 => {
            let result: Float64Array = v.array.as_primitive::<Float64Type>().unary(f);
            Arc::new(result)
        }
        other => return Err(type_error(format!("{function}() does not support type {other}"))),
    };
    Ok(like(v, array))
}

/// Square root, `NaN` for negative numbers.
pub(crate) fn sqrt(v: &Value) -> PyResult<Value> {
    // the result keeps precision of the argument
    let v = match v.array.data_type() {
        DataType::Float32 => v.clone(),
        _ => like(v, as_float("sqrt", v)?),
    };
    round_with("sqrt", &v, f64::sqrt)
}

fn as_float(function: &str, v: &Value) -> PyResult<ArrayRef> {
    match v.array.data_type() {
        data_type if data_type.is_numeric() || data_type.is_null() => {
            cast(&v.array, &DataType::Float64).map_err(arrow_error)
        }
        other => Err(type_error(format!("{function}() expects numbers, got {other}"))),
    }
}

pub(crate) fn power(l: &Value, r: &Value) -> PyResult<Value> {
    fn integers<T: ArrowPrimitiveType>(
        base: &PrimitiveArray<T>,
        exponent: &ArrayRef,
        pow: impl Fn(T::Native, u32) -> T::Native,
    ) -> Result<ArrayRef, ArrowError>
    where
        T::Native: TryInto<u32>,
    {
        let result: PrimitiveArray<T> = try_binary(base, exponent.as_primitive::<T>(), |base, exponent| {
            let exponent = exponent.try_into().map_err(|_| {
                ArrowError::ComputeError("integers can't be raised to a negative or a very large power".into())
            })?;
            Ok(pow(base, exponent))
        })?;
        Ok(Arc::new(result))
    }

    let len = common_len(&[l, r]);
    let array = if l.array.data_type().is_integer() && r.array.data_type().is_integer() {
        let (l, r) = coerce(Operator::Multiply, l, r)?;
        let (base, exponent) = (l.broadcast(len)?, r.broadcast(len)?);
        let base = base.as_ref();
        // overflow wraps around, as in other arithmetic functions
        let result = downcast_integer_array!(
            base => integers(base, &exponent, |base, exponent| base.wrapping_pow(exponent)),
            other => return Err(type_error(format!("power() does not support type {other}")))
        );
        result.map_err(arrow_error)?
    } else {
        let base = like(l, as_float("power", l)?).broadcast(len)?;
        let exponent = like(r, as_float("power", r)?).broadcast(len)?;
        let result: Float64Array = try_binary(
            base.as_primitive::<Float64Type>(),
            exponent.as_primitive::<Float64Type>(),
            |base, exponent| Ok(base.powf(exponent)),
        )
        .map_err(arrow_error)?;
        Arc::new(result)
    };
    Ok(both(l, r, array))
}

/// Selects `r` where `r op l`, `l` elsewhere. Null and `NaN` are selected only if there is nothing else.
pub(crate) fn select(op: Operator, l: &Value, r: &Value) -> PyResult<Value> {
    let (l, r) = coerce(op, l, r)?;
    let len = common_len(&[&l, &r]);
    let (left, right) = (Value::array(l.broadcast(len)?), Value::array(r.broadcast(len)?));

    let better = compare(op, &right, &left)?;
    // only `NaN` is not equal to itself
    let left_is_nan = compare(Operator::NotEq, &left, &left)?;
    let (better, left_is_nan) = (better.array.as_boolean(), left_is_nan.array.as_boolean());
    let is_true = |array: &BooleanArray, i| array.is_valid(i) && array.value(i);

    let (left_nulls, right_nulls) = (left.array.logical_nulls(), right.array.logical_nulls());
    let mask: BooleanArray = (0..len)
        .map(|i| {
            let left_is_null = left_nulls.as_ref().is_some_and(|nulls| nulls.is_null(i));
            let right_is_null = right_nulls.as_ref().is_some_and(|nulls| nulls.is_null(i));
            Some(!right_is_null && (left_is_null || is_true(left_is_nan, i) || is_true(better, i)))
        })
        .collect();
    let array = zip(&mask, &right.array, &left.array).map_err(arrow_error)?;
    Ok(both(&l, &r, array))
}

pub(crate) fn date_part(function: &str, v: &Value, part: DatePart) -> PyResult<Value> {
    let array = match v.array.data_type() {
        DataType::Null => v.array.clone(),
        DataType::Date32 | DataType::Date64 | DataType::Timestamp(_, _) => {
            temporal::date_part(&v.array, part).map_err(arrow_error)?
        }
        other => {
            return Err(type_error(format!(
                "{function}() expects dates or timestamps, got {other}"
            )));
        }
    };
    Ok(like(v, cast(&array, &DataType::Int64).map_err(arrow_error)?))
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::convert::from_python;
    use crate::pyarrow::compute;
    use datafusion::arrow::array::{Decimal128Array, NullArray};
    use monty_types::MontyObject;

    fn array<T>(values: impl IntoIterator<Item = Option<T>>, data_type: &str, object: fn(T) -> MontyObject) -> Value {
        let values: Vec<_> = values
            .into_iter()
            .map(|v| v.map_or_else(MontyObject::none, object))
            .collect();
        let values: Vec<_> = values.iter().map(|v| v.as_ref()).collect();
        Value::array(from_python(&values, Some(&parse_type(data_type).unwrap())).unwrap())
    }
    fn ints<const N: usize>(values: [Option<i64>; N]) -> Value {
        array(values, "int64", MontyObject::int)
    }
    fn floats<const N: usize>(values: [Option<f64>; N]) -> Value {
        array(values, "float64", MontyObject::float)
    }
    fn bools<const N: usize>(values: [Option<bool>; N]) -> Value {
        array(values, "bool", MontyObject::bool)
    }
    fn texts<const N: usize>(values: [Option<&str>; N], data_type: &str) -> Value {
        array(values, data_type, |v: &str| MontyObject::string(v))
    }
    fn scalar(value: Value) -> Value {
        assert_eq!(1, value.array.len());
        Value {
            is_scalar: true,
            ..value
        }
    }
    fn int(v: i64) -> Value {
        scalar(ints([Some(v)]))
    }
    fn float(v: f64) -> Value {
        scalar(floats([Some(v)]))
    }
    fn text(v: &str) -> Value {
        scalar(texts([Some(v)], "string"))
    }
    fn null() -> Value {
        Value::scalar(NullArray::new(1))
    }

    #[track_caller]
    fn check(name: &str, args: &[Value], expected: Value) {
        let result = compute(name, args).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(&expected.array, &result.array, "{name}");
        assert_eq!(expected.is_scalar, result.is_scalar, "{name}");
    }

    #[track_caller]
    fn check_error(name: &str, args: &[Value], expected: &str) {
        let error = compute(name, args).expect_err(name).to_string();
        assert!(error.contains(expected), "{name}: {error}");
    }

    #[test]
    fn null_functions() {
        let a = || ints([Some(1), None]);
        check("fill_null", &[a(), int(7)], ints([Some(1), Some(7)]));
        check("fill_null", &[a(), float(7.0)], ints([Some(1), Some(7)]));
        check("fill_null", &[a(), null()], a());
        check("fill_null", &[a(), ints([Some(8), Some(9)])], ints([Some(1), Some(9)]));
        check("fill_null", &[floats([None]), int(1)], floats([Some(1.0)]));
        check_error("fill_null", &[a(), float(0.5)], "can't fill Int64");
        check_error("fill_null", &[a(), text("1")], "can't fill Int64");
        let small = || array([None], "int8", MontyObject::int);
        check(
            "fill_null",
            &[small(), int(5)],
            array([Some(5)], "int8", MontyObject::int),
        );
        check_error("fill_null", &[small(), int(500)], "can't fill Int8");
        let single = || array([None], "float32", MontyObject::float);
        check(
            "fill_null",
            &[single(), float(0.1)],
            array([Some(0.1)], "float32", MontyObject::float),
        );
        for data_type in ["string", "large_string", "string_view"] {
            let filled = texts([Some("a"), Some("b")], data_type);
            check("fill_null", &[texts([Some("a"), None], data_type), text("b")], filled);
        }

        let b = ints([None, None]);
        check("coalesce", &[b.clone(), a(), int(3)], ints([Some(1), Some(3)]));
        check(
            "coalesce",
            &[b.clone(), null(), float(0.5)],
            floats([Some(0.5), Some(0.5)]),
        );
        check("coalesce", &[b.clone()], b);
        check("coalesce", &[null(), int(3)], int(3));
    }

    #[test]
    fn cast_function() {
        let a = || floats([Some(1.0), None]);
        check("cast", &[a(), text("int64")], ints([Some(1), None]));
        check("cast", &[a(), text("Int64")], ints([Some(1), None]));
        check("cast", &[text("12"), text("int64")], int(12));
        check_error("cast", &[floats([Some(1.5)]), text("int64")], "lose fractions");
        check_error("cast", &[floats([Some(f64::NAN)]), text("int64")], "");
        check_error("cast", &[ints([Some(300)]), text("int8")], "");
        check_error("cast", &[text("x"), text("int64")], "");
        check_error("cast", &[a(), text("number")], "unknown type 'number'");
        check_error("cast", &[a(), int(1)], "to be a string");
    }

    #[test]
    fn is_in_function() {
        let a = ints([Some(1), Some(2), None]);
        check(
            "is_in",
            &[a.clone(), ints([Some(2), Some(5)])],
            bools([Some(false), Some(true), Some(false)]),
        );
        check(
            "is_in",
            &[a.clone(), ints([Some(1), None])],
            bools([Some(true), Some(false), Some(true)]),
        );
        check(
            "is_in",
            &[a.clone(), floats([Some(1.0), Some(2.5)])],
            bools([Some(true), Some(false), Some(false)]),
        );
        let empty = Value::array(Arc::new(NullArray::new(0)));
        check("is_in", &[a.clone(), empty], bools([Some(false); 3]));
        check_error("is_in", &[a, int(1)], "a list or an array");
        let words = texts([Some("a"), Some("b")], "string_view");
        let set = texts([Some("b")], "string");
        check("is_in", &[words, set], bools([Some(false), Some(true)]));
    }

    #[test]
    fn string_functions() {
        for data_type in ["string", "large_string", "string_view"] {
            let a = || texts([Some(" Žuta "), None, Some("")], data_type);
            check("utf8_lower", &[a()], texts([Some(" žuta "), None, Some("")], data_type));
            check("utf8_upper", &[a()], texts([Some(" ŽUTA "), None, Some("")], data_type));
            check(
                "utf8_trim_whitespace",
                &[a()],
                texts([Some("Žuta"), None, Some("")], data_type),
            );
            let lengths = array([Some(6), None, Some(0)], "int32", MontyObject::int);
            check("utf8_length", &[a()], lengths);

            let matches = |v| bools([Some(v), None, Some(false)]);
            check("starts_with", &[a(), text(" Ž")], matches(true));
            check("starts_with", &[a(), text("Ž")], matches(false));
            check("ends_with", &[a(), text("a ")], matches(true));
            check("match_substring", &[a(), text("ut")], matches(true));
            // these are not wildcards
            check("match_substring", &[a(), text("%")], matches(false));
            check("starts_with", &[a(), null()], bools([None; 3]));
        }
        check("utf8_lower", &[text("A")], text("a"));
        check("utf8_lower", &[null()], null());
        check_error("utf8_lower", &[int(1)], "expects strings, got Int64");
        check_error("starts_with", &[text("1"), int(1)], "expects strings, got Int64");
    }

    #[test]
    fn rounding_functions() {
        let a = || floats([Some(0.5), Some(1.5), Some(-2.5), None]);
        check("round", &[a()], floats([Some(0.0), Some(2.0), Some(-2.0), None]));
        check("floor", &[a()], floats([Some(0.0), Some(1.0), Some(-3.0), None]));
        check("ceil", &[a()], floats([Some(1.0), Some(2.0), Some(-2.0), None]));
        check("round", &[float(1.234), int(2)], float(1.23));
        check("round", &[float(1234.0), int(-2)], float(1200.0));
        check("round", &[float(1.5), int(1000)], float(1.5));
        check("round", &[float(1.5), int(-1000)], float(0.0));
        check("round", &[ints([Some(3), None])], ints([Some(3), None]));
        let single = |v| array([Some(v)], "float32", MontyObject::float);
        check("round", &[single(2.5)], single(2.0));
        check_error("round", &[int(15), int(-1)], "negative ndigits");
        check_error("round", &[float(1.5), float(1.0)], "to be an integer");
        check_error("floor", &[text("1.5")], "does not support type Utf8");
    }

    #[test]
    fn power_functions() {
        check("sqrt", &[ints([Some(9), None])], floats([Some(3.0), None]));
        check("sqrt", &[float(2.25)], float(1.5));
        let result = compute("sqrt", &[float(-1.0)]).unwrap();
        assert!(result.array.as_primitive::<Float64Type>().value(0).is_nan());
        let decimal = Decimal128Array::from(vec![225]).with_precision_and_scale(5, 2).unwrap();
        check("sqrt", &[Value::array(Arc::new(decimal))], floats([Some(1.5)]));

        check("power", &[ints([Some(3), None]), int(2)], ints([Some(9), None]));
        check("power", &[int(2), ints([Some(3), Some(0)])], ints([Some(8), Some(1)]));
        check("power", &[int(2), int(64)], int(0));
        check("power", &[ints([Some(4)]), float(0.5)], floats([Some(2.0)]));
        check("power", &[float(2.0), int(-1)], float(0.5));
        check_error("power", &[int(2), int(-1)], "negative");
        check_error("power", &[text("2"), int(2)], "expects numbers");
    }

    #[test]
    fn element_wise_functions() {
        let (a, b) = (
            ints([Some(1), Some(5), None, None]),
            ints([Some(3), Some(2), Some(4), None]),
        );
        let args = || [a.clone(), b.clone()];
        check("min_element_wise", &args(), ints([Some(1), Some(2), Some(4), None]));
        check("max_element_wise", &args(), ints([Some(3), Some(5), Some(4), None]));
        check(
            "max_element_wise",
            &[a.clone(), b.clone(), int(4)],
            ints([Some(4), Some(5), Some(4), Some(4)]),
        );
        check(
            "min_element_wise",
            &[a.clone(), null(), float(1.5)],
            floats([Some(1.0), Some(1.5), Some(1.5), Some(1.5)]),
        );
        for name in ["min_element_wise", "max_element_wise"] {
            check(name, &[floats([Some(f64::NAN)]), float(1.0)], floats([Some(1.0)]));
            check(name, &[floats([Some(1.0)]), float(f64::NAN)], floats([Some(1.0)]));
            check(name, std::slice::from_ref(&a), a.clone());
        }
        check("max_element_wise", &[text("a"), text("b")], text("b"));
        check_error("max_element_wise", &[a.clone(), ints([Some(1)])], "different lengths");
    }

    #[test]
    fn date_functions() {
        let days = || {
            let text = texts([Some("2024-02-29"), None, Some("1969-12-31")], "string");
            like(&text, cast(&text.array, &DataType::Date32).unwrap())
        };
        let timestamps = || {
            like(
                &days(),
                cast(&days().array, &parse_type("Timestamp(ns)").unwrap()).unwrap(),
            )
        };
        for values in [days(), timestamps()] {
            check("year", &[values.clone()], ints([Some(2024), None, Some(1969)]));
            check("month", &[values.clone()], ints([Some(2), None, Some(12)]));
            check("day", &[values], ints([Some(29), None, Some(31)]));
        }
        check_error("year", &[int(1)], "expects dates or timestamps");
    }
}

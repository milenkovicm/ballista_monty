//! Conversion between arrow arrays and python values.
//!
//! Conversion to arrow is strict, a value which can't be represented exactly is an error.
//!
//! Functions here recurse only as deep as the [DataType] is nested. Nesting of python values
//! is controlled by the function, following it could overflow the stack and kill the process.

use crate::pyarrow::{PyResult, arrow_error, type_error, value_error};
use chrono::{DateTime, Datelike, NaiveDate, NaiveDateTime, Offset, TimeDelta, Timelike};
use datafusion::arrow::array::{
    Array, ArrayAccessor, ArrayIter, ArrayRef, ArrowPrimitiveType, AsArray, BinaryArray, BinaryViewArray, BooleanArray,
    Float64Array, LargeBinaryArray, LargeStringArray, ListArray, NullArray, PrimitiveArray, StringArray,
    StringViewArray, downcast_integer_array, timezone::Tz,
};
use datafusion::arrow::buffer::{NullBuffer, OffsetBuffer};
use datafusion::arrow::compute::{CastOptions, cast, cast_with_options};
use datafusion::arrow::datatypes::{
    ArrowTimestampType, DataType, Date32Type, Decimal32Type, Decimal64Type, Decimal128Type, Decimal256Type,
    DecimalType, Float32Type, Float64Type, Int8Type, Int16Type, Int32Type, Int64Type, TimeUnit,
    TimestampMicrosecondType, TimestampMillisecondType, TimestampNanosecondType, TimestampSecondType, UInt8Type,
    UInt16Type, UInt32Type, UInt64Type,
};
use monty_types::unstable::{MontyNode, node};
use monty_types::{MontyDate, MontyDateTime, MontyObject, ObjectRef};
use std::str::FromStr;
use std::sync::Arc;

/// Types are parsed recursively, the limit keeps nesting shallow.
const MAX_TYPE_NAME: usize = 64;

/// Fails instead of replacing values which can't be converted with nulls.
pub(crate) const STRICT: CastOptions<'static> = CastOptions {
    safe: false,
    format_options: datafusion::arrow::util::display::FormatOptions::new(),
};

/// Parses pyarrow (`string`) or arrow (`Utf8`) name of a type.
pub(crate) fn parse_type(name: &str) -> PyResult<DataType> {
    Ok(match name {
        "null" => DataType::Null,
        "bool" => DataType::Boolean,
        "int8" => DataType::Int8,
        "int16" => DataType::Int16,
        "int32" => DataType::Int32,
        "int64" => DataType::Int64,
        "uint8" => DataType::UInt8,
        "uint16" => DataType::UInt16,
        "uint32" => DataType::UInt32,
        "uint64" => DataType::UInt64,
        "float" | "float32" => DataType::Float32,
        "double" | "float64" => DataType::Float64,
        "string" | "utf8" => DataType::Utf8,
        "large_string" => DataType::LargeUtf8,
        "string_view" => DataType::Utf8View,
        "binary" => DataType::Binary,
        "date32" => DataType::Date32,
        _ if name.len() > MAX_TYPE_NAME => return Err(value_error("type name is too long")),
        _ => DataType::from_str(name).map_err(|_| value_error(format!("unknown type '{name}'")))?,
    })
}

/// Creates a list with an element for each value of the array.
pub(crate) fn to_python(array: &ArrayRef) -> PyResult<MontyObject> {
    to_objects(array).map(MontyObject::list)
}

fn to_objects(array: &ArrayRef) -> PyResult<Vec<MontyObject>> {
    let array = array.as_ref();
    match array.data_type() {
        DataType::Null => Ok(vec![MontyObject::none(); array.len()]),
        DataType::Boolean => each(array.as_boolean(), |v| Ok(MontyObject::bool(v))),
        // the only integer which might not fit
        DataType::UInt64 => each(array.as_primitive::<UInt64Type>(), |v| {
            Ok(i64::try_from(v).map_or_else(|_| MontyObject::bigint(v.into()), MontyObject::int))
        }),
        data_type if data_type.is_integer() => downcast_integer_array!(
            array => each(array, |v| Ok(MontyObject::int(v as i64))),
            _ => unreachable!("all integers are handled")
        ),
        DataType::Float16 => to_objects(&cast(array, &DataType::Float64).map_err(arrow_error)?),
        DataType::Float32 => each(array.as_primitive::<Float32Type>(), |v| {
            Ok(MontyObject::float(v.into()))
        }),
        DataType::Float64 => each(array.as_primitive::<Float64Type>(), |v| Ok(MontyObject::float(v))),
        DataType::Decimal32(_, _) => Ok(decimals::<Decimal32Type>(array)),
        DataType::Decimal64(_, _) => Ok(decimals::<Decimal64Type>(array)),
        DataType::Decimal128(_, _) => Ok(decimals::<Decimal128Type>(array)),
        DataType::Decimal256(_, _) => Ok(decimals::<Decimal256Type>(array)),
        DataType::Utf8 => each(array.as_string::<i32>(), |v| Ok(MontyObject::string(v))),
        DataType::LargeUtf8 => each(array.as_string::<i64>(), |v| Ok(MontyObject::string(v))),
        DataType::Utf8View => each(array.as_string_view(), |v| Ok(MontyObject::string(v))),
        DataType::Binary => each(array.as_binary::<i32>(), |v| Ok(MontyObject::bytes(v))),
        DataType::LargeBinary => each(array.as_binary::<i64>(), |v| Ok(MontyObject::bytes(v))),
        DataType::BinaryView => each(array.as_binary_view(), |v| Ok(MontyObject::bytes(v))),
        DataType::Date32 => each(array.as_primitive::<Date32Type>(), |v| {
            let date = NaiveDate::default()
                .checked_add_signed(TimeDelta::days(v.into()))
                .filter(|date| is_python_year(date.year()))
                .ok_or_else(|| value_error("date is out of range"))?;
            Ok(MontyObject::date(MontyDate {
                year: date.year(),
                month: date.month() as u8,
                day: date.day() as u8,
            }))
        }),
        DataType::Timestamp(unit, tz) => {
            let tz = tz.as_deref();
            match unit {
                TimeUnit::Second => timestamps::<TimestampSecondType>(array, tz),
                TimeUnit::Millisecond => timestamps::<TimestampMillisecondType>(array, tz),
                TimeUnit::Microsecond => timestamps::<TimestampMicrosecondType>(array, tz),
                TimeUnit::Nanosecond => timestamps::<TimestampNanosecondType>(array, tz),
            }
        }
        DataType::List(_) => each(array.as_list::<i32>(), |v| to_python(&v)),
        DataType::Dictionary(_, values) => to_objects(&cast(array, values).map_err(arrow_error)?),
        other => Err(unsupported(other)),
    }
}

fn each<A: ArrayAccessor>(array: A, convert: impl Fn(A::Item) -> PyResult<MontyObject>) -> PyResult<Vec<MontyObject>> {
    ArrayIter::new(array)
        .map(|value| value.map_or_else(|| Ok(MontyObject::none()), &convert))
        .collect()
}

fn decimals<T: DecimalType>(array: &dyn Array) -> Vec<MontyObject> {
    let array = array.as_primitive::<T>();
    (0..array.len())
        .map(|i| match array.is_null(i) {
            true => MontyObject::none(),
            false => MontyObject::decimal(array.value_as_string(i)),
        })
        .collect()
}

fn timestamps<T: ArrowTimestampType>(array: &dyn Array, tz: Option<&str>) -> PyResult<Vec<MontyObject>> {
    let array = array.as_primitive::<T>();
    let zone = tz.map(Tz::from_str).transpose().map_err(arrow_error)?;
    let convert = |i| {
        let (local, offset) = match zone {
            None => (array.value_as_datetime(i), None),
            Some(zone) => {
                let value: Option<DateTime<Tz>> = array.value_as_datetime_with_tz(i, zone);
                let offset = value.map(|v| v.offset().fix().local_minus_utc());
                (value.map(|v| v.naive_local()), offset)
            }
        };
        let local = local
            .filter(|v| is_python_year(v.year()))
            .ok_or_else(|| value_error("timestamp is out of range"))?;
        if local.nanosecond() % 1000 != 0 {
            return Err(value_error(format!(
                "timestamp {local} has nanoseconds, which python does not support, cast it to 'Timestamp(us)' first"
            )));
        }
        Ok(MontyObject::datetime(MontyDateTime {
            year: local.year(),
            month: local.month() as u8,
            day: local.day() as u8,
            hour: local.hour() as u8,
            minute: local.minute() as u8,
            second: local.second() as u8,
            microsecond: local.nanosecond() / 1000,
            offset_seconds: offset,
            timezone_name: tz.map(str::to_owned),
        }))
    };
    (0..array.len())
        .map(|i| match array.is_null(i) {
            true => Ok(MontyObject::none()),
            false => convert(i),
        })
        .collect()
}

fn is_python_year(year: i32) -> bool {
    (1..=9999).contains(&year)
}

/// Creates an array with an element for each python value.
///
/// Type is inferred from values if it's not provided, nested lists are not supported in that case.
pub(crate) fn from_python(values: &[ObjectRef<'_>], data_type: Option<&DataType>) -> PyResult<ArrayRef> {
    match data_type {
        Some(data_type) => build(values, data_type),
        None => build(values, &infer(values)?),
    }
}

fn build(values: &[ObjectRef<'_>], to: &DataType) -> PyResult<ArrayRef> {
    Ok(match to {
        DataType::Null => {
            convert(values, to, |_| Ok(None::<()>))?;
            Arc::new(NullArray::new(values.len()))
        }
        DataType::Boolean => Arc::new(BooleanArray::from(convert(values, to, |v| match node(v) {
            MontyNode::Bool(v) => Ok(Some(*v)),
            _ => Ok(None),
        })?)),
        DataType::Int8 => integers::<Int8Type>(values, to)?,
        DataType::Int16 => integers::<Int16Type>(values, to)?,
        DataType::Int32 => integers::<Int32Type>(values, to)?,
        DataType::Int64 => integers::<Int64Type>(values, to)?,
        DataType::UInt8 => integers::<UInt8Type>(values, to)?,
        DataType::UInt16 => integers::<UInt16Type>(values, to)?,
        DataType::UInt32 => integers::<UInt32Type>(values, to)?,
        DataType::UInt64 => integers::<UInt64Type>(values, to)?,
        DataType::Float16 | DataType::Float32 | DataType::Float64 => {
            let array = Float64Array::from(convert(values, to, |v| match node(v) {
                MontyNode::Float(_) | MontyNode::Int(_) | MontyNode::BigInt(_) => Ok(v.as_float()),
                _ => Ok(None),
            })?);
            cast(&array, to).map_err(arrow_error)?
        }
        DataType::Decimal32(_, _)
        | DataType::Decimal64(_, _)
        | DataType::Decimal128(_, _)
        | DataType::Decimal256(_, _) => {
            let scale = match to {
                DataType::Decimal32(_, scale)
                | DataType::Decimal64(_, scale)
                | DataType::Decimal128(_, scale)
                | DataType::Decimal256(_, scale) => i64::from(*scale),
                _ => unreachable!("not a decimal"),
            };
            let array = StringArray::from(convert(values, to, |v| match node(v) {
                // arrow would round it
                MontyNode::Decimal(v) if fraction_digits(v) > scale => Err(value_error(format!(
                    "decimal {v} has too many digits for {to}, round it first"
                ))),
                MontyNode::Decimal(v) => Ok(Some(v.clone())),
                MontyNode::Int(v) => Ok(Some(v.to_string())),
                MontyNode::BigInt(v) => Ok(Some(v.to_string())),
                _ => Ok(None),
            })?);
            cast_with_options(&array, to, &STRICT).map_err(arrow_error)?
        }
        DataType::Utf8 => Arc::new(StringArray::from(strings(values, to)?)),
        DataType::LargeUtf8 => Arc::new(LargeStringArray::from(strings(values, to)?)),
        DataType::Utf8View => Arc::new(StringViewArray::from(strings(values, to)?)),
        DataType::Binary => Arc::new(BinaryArray::from(bytes(values, to)?)),
        DataType::LargeBinary => Arc::new(LargeBinaryArray::from(bytes(values, to)?)),
        DataType::BinaryView => Arc::new(BinaryViewArray::from(bytes(values, to)?)),
        DataType::Date32 => Arc::new(PrimitiveArray::<Date32Type>::from(convert(
            values,
            to,
            |v| match node(v) {
                MontyNode::Date(v) => Ok(Some(Date32Type::from_naive_date(naive_date(v.year, v.month, v.day)?))),
                _ => Ok(None),
            },
        )?)),
        DataType::Timestamp(unit, tz) => {
            let has_tz = tz.is_some();
            match unit {
                TimeUnit::Second => timestamps_from::<TimestampSecondType>(values, to, has_tz)?,
                TimeUnit::Millisecond => timestamps_from::<TimestampMillisecondType>(values, to, has_tz)?,
                TimeUnit::Microsecond => timestamps_from::<TimestampMicrosecondType>(values, to, has_tz)?,
                TimeUnit::Nanosecond => timestamps_from::<TimestampNanosecondType>(values, to, has_tz)?,
            }
        }
        DataType::List(field) => {
            let lists = convert(values, to, |v| Ok(list_items(v)))?;
            let nulls = NullBuffer::from_iter(lists.iter().map(Option::is_some));
            let offsets = OffsetBuffer::from_lengths(lists.iter().map(|v| v.as_ref().map_or(0, Vec::len)));
            let items: Vec<_> = lists.into_iter().flatten().flatten().collect();
            let items = build(&items, field.data_type())?;
            Arc::new(ListArray::try_new(field.clone(), offsets, items, Some(nulls)).map_err(arrow_error)?)
        }
        other => return Err(unsupported(other)),
    })
}

/// Converts values which are not `None`. `f` returns `None` if it does not support the value.
fn convert<'a, T>(
    values: &[ObjectRef<'a>],
    to: &DataType,
    f: impl Fn(ObjectRef<'a>) -> PyResult<Option<T>>,
) -> PyResult<Vec<Option<T>>> {
    values
        .iter()
        .map(|value| match node(*value) {
            MontyNode::None => Ok(None),
            _ => f(*value)?
                .map(Some)
                .ok_or_else(|| type_error(format!("can't convert '{}' to {to}", value.type_name()))),
        })
        .collect()
}

fn integers<T: ArrowPrimitiveType>(values: &[ObjectRef<'_>], to: &DataType) -> PyResult<ArrayRef>
where
    T::Native: TryFrom<i128>,
{
    let values = convert(values, to, |v| {
        let number = match node(v) {
            MontyNode::Int(v) => Some(i128::from(*v)),
            MontyNode::BigInt(v) => i128::try_from(v).ok(),
            _ => return Ok(None),
        };
        number
            .and_then(|v| T::Native::try_from(v).ok())
            .map(Some)
            .ok_or_else(|| value_error(format!("integer is out of range for {to}")))
    })?;
    Ok(Arc::new(PrimitiveArray::<T>::from_iter(values)))
}

/// Number of digits after the decimal point, without trailing zeros. Negative if the number
/// ends with zeros, like in `1E+3`.
fn fraction_digits(decimal: &str) -> i64 {
    let (mantissa, exponent) = decimal.split_once('E').unwrap_or((decimal, "0"));
    let fraction = mantissa.split_once('.').map_or("", |(_, fraction)| fraction);
    let digits = fraction.trim_end_matches('0').len() as i64;
    digits.saturating_sub(exponent.parse().unwrap_or(0))
}

fn strings<'a>(values: &[ObjectRef<'a>], to: &DataType) -> PyResult<Vec<Option<&'a str>>> {
    convert(values, to, |v| match node(v) {
        MontyNode::String(_) => Ok(v.as_str()),
        _ => Ok(None),
    })
}

fn bytes<'a>(values: &[ObjectRef<'a>], to: &DataType) -> PyResult<Vec<Option<&'a [u8]>>> {
    convert(values, to, |v| match node(v) {
        MontyNode::Bytes(v) => Ok(Some(v.as_slice())),
        _ => Ok(None),
    })
}

fn timestamps_from<T: ArrowTimestampType>(values: &[ObjectRef<'_>], to: &DataType, has_tz: bool) -> PyResult<ArrayRef> {
    let values = convert(values, to, |v| {
        let MontyNode::DateTime(v) = node(v) else {
            return Ok(None);
        };
        if v.offset_seconds.is_some() != has_tz {
            let kind = if has_tz { "without" } else { "with" };
            return Err(type_error(format!("can't convert datetime {kind} timezone to {to}")));
        }
        let local: NaiveDateTime = naive_date(v.year, v.month, v.day)?
            .and_hms_micro_opt(v.hour.into(), v.minute.into(), v.second.into(), v.microsecond)
            .ok_or_else(|| value_error("invalid datetime"))?;
        let micros = local.and_utc().timestamp_micros() - i64::from(v.offset_seconds.unwrap_or(0)) * 1_000_000;
        let value = match T::UNIT {
            TimeUnit::Second => (micros % 1_000_000 == 0).then_some(micros / 1_000_000),
            TimeUnit::Millisecond => (micros % 1000 == 0).then_some(micros / 1000),
            TimeUnit::Microsecond => Some(micros),
            TimeUnit::Nanosecond => micros.checked_mul(1000),
        };
        value
            .map(Some)
            .ok_or_else(|| value_error(format!("datetime {local} can't be stored as {to}")))
    })?;
    let array = PrimitiveArray::<T>::from_iter(values).with_data_type(to.clone());
    Ok(Arc::new(array))
}

fn naive_date(year: i32, month: u8, day: u8) -> PyResult<NaiveDate> {
    NaiveDate::from_ymd_opt(year, month.into(), day.into()).ok_or_else(|| value_error("invalid date"))
}

/// Elements of a list or a tuple.
pub(crate) fn list_items(value: ObjectRef<'_>) -> Option<Vec<ObjectRef<'_>>> {
    match node(value) {
        MontyNode::List(_) | MontyNode::Tuple(_) => value.items(),
        _ => None,
    }
}

fn infer(values: &[ObjectRef<'_>]) -> PyResult<DataType> {
    let mut result = DataType::Null;
    for value in values {
        let data_type = match node(*value) {
            MontyNode::None => continue,
            MontyNode::Bool(_) => DataType::Boolean,
            MontyNode::Int(_) | MontyNode::BigInt(_) => DataType::Int64,
            MontyNode::Float(_) => DataType::Float64,
            MontyNode::String(_) => DataType::Utf8,
            MontyNode::Bytes(_) => DataType::Binary,
            MontyNode::Date(_) => DataType::Date32,
            MontyNode::DateTime(v) => {
                let tz = v.offset_seconds.map(|_| Arc::from("+00:00"));
                DataType::Timestamp(TimeUnit::Microsecond, tz)
            }
            MontyNode::Decimal(v) if v.bytes().all(|b| matches!(b, b'0'..=b'9' | b'.' | b'-')) => {
                let scale = v.split_once('.').map_or(0, |(_, fraction)| fraction.len());
                let scale = i8::try_from(scale)
                    .ok()
                    .filter(|scale| *scale <= 38)
                    .ok_or_else(|| value_error("decimal has too many digits"))?;
                DataType::Decimal128(38, scale)
            }
            MontyNode::List(_) | MontyNode::Tuple(_) => {
                return Err(type_error(
                    "type of nested lists can't be inferred, it has to be provided",
                ));
            }
            _ => return Err(type_error(format!("type '{}' is not supported", value.type_name()))),
        };
        result = match (result, data_type) {
            (DataType::Null, new) => new,
            (old, new) if old == new => old,
            (DataType::Int64, DataType::Float64) | (DataType::Float64, DataType::Int64) => DataType::Float64,
            (DataType::Int64, new @ DataType::Decimal128(_, _)) => new,
            (old @ DataType::Decimal128(_, _), DataType::Int64) => old,
            (DataType::Decimal128(p, a), DataType::Decimal128(_, b)) => DataType::Decimal128(p, a.max(b)),
            (old, new) => return Err(type_error(format!("can't mix {old} and {new} values"))),
        };
    }
    Ok(result)
}

fn unsupported(data_type: &DataType) -> monty_types::MontyException {
    type_error(format!("values of type {data_type} are not supported in python"))
}

#[cfg(test)]
mod test {
    use super::*;

    fn convert_list(values: &MontyObject, data_type: Option<&DataType>) -> PyResult<ArrayRef> {
        from_python(&values.as_ref().items().unwrap(), data_type)
    }

    /// Creates an array by parsing strings.
    fn parse(values: &[Option<&str>], data_type: &DataType) -> ArrayRef {
        cast_with_options(&StringArray::from(values.to_vec()), data_type, &STRICT).unwrap()
    }

    #[track_caller]
    fn check_error(value: MontyObject, data_type: &DataType, expected: &str) {
        let error = convert_list(&MontyObject::list([value]), Some(data_type))
            .unwrap_err()
            .to_string();
        assert!(error.contains(expected), "{data_type}: {error}");
    }

    fn datetime(offset_seconds: Option<i32>, microsecond: u32) -> MontyObject {
        MontyObject::datetime(MontyDateTime {
            year: 2024,
            month: 5,
            day: 6,
            hour: 7,
            minute: 8,
            second: 9,
            microsecond,
            offset_seconds,
            timezone_name: None,
        })
    }

    #[test]
    fn round_trip() {
        let decimal = [Some("1.20"), None, Some("-0.05")];
        let time = [Some("2024-02-29T01:02:03"), None, Some("1969-12-31T23:59:59")];
        for (name, values) in [
            ("bool", [Some("true"), None, Some("false")]),
            ("int8", [Some("-128"), None, Some("127")]),
            ("int16", [Some("-32768"), None, Some("32767")]),
            ("int32", [Some("-2147483648"), None, Some("2147483647")]),
            (
                "int64",
                [Some("-9223372036854775808"), None, Some("9223372036854775807")],
            ),
            ("uint8", [Some("0"), None, Some("255")]),
            ("uint16", [Some("0"), None, Some("65535")]),
            ("uint32", [Some("0"), None, Some("4294967295")]),
            ("uint64", [Some("0"), None, Some("18446744073709551615")]),
            ("Float16", [Some("1.5"), None, Some("-2")]),
            ("float32", [Some("0.1"), None, Some("-2")]),
            ("float64", [Some("0.1"), None, Some("-2")]),
            ("Decimal32(5, 2)", decimal),
            ("Decimal64(12, 2)", decimal),
            ("Decimal128(20, 2)", decimal),
            ("Decimal256(50, 2)", decimal),
            ("string", [Some("Ž"), None, Some("")]),
            ("large_string", [Some("Ž"), None, Some("")]),
            ("string_view", [Some("Ž, longer than 12 bytes"), None, Some("")]),
            ("binary", [Some("a"), None, Some("")]),
            ("LargeBinary", [Some("a"), None, Some("")]),
            ("BinaryView", [Some("a"), None, Some("")]),
            ("date32", [Some("2024-02-29"), None, Some("1969-12-31")]),
            ("Timestamp(s)", time),
            ("Timestamp(ms)", time),
            ("Timestamp(us)", time),
            ("Timestamp(ns)", time),
            ("Timestamp(us, \"+02:00\")", time),
            ("Timestamp(ns, \"Europe/Belgrade\")", time),
        ] {
            let data_type = parse_type(name).unwrap();
            for values in [&values[..], &values[..0], &[None, None]] {
                let array = parse(values, &data_type);
                let list = to_python(&array).unwrap();
                assert_eq!(&array, &convert_list(&list, Some(&data_type)).unwrap(), "{name}");
            }
        }
    }

    #[test]
    fn round_trip_lists() {
        let list = |items: Vec<MontyObject>| MontyObject::list(items);
        let values = list(vec![
            list(vec![MontyObject::int(1), MontyObject::none()]),
            MontyObject::none(),
            list(vec![]),
            list(vec![MontyObject::int(2)]),
        ]);
        let inner = DataType::new_list(DataType::Int32, true);
        let array = convert_list(&values, Some(&inner)).unwrap();
        assert_eq!((4, 1), (array.len(), array.null_count()));
        assert_eq!(values, to_python(&array).unwrap());
        // sliced arrays have an offset
        assert_eq!(
            list(vec![list(vec![]), list(vec![MontyObject::int(2)])]),
            to_python(&array.slice(2, 2)).unwrap()
        );

        let nested = list(vec![values, MontyObject::none()]);
        let array = convert_list(&nested, Some(&DataType::new_list(inner, true))).unwrap();
        assert_eq!(nested, to_python(&array).unwrap());
        check_error(
            MontyObject::int(1),
            &DataType::new_list(DataType::Int32, true),
            "can't convert 'int'",
        );
    }

    #[test]
    fn dictionary_is_read_as_values() {
        let data_type = parse_type("Dictionary(Int32, Utf8)").unwrap();
        let array = parse(&[Some("a"), None, Some("a")], &data_type);
        let expected = MontyObject::list([MontyObject::string("a"), MontyObject::none(), MontyObject::string("a")]);
        assert_eq!(expected, to_python(&array).unwrap());
    }

    #[test]
    fn rejects_values_which_do_not_fit() {
        let (int, float, text) = (MontyObject::int, MontyObject::float, |v: &str| MontyObject::string(v));
        check_error(int(128), &DataType::Int8, "out of range for Int8");
        check_error(int(-1), &DataType::UInt64, "out of range for UInt64");
        check_error(
            MontyObject::bigint(u64::MAX.into()),
            &DataType::Int64,
            "out of range for Int64",
        );
        check_error(
            MontyObject::bigint((u128::MAX).into()),
            &DataType::Int64,
            "out of range for Int64",
        );
        check_error(float(1.0), &DataType::Int64, "can't convert 'float' to Int64");
        check_error(
            MontyObject::bool(true),
            &DataType::Int64,
            "can't convert 'bool' to Int64",
        );
        check_error(
            MontyObject::bool(true),
            &DataType::Float64,
            "can't convert 'bool' to Float64",
        );
        check_error(text("1"), &DataType::Float64, "can't convert 'str' to Float64");
        check_error(int(1), &DataType::Utf8, "can't convert 'int' to Utf8");
        check_error(int(1), &DataType::Boolean, "can't convert 'int' to Boolean");
        check_error(int(1), &DataType::Null, "can't convert 'int' to Null");

        let decimal = DataType::Decimal128(4, 2);
        check_error(int(1000), &decimal, "");
        check_error(float(1.5), &decimal, "can't convert 'float'");
        check_error(MontyObject::decimal("NaN"), &decimal, "");
        check_error(MontyObject::decimal("1.234"), &decimal, "too many digits");
        check_error(MontyObject::decimal("1.2E-7"), &decimal, "too many digits");
        check_error(MontyObject::decimal("1E+30"), &decimal, "");

        let timestamp = |unit, tz: Option<&str>| DataType::Timestamp(unit, tz.map(Arc::from));
        check_error(
            datetime(None, 0),
            &timestamp(TimeUnit::Second, Some("UTC")),
            "without timezone",
        );
        check_error(
            datetime(Some(0), 0),
            &timestamp(TimeUnit::Second, None),
            "with timezone",
        );
        check_error(
            datetime(None, 1000),
            &timestamp(TimeUnit::Second, None),
            "can't be stored",
        );
        check_error(
            datetime(None, 1),
            &timestamp(TimeUnit::Millisecond, None),
            "can't be stored",
        );
        check_error(datetime(None, 1), &DataType::Date32, "can't convert 'datetime");
        check_error(int(1), &DataType::Duration(TimeUnit::Second), "not supported");
    }

    #[test]
    fn rejects_timestamps_python_does_not_support() {
        let error = |array: ArrayRef| to_python(&array).unwrap_err().to_string();
        let nanos = PrimitiveArray::<TimestampNanosecondType>::from(vec![1]);
        assert!(error(Arc::new(nanos)).contains("nanoseconds"));
        let late = PrimitiveArray::<TimestampSecondType>::from(vec![i64::MAX, 253_402_300_800]);
        assert!(error(Arc::new(late.slice(0, 1))).contains("out of range"));
        assert!(error(Arc::new(late.slice(1, 1))).contains("out of range"));
        let late = PrimitiveArray::<Date32Type>::from(vec![i32::MAX]);
        assert!(error(Arc::new(late)).contains("out of range"));
    }

    #[test]
    fn decimals_with_exponent() {
        let values = MontyObject::list([MontyObject::decimal("1E+3"), MontyObject::decimal("1.50")]);
        let data_type = DataType::Decimal128(10, 1);
        let array = convert_list(&values, Some(&data_type)).unwrap();
        assert_eq!(&parse(&[Some("1000"), Some("1.5")], &data_type), &array);
    }

    #[test]
    fn infers_types() {
        let (int, float, none) = (MontyObject::int, MontyObject::float, MontyObject::none);
        let decimal = |v: &str| MontyObject::decimal(v);
        let utc = DataType::Timestamp(TimeUnit::Microsecond, Some("+00:00".into()));
        for (values, expected) in [
            (vec![], DataType::Null),
            (vec![none()], DataType::Null),
            (vec![none(), int(1)], DataType::Int64),
            (vec![int(1), float(0.5), int(2)], DataType::Float64),
            (vec![MontyObject::string("a")], DataType::Utf8),
            (
                vec![decimal("1.5"), int(1), decimal("-1.25")],
                DataType::Decimal128(38, 2),
            ),
            (vec![datetime(Some(3600), 0), datetime(Some(0), 0)], utc),
        ] {
            let array = convert_list(&MontyObject::list(values), None).unwrap();
            assert_eq!(&expected, array.data_type());
        }
        for (values, expected) in [
            (vec![int(1), MontyObject::string("a")], "can't mix Int64 and Utf8"),
            (vec![int(1), MontyObject::bool(true)], "can't mix"),
            (vec![datetime(Some(0), 0), datetime(None, 0)], "can't mix"),
            (vec![MontyObject::list([int(1)])], "can't be inferred"),
            (vec![MontyObject::dict([])], "'dict' is not supported"),
            (vec![decimal("NaN")], "not supported"),
        ] {
            let error = convert_list(&MontyObject::list(values), None).unwrap_err().to_string();
            assert!(error.contains(expected), "{error}");
        }
    }

    #[test]
    fn type_names() {
        for (name, expected) in [
            ("double", DataType::Float64),
            ("float", DataType::Float32),
            ("string", DataType::Utf8),
            ("Utf8View", DataType::Utf8View),
            ("List(Int64)", DataType::new_list(DataType::Int64, true)),
        ] {
            assert_eq!(expected, parse_type(name).unwrap(), "{name}");
        }
        assert!(parse_type("nothing").unwrap_err().to_string().contains("unknown type"));
        assert!(
            parse_type(&"List(".repeat(100_000))
                .unwrap_err()
                .to_string()
                .contains("too long")
        );
    }
}

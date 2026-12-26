use crate::sandbox;
use datafusion::arrow::array::new_empty_array;
use datafusion::arrow::compute::cast;
use datafusion::arrow::datatypes::DataType;
use datafusion::common::{Result, ScalarValue, exec_err, plan_datafusion_err, plan_err};
use datafusion::logical_expr::{ColumnarValue, ScalarFunctionArgs, ScalarUDFImpl, Signature, Volatility};
use monty_types::is_identifier;

/// Scalar function written in python, executed in the monty sandbox.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct MontyUDF {
    name: String,
    signature: Signature,
    input_types: Vec<DataType>,
    return_type: DataType,
    source: String,
}

impl MontyUDF {
    /// Creates a function which accepts and returns a [DataType::Float64].
    ///
    /// `code` has to define a python function called `name`.
    pub fn from_code(name: &str, code: &str) -> Result<Self> {
        Self::from_code_with_types(name, code, vec![DataType::Float64], DataType::Float64)
    }

    pub fn from_code_with_types(
        name: &str,
        code: &str,
        input_types: Vec<DataType>,
        return_type: DataType,
    ) -> Result<Self> {
        Self::try_new(name, code, input_types, return_type, Volatility::Volatile)
    }

    /// Creates a function, checking if `code` is valid python.
    ///
    /// Code is compiled but not executed, so errors like missing
    /// function definition are reported when function is invoked.
    pub fn try_new(
        name: &str,
        code: &str,
        input_types: Vec<DataType>,
        return_type: DataType,
        volatility: Volatility,
    ) -> Result<Self> {
        if !is_identifier(name) {
            return plan_err!("'{name}' is not a valid python function name");
        }
        sandbox::check(code).map_err(|e| plan_datafusion_err!("function '{name}' can't be compiled: {e}"))?;

        Ok(Self::new_unchecked(name, code, input_types, return_type, volatility))
    }

    /// Creates a function without looking at the code. Used for functions received
    /// from other processes, the code has been checked where it was defined.
    pub(crate) fn new_unchecked(
        name: &str,
        code: &str,
        input_types: Vec<DataType>,
        return_type: DataType,
        volatility: Volatility,
    ) -> Self {
        let signature = if input_types.is_empty() {
            Signature::nullary(volatility)
        } else {
            Signature::exact(input_types.clone(), volatility)
        };
        Self {
            name: name.to_owned(),
            signature,
            input_types,
            return_type,
            source: code.to_owned(),
        }
    }

    pub fn input_types(&self) -> &[DataType] {
        &self.input_types
    }

    /// Python code defining the function.
    pub fn source(&self) -> &str {
        &self.source
    }

    pub(crate) fn result_type(&self) -> &DataType {
        &self.return_type
    }
}

impl ScalarUDFImpl for MontyUDF {
    fn name(&self) -> &str {
        &self.name
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(self.return_type.clone())
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        if args.number_rows == 0 {
            return Ok(ColumnarValue::Array(new_empty_array(&self.return_type)));
        }
        // if all arguments are scalars they're converted to arrays with a single element
        let only_scalars = args.args.iter().all(|a| matches!(a, ColumnarValue::Scalar(_)));
        let expected_rows = if only_scalars { 1 } else { args.number_rows };

        let arrays = ColumnarValue::values_to_arrays(&args.args)?;
        let mut result = sandbox::call(&self.name, &self.source, arrays, &self.return_type)?;

        // it's not easy to know which of string types is used, `VARCHAR` is a `Utf8View`
        // and python strings are `Utf8`
        if result.array.data_type().is_string() && self.return_type.is_string() {
            result.array = cast(&result.array, &self.return_type)?;
        }

        if result.array.data_type() != &self.return_type {
            return exec_err!(
                "function '{}' is declared to return {}, but it returned {}",
                self.name,
                self.return_type,
                result.array.data_type()
            );
        }
        if result.is_scalar || (only_scalars && result.array.len() == 1) {
            return Ok(ColumnarValue::Scalar(ScalarValue::try_from_array(&result.array, 0)?));
        }
        if result.array.len() != expected_rows {
            return exec_err!(
                "function '{}' returned {} rows, expected {expected_rows}",
                self.name,
                result.array.len()
            );
        }
        Ok(ColumnarValue::Array(result.array))
    }
}

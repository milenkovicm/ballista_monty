use crate::udf::MontyUDF;
use datafusion::common::{ScalarValue, plan_datafusion_err, plan_err};
use datafusion::execution::SessionState;
use datafusion::execution::context::{FunctionFactory, RegisterFunction};
use datafusion::logical_expr::{CreateFunction, Expr, ScalarUDF, Volatility};
use std::sync::Arc;

/// Handles `CREATE FUNCTION ... LANGUAGE PYTHON` statements.
#[derive(Debug, Default)]
pub struct MontyFunctionFactory {}

#[async_trait::async_trait]
impl FunctionFactory for MontyFunctionFactory {
    async fn create(
        &self,
        _state: &SessionState,
        statement: CreateFunction,
    ) -> datafusion::common::Result<RegisterFunction> {
        match &statement.params.language {
            Some(language) if language.value.eq_ignore_ascii_case("python") => {}
            Some(language) => return plan_err!("language {language} is not supported, use LANGUAGE PYTHON"),
            None => return plan_err!("function language is not specified, use LANGUAGE PYTHON"),
        }

        let code = match statement.params.function_body {
            Some(Expr::Literal(ScalarValue::Utf8(Some(code)), _)) => code,
            None => return plan_err!("function definition to be provided"),
            _ => return plan_err!("invalid function definition provided"),
        };
        let return_type = statement
            .return_type
            .ok_or_else(|| plan_datafusion_err!("function return type to be provided"))?;
        let argument_types = statement
            .args
            .unwrap_or_default()
            .into_iter()
            .map(|a| a.data_type)
            .collect();
        let volatility = statement.params.behavior.unwrap_or(Volatility::Volatile);

        let udf = MontyUDF::try_new(&statement.name, &code, argument_types, return_type, volatility)?;
        Ok(RegisterFunction::Scalar(Arc::new(ScalarUDF::from(udf))))
    }
}

#[cfg(test)]
mod test {
    use crate::factory::MontyFunctionFactory;
    use datafusion::arrow::array::{ArrayRef, Float64Array, RecordBatch};
    use datafusion::assert_batches_eq;
    use datafusion::prelude::SessionContext;
    use std::sync::Arc;

    #[tokio::test]
    async fn basic_example() -> datafusion::common::Result<()> {
        let ctx = SessionContext::new().with_function_factory(Arc::new(MontyFunctionFactory::default()));

        let a: ArrayRef = Arc::new(Float64Array::from(vec![1.0, 2.0, 3.0, 4.0]));
        let b: ArrayRef = Arc::new(Float64Array::from(vec![10.0, 20.0, 30.0, 40.0]));
        let batch = RecordBatch::try_from_iter(vec![("a", a), ("b", b)])?;

        ctx.register_batch("t", batch)?;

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

        let result = ctx.sql("select to_miles(a) from t").await?.collect().await?;

        let expected = [
            "+--------------------+",
            "| to_miles(t.a)      |",
            "+--------------------+",
            "| 0.62137119         |",
            "| 1.24274238         |",
            "| 1.8641135699999998 |",
            "| 2.48548476         |",
            "+--------------------+",
        ];
        assert_batches_eq!(expected, &result);
        Ok(())
    }
}

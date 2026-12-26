#[cfg(test)]
mod test {

    use datafusion::{
        assert_batches_eq,
        execution::SessionStateBuilder,
        logical_expr::ScalarUDF,
        physical_plan::displayable,
        prelude::{SessionContext, col},
    };
    use datafusion_proto::bytes::{
        logical_plan_from_bytes_with_extension_codec, logical_plan_to_bytes_with_extension_codec,
        physical_plan_from_bytes_with_extension_codec, physical_plan_to_bytes_with_extension_codec,
    };
    use std::sync::Arc;

    use ballista_monty::{
        codec::{MontyLogicalCodec, MontyPhysicalCodec},
        factory::MontyFunctionFactory,
        udf::MontyUDF,
    };

    #[tokio::test]
    async fn should_execute_python() -> datafusion::error::Result<()> {
        let ctx = context();

        let code = r#"
import pyarrow.compute as pc

conversation_rate_multiplier = 0.62137119

def to_miles(km_data):    
    return pc.multiply(km_data, conversation_rate_multiplier)    
"#;

        let udf = MontyUDF::from_code("to_miles", code).expect("udf created");
        let udf = ScalarUDF::from(udf);

        let df = ctx.sql("select unnest([1, 2, 3, 4, 5, 6, 7, 8, 9, 0]) as a").await?;
        let result = df.select(vec![col("a"), udf.call(vec![col("a")])])?.collect().await?;

        let expected = vec![
            "+---+--------------------+",
            "| a | to_miles(a)        |",
            "+---+--------------------+",
            "| 1 | 0.62137119         |",
            "| 2 | 1.24274238         |",
            "| 3 | 1.8641135699999998 |",
            "| 4 | 2.48548476         |",
            "| 5 | 3.10685595         |",
            "| 6 | 3.7282271399999996 |",
            "| 7 | 4.34959833         |",
            "| 8 | 4.97096952         |",
            "| 9 | 5.592340709999999  |",
            "| 0 | 0.0                |",
            "+---+--------------------+",
        ];

        assert_batches_eq!(expected, &result);

        Ok(())
    }

    #[tokio::test]
    async fn should_execute_python_sql() -> datafusion::error::Result<()> {
        let ctx = context();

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

        let df = ctx
            .sql("select a, to_miles(a) from (select unnest([1, 2, 3, 4, 5, 6, 7, 8, 9, 0]) as a)")
            .await?;
        let result = df.collect().await?;

        let expected = vec![
            "+---+--------------------+",
            "| a | to_miles(a)        |",
            "+---+--------------------+",
            "| 1 | 0.62137119         |",
            "| 2 | 1.24274238         |",
            "| 3 | 1.8641135699999998 |",
            "| 4 | 2.48548476         |",
            "| 5 | 3.10685595         |",
            "| 6 | 3.7282271399999996 |",
            "| 7 | 4.34959833         |",
            "| 8 | 4.97096952         |",
            "| 9 | 5.592340709999999  |",
            "| 0 | 0.0                |",
            "+---+--------------------+",
        ];

        assert_batches_eq!(expected, &result);

        Ok(())
    }

    /// Plans are serialized, as they are when sent to executors.
    #[tokio::test]
    async fn should_execute_row_function_after_round_trip() -> datafusion::error::Result<()> {
        let ctx = context();
        let sql = r#"
CREATE FUNCTION grade(DOUBLE)
RETURNS VARCHAR
LANGUAGE PYTHON
AS '
from ballista_udf import row_udf

@row_udf
def grade(score):
    return "A" if score > 90 else "B"
'
"#;
        ctx.sql(sql).await?.collect().await?;
        let df = ctx
            .sql("select a, grade(a) as g from (values (95.0), (null), (50.0)) as t(a)")
            .await?;

        let codec = MontyLogicalCodec::default();
        let bytes = logical_plan_to_bytes_with_extension_codec(df.logical_plan(), &codec)?;
        let plan = logical_plan_from_bytes_with_extension_codec(&bytes, &ctx.task_ctx(), &codec)?;

        let codec = MontyPhysicalCodec::default();
        let plan = ctx.state().create_physical_plan(&plan).await?;
        let bytes = physical_plan_to_bytes_with_extension_codec(plan, &codec)?;
        let plan = physical_plan_from_bytes_with_extension_codec(&bytes, &ctx.task_ctx(), &codec)?;

        let result = datafusion::physical_plan::collect(plan, ctx.task_ctx()).await?;
        let expected = [
            "+------+---+",
            "| a    | g |",
            "+------+---+",
            "| 95.0 | A |",
            "|      |   |",
            "| 50.0 | B |",
            "+------+---+",
        ];
        assert_batches_eq!(expected, &result);
        Ok(())
    }

    #[tokio::test]
    async fn should_round_trip_logical_plan() -> datafusion::error::Result<()> {
        let ctx = context();
        let codec = MontyLogicalCodec::default();

        let code = r#"
import pyarrow.compute as pc

conversation_rate_multiplier = 0.62137119

def to_miles(km_data):    
    return pc.multiply(km_data, conversation_rate_multiplier)    
"#;

        let udf = MontyUDF::from_code("to_miles", code).expect("udf created");
        let udf = ScalarUDF::from(udf);

        let df = ctx.sql("select unnest([1, 2, 3, 4, 5, 6, 7, 8, 9, 0]) as a").await?;
        let result = df.select(vec![col("a"), udf.call(vec![col("a")])])?;

        let plan = result.logical_plan();
        let bytes = logical_plan_to_bytes_with_extension_codec(plan, &codec)?;
        let new_plan = logical_plan_from_bytes_with_extension_codec(&bytes, &ctx.task_ctx(), &codec)?;

        assert_eq!(plan, &new_plan);

        Ok(())
    }

    #[tokio::test]
    async fn should_round_trip_physical_plan() -> datafusion::error::Result<()> {
        let ctx = context();
        let codec = MontyPhysicalCodec::default();
        let code = r#"
import pyarrow.compute as pc

conversation_rate_multiplier = 0.62137119

def to_miles(km_data):    
    return pc.multiply(km_data, conversation_rate_multiplier)    
"#;

        let udf = MontyUDF::from_code("to_miles", code).expect("udf created");
        let udf = ScalarUDF::from(udf);

        let df = ctx.sql("select unnest([1, 2, 3, 4, 5, 6, 7, 8, 9, 0]) as a").await?;
        let result = df.select(vec![col("a"), udf.call(vec![col("a")])])?;

        let plan = result.create_physical_plan().await?;
        let bytes = physical_plan_to_bytes_with_extension_codec(plan.clone(), &codec)?;
        let new_plan = physical_plan_from_bytes_with_extension_codec(&bytes, &ctx.task_ctx(), &codec)?;

        let plan_formatted = format!("{}", displayable(plan.as_ref()).indent(false));
        let new_plan_formatted = format!("{}", displayable(new_plan.as_ref()).indent(false));

        assert_eq!(plan_formatted, new_plan_formatted);

        Ok(())
    }

    #[tokio::test]
    async fn should_preserve_definition_and_volatility() -> datafusion::error::Result<()> {
        use datafusion::logical_expr::Volatility;
        use datafusion_proto::{logical_plan::LogicalExtensionCodec, physical_plan::PhysicalExtensionCodec};

        for (behavior, expected) in [
            ("", Volatility::Volatile),
            ("IMMUTABLE", Volatility::Immutable),
            ("STABLE", Volatility::Stable),
        ] {
            let ctx = context();
            let sql = format!(
                "CREATE FUNCTION f(DOUBLE, BIGINT) RETURNS BOOLEAN LANGUAGE PYTHON {behavior} AS 'def f(a, b): return a'"
            );
            ctx.sql(&sql).await?.collect().await?;
            let udf = ctx.state().scalar_functions()["f"].clone();
            assert_eq!(expected, udf.signature().volatility);

            let mut buf = vec![];
            MontyLogicalCodec::default().try_encode_udf(&udf, &mut buf)?;
            assert_eq!(udf, MontyLogicalCodec::default().try_decode_udf("f", &buf)?);

            let mut buf = vec![];
            MontyPhysicalCodec::default().try_encode_udf(&udf, &mut buf)?;
            assert_eq!(udf, MontyPhysicalCodec::default().try_decode_udf("f", &buf)?);
        }
        Ok(())
    }

    fn context() -> SessionContext {
        let state = SessionStateBuilder::new()
            .with_default_features()
            .with_function_factory(Some(Arc::new(MontyFunctionFactory::default())))
            .build();

        SessionContext::new_with_state(state)
    }
}
